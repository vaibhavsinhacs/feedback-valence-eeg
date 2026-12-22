"""Participant feedback gains and their (partial) Spearman associations (ds003474, elevated-BDI group).

Partial Spearman: Pearson correlation of rank(x) and rank(y) residualized on [1, rank(control)].
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd
from scipy import stats as sps

from fbeeg import stats
from fbeeg.outcome_comparators import attach_conventional_outcomes


def participant_gains(trials: pd.DataFrame, outcome: str, settings: Mapping[str, Any]) -> pd.DataFrame:
    """Feedback gain b1 and positive-feedback level b0 per participant (sorted), with the trial count.

    Within-participant OLS (lstsq) over all analysed trials: y_t = b0 + b1 v_t + b2 RT_t +
    b3 progression_t + e_t, with v = 1 for negative feedback and RT and progression standardized within
    participant; b1 is the covariate-adjusted negative-minus-positive difference. Raises for a
    rank-deficient participant design.
    """
    participant, valence = settings["participant"], settings["valence"]
    rows = []
    for pid, part in trials.groupby(participant, sort=True):
        y = pd.to_numeric(part[outcome], errors="raise").to_numpy(dtype=float)
        x = np.column_stack([np.ones(len(part))] + [pd.to_numeric(part[c], errors="raise").to_numpy(dtype=float)
                                                    for c in (valence, *settings["covariates"])])
        if np.linalg.matrix_rank(x) != x.shape[1]:
            raise RuntimeError(f"{pid}: participant gain design is rank deficient.")
        beta = np.linalg.lstsq(x, y, rcond=None)[0]
        rows.append({participant: pid, "positive_level": float(beta[0]), "gain": float(beta[1]), "n_trials": len(part)})
    return pd.DataFrame(rows)


def partial_rank_correlation(x: np.ndarray, y: np.ndarray, control: np.ndarray) -> float:
    """Pearson correlation of rank(x) and rank(y) residualized on [1, rank(control)] (average ranks; lstsq)."""
    rx, ry, rc = sps.rankdata(x), sps.rankdata(y), sps.rankdata(control)
    design = np.column_stack([np.ones(len(rc)), rc])
    ex = rx - design @ np.linalg.lstsq(design, rx, rcond=None)[0]
    ey = ry - design @ np.linalg.lstsq(design, ry, rcond=None)[0]
    return float(sps.pearsonr(ex, ey).statistic)


def rank_association_test(x: np.ndarray, y: np.ndarray, seed: int, permutations: int, bootstraps: int,
                          control: np.ndarray | None = None, level: float = 0.95) -> dict[str, Any]:
    """Spearman (``control`` None) or partial Spearman correlation with permutation p and bootstrap interval.

    One ``default_rng(seed)``: first ``permutations`` permutations of x (ranks recomputed), then
    ``bootstraps`` participant resamples ``integers(0, n, n)``. p = (1 + #{|r*| >= |r|}) / (B + 1);
    percentile interval of the finite bootstrap values (linear interpolation).
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if control is None:
        def statistic(a, b, c):
            return float(sps.spearmanr(a, b).statistic)
        control_values = np.zeros_like(x)
    else:
        statistic = partial_rank_correlation
        control_values = np.asarray(control, dtype=float)
    if not (len(x) == len(y) == len(control_values)) or len(x) < 4:
        raise RuntimeError("Invalid rank-association inputs.")
    if not (np.isfinite(x).all() and np.isfinite(y).all() and np.isfinite(control_values).all()):
        raise RuntimeError("Non-finite rank-association inputs.")
    observed = statistic(x, y, control_values)
    rng = np.random.default_rng(seed)
    permuted = np.array([statistic(x[rng.permutation(len(x))], y, control_values) for _ in range(permutations)])
    p_value = float((np.sum(np.abs(permuted) >= abs(observed)) + 1) / (permutations + 1))
    boot = np.empty(bootstraps, dtype=float)
    for i in range(bootstraps):
        sample = stats.bootstrap_indices(len(x), 1, rng)[0]
        boot[i] = statistic(x[sample], y[sample], control_values[sample])
    finite = boot[np.isfinite(boot)]
    low, high = np.quantile(finite, list(stats.central_probabilities(level)))
    return {"statistic": observed, "permutation_p": p_value, "bootstrap_ci_lower": float(low), "bootstrap_ci_upper": float(high),
            "n": len(x), "permutations": permutations, "bootstraps": bootstraps, "finite_bootstraps": int(len(finite))}


def gain_covariation(table: pd.DataFrame, features: pd.DataFrame, settings: Mapping[str, Any]) -> dict[str, pd.DataFrame]:
    """Theta and P3-minus-N2 gains of the elevated-BDI participants and their rank-association tests.

    Sample: BDI >= ``sample.elevated_min`` and both symptom totals present. Returns 'gains' (each
    configured gain and the symptom scores, one row per participant) and 'tests'.
    """
    participant, spec = settings["participant"], settings["sample"]
    trials = attach_conventional_outcomes(table, features, settings)
    trials = trials.loc[trials[spec["bdi"]].ge(spec["elevated_min"]) & trials[spec["bdi"]].notna() & trials[spec["stai"]].notna()]
    gains = None
    for name, outcome in settings["gains"].items():
        part = participant_gains(trials, outcome, settings)[[participant, "gain"]].rename(columns={"gain": name})
        gains = part if gains is None else gains.merge(part, on=participant, validate="one_to_one")
    scores = trials.groupby(participant, sort=True).agg(**{k: (v, "first") for k, v in settings["symptoms"].items()}).reset_index()
    gains = gains.merge(scores, on=participant, validate="one_to_one")
    rows = []
    for name, test in settings["tests"].items():
        control = gains[test["control"]].to_numpy(dtype=float) if test.get("control") else None
        result = rank_association_test(gains[test["x"]].to_numpy(dtype=float), gains[test["y"]].to_numpy(dtype=float), int(test["seed"]),
                                       int(settings["permutations"]), int(settings["bootstraps"]), control, float(settings["confidence_level"]))
        rows.append({"test": name, "x": test["x"], "y": test["y"], "control": test.get("control") or "", "seed": int(test["seed"]), **result})
    return {"gains": gains, "tests": pd.DataFrame(rows)}


def rank_residual(x: np.ndarray, controls: np.ndarray | None) -> np.ndarray:
    """rank(x) (average ranks) minus its least-squares fit on [1, rank(each control)]; centred ranks without controls."""
    rx = sps.rankdata(np.asarray(x, dtype=float), method="average")
    if controls is None or np.asarray(controls).size == 0:
        return rx - rx.mean()
    c = np.asarray(controls, dtype=float)
    c = c[:, None] if c.ndim == 1 else c
    design = np.column_stack([np.ones(len(rx)), *[sps.rankdata(c[:, j], method="average") for j in range(c.shape[1])]])
    return rx - design @ np.linalg.lstsq(design, rx, rcond=None)[0]


def residual_permutation_tests(table: pd.DataFrame, specifications: Mapping[str, Mapping[str, Any]], permutation_seed: int,
                               bootstrap_seed: int, permutations: int, bootstraps: int, minimum_valid_fraction: float,
                               level: float = 0.95) -> pd.DataFrame:
    """Partial (or plain) Spearman tests: permutation of the x rank residual and a participant bootstrap.

    ``default_rng(permutation_seed)`` and ``default_rng(bootstrap_seed)`` are each shared by all
    specifications in order. Permutation p = (1 + #{|r*| >= |r|}) / (B + 1) against the fixed y
    residual. Bootstrap resamples ``integers(0, n, n)`` recompute ranks and residuals; non-finite or
    failed resamples are skipped (draws still consumed), and at least ``minimum_valid_fraction`` must
    be valid; percentile interval. Also the descriptive Pearson r of x and y.
    """
    rng_permutation = np.random.default_rng(permutation_seed)
    rng_bootstrap = np.random.default_rng(bootstrap_seed)
    rows = []
    for name, spec in specifications.items():
        x = table[spec["x"]].to_numpy(dtype=float)
        y = table[spec["y"]].to_numpy(dtype=float)
        controls = table[list(spec["controls"])].to_numpy(dtype=float) if spec["controls"] else None
        rx, ry = rank_residual(x, controls), rank_residual(y, controls)
        observed = float(np.corrcoef(rx, ry)[0, 1])
        count = 0
        for _ in range(permutations):
            count += abs(float(np.corrcoef(rng_permutation.permutation(rx), ry)[0, 1])) >= abs(observed)
        values = []
        n = len(x)
        for _ in range(bootstraps):
            index = stats.bootstrap_indices(n, 1, rng_bootstrap)[0]
            try:
                resampled = None if controls is None else controls[index]
                value = float(np.corrcoef(rank_residual(x[index], resampled), rank_residual(y[index], resampled))[0, 1])
            except Exception:
                continue
            if np.isfinite(value):
                values.append(value)
        if len(values) < int(minimum_valid_fraction * bootstraps):
            raise RuntimeError(f"{name}: too few valid bootstrap resamples ({len(values)}).")
        low, high = np.quantile(values, list(stats.central_probabilities(level)))
        rows.append({"test": name, "x": spec["x"], "y": spec["y"], "controls": ";".join(spec["controls"]), "n": n, "statistic": observed,
                     "permutation_p": float((count + 1) / (permutations + 1)), "bootstrap_ci_lower": float(low),
                     "bootstrap_ci_upper": float(high), "valid_bootstraps": len(values),
                     "pearson_descriptive": float(sps.pearsonr(x, y).statistic), "permutations": permutations, "bootstraps": bootstraps})
    return pd.DataFrame(rows)
