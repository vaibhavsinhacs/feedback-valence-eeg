"""Association of a trait score with the feedback contrast, adjusted for a covariate score (ds004532 Study 1).

Partial Spearman correlation with a residual-permutation p value and a participant-bootstrap percentile interval.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd
from scipy import stats as sps

from fbeeg import stats
from fbeeg.session_contrasts import session_contrasts


def rank_residuals(values: np.ndarray, covariate: np.ndarray) -> np.ndarray:
    """rank(values) minus its least-squares fit on [1, rank(covariate)], using average ranks."""
    ranks = stats.average_ranks(values)
    design = np.column_stack([np.ones(len(ranks), dtype=float), stats.average_ranks(covariate)])
    beta, *_ = np.linalg.lstsq(design, ranks, rcond=None)
    return ranks - design @ beta


def partial_spearman(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    """Partial Spearman correlation of x and y given z.

    Pearson correlation of the rank residuals of x and of y on [1, rank(z)] (:func:`rank_residuals`);
    NaN if either residual vector has zero SD (ddof 1).
    """
    x_residual, y_residual = rank_residuals(x, z), rank_residuals(y, z)
    if np.std(x_residual, ddof=1) <= 0 or np.std(y_residual, ddof=1) <= 0:
        return np.nan
    return float(np.corrcoef(x_residual, y_residual)[0, 1])


def permutation_test(x: np.ndarray, y: np.ndarray, z: np.ndarray, seed: int, replicates: int) -> tuple[float, float, np.ndarray, int]:
    """Observed partial Spearman r, two-sided permutation p, the permuted correlations and the exceedance count.

    Each replicate correlates ``rng.permutation`` of the x rank residuals with the fixed y rank residuals;
    p = (1 + #{|r*| >= |r|}) / (B + 1).
    """
    x_residual, y_residual = rank_residuals(x, z), rank_residuals(y, z)
    observed = float(np.corrcoef(x_residual, y_residual)[0, 1])
    rng = np.random.default_rng(seed)
    draws = np.empty(replicates, dtype=float)
    for index in range(replicates):
        draws[index] = float(np.corrcoef(rng.permutation(x_residual), y_residual)[0, 1])
    exceedances = int(np.sum(np.abs(draws) >= abs(observed)))
    return observed, float((1 + exceedances) / (replicates + 1)), draws, exceedances


def bootstrap(x: np.ndarray, y: np.ndarray, z: np.ndarray, seed: int, replicates: int) -> np.ndarray:
    """Partial Spearman correlations of participant resamples, ranks and residuals recomputed in each.

    Indices drawn as ``rng.integers(0, n, n)`` per replicate.
    """
    rng = np.random.default_rng(seed)
    n = len(x)
    draws = np.full(replicates, np.nan, dtype=float)
    for index in range(replicates):
        selected = stats.bootstrap_indices(n, 1, rng)[0]
        draws[index] = partial_spearman(x[selected], y[selected], z[selected])
    return draws


def plot_points(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> pd.DataFrame:
    """Rank residuals of x and y given z, each divided by its SD (ddof 1), sorted by x then y.

    Their Pearson correlation equals the partial Spearman correlation.
    """
    x_residual, y_residual = rank_residuals(x, z), rank_residuals(y, z)
    points = pd.DataFrame({"trait_rank_residual_SD": x_residual / np.std(x_residual, ddof=1),
                           "outcome_rank_residual_SD": y_residual / np.std(y_residual, ddof=1)})
    return points.sort_values(["trait_rank_residual_SD", "outcome_rank_residual_SD"], kind="mergesort").reset_index(drop=True)


def trait_cohort(participants: pd.DataFrame, trials: pd.DataFrame, settings: Mapping[str, Any], external: Mapping[str, Any]) -> pd.DataFrame:
    """Participants with trait and covariate scores joined one-to-one with their session contrast of the outcome.

    Contrast = mean(outcome | negative) - mean(outcome | positive) per session of the cohort (trials sorted
    by ``external.trial_keys``); each participant must have one session. Sorted by participant.
    """
    trait, covariate = settings["trait_column"], settings["covariate_column"]
    people = participants[["participant_id", trait, covariate]].copy()
    people["participant_id"] = people["participant_id"].astype(str).str.strip()
    if people["participant_id"].duplicated().any():
        raise RuntimeError("Duplicate participants in the trait table.")
    people[trait] = pd.to_numeric(people[trait], errors="coerce")
    people[covariate] = pd.to_numeric(people[covariate], errors="coerce")
    if not np.isfinite(people[[trait, covariate]].to_numpy(dtype=float)).all():
        raise RuntimeError("Missing or non-finite trait or covariate scores.")
    cohort_trials = trials.loc[trials["analysis_role"].eq(settings["cohort"])].sort_values(list(external["trial_keys"])).reset_index(drop=True)
    contrasts = session_contrasts(cohort_trials, settings["outcome"])
    if contrasts["participant_id"].duplicated().any():
        raise RuntimeError("A participant has more than one session in the cohort.")
    joined = people.merge(contrasts, on="participant_id", how="inner", validate="one_to_one")
    return joined[["participant_id", "session_id", trait, covariate, "positive_trials", "negative_trials", "positive_mean", "negative_mean",
                   "contrast"]].sort_values("participant_id").reset_index(drop=True)


def run_trait_association(participants: pd.DataFrame, trials: pd.DataFrame, settings: Mapping[str, Any],
                          external: Mapping[str, Any]) -> dict[str, pd.DataFrame]:
    """Trait association tables: cohort, result row, permutation and bootstrap draws, and plot points.

    The result row holds the partial Spearman correlation, permutation p, bootstrap interval and the
    zero-order Spearman correlations.
    """
    cohort = trait_cohort(participants, trials, settings, external)
    x = cohort[settings["trait_column"]].to_numpy(dtype=float)
    y = cohort["contrast"].to_numpy(dtype=float)
    z = cohort[settings["covariate_column"]].to_numpy(dtype=float)
    permutation, bootstrap_settings = settings["permutation"], settings["bootstrap"]
    observed, p_value, permuted, exceedances = permutation_test(x, y, z, int(permutation["seed"]), int(permutation["replicates"]))
    resampled = bootstrap(x, y, z, int(bootstrap_settings["seed"]), int(bootstrap_settings["replicates"]))
    interval = stats.percentile_interval(resampled, float(settings["confidence_level"]))
    if interval["valid_fraction"] < float(settings["minimum_valid_bootstrap_fraction"]):
        raise RuntimeError(f"Valid bootstrap fraction {interval['valid_fraction']} below the minimum.")
    if partial_spearman(x, y, z) != observed:
        raise RuntimeError("Partial Spearman correlation differs between computations.")
    result = {
        "cohort": settings["cohort"], "trait": settings["trait_column"], "covariate": settings["covariate_column"], "n_participants": len(cohort),
        "partial_Spearman_rho": observed, "permutation_replicates": int(permutation["replicates"]), "permutation_seed": int(permutation["seed"]),
        "permutation_exceedances": exceedances, "permutation_two_sided_p": p_value,
        "bootstrap_replicates": int(bootstrap_settings["replicates"]), "bootstrap_seed": int(bootstrap_settings["seed"]),
        "bootstrap_valid_replicates": interval["n_valid"], "bootstrap_valid_fraction": interval["valid_fraction"],
        "bootstrap_CI_level": float(settings["confidence_level"]), "bootstrap_CI_lower": interval["lower"], "bootstrap_CI_upper": interval["upper"],
        "zero_order_Spearman_trait_outcome": float(sps.spearmanr(x, y).statistic),
        "zero_order_Spearman_covariate_outcome": float(sps.spearmanr(z, y).statistic),
        "zero_order_Spearman_trait_covariate": float(sps.spearmanr(x, z).statistic),
        "permutation_p_below_significance_level": bool(p_value < float(settings["significance_level"])),
    }
    return {
        "cohort": cohort,
        "result": pd.DataFrame([result]),
        "permutation_draws": pd.DataFrame({"draw": np.arange(1, len(permuted) + 1), "partial_spearman": permuted,
                                           "absolute_at_least_observed": np.abs(permuted) >= abs(observed)}),
        "bootstrap_draws": pd.DataFrame({"draw": np.arange(1, len(resampled) + 1), "partial_spearman": resampled, "defined": np.isfinite(resampled)}),
        "plot_points": plot_points(x, y, z),
    }
