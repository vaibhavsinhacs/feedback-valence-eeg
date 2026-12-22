"""Associations among symptoms, theta gain and transfer-phase behaviour (ds003474, elevated-BDI group).

Spearman tests with permutation p and bootstrap intervals, and descriptive mediation of a b.
"""

from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np
import pandas as pd
from scipy import stats as sps

from fbeeg import stats
from fbeeg.latent_symptom_models import elevated_sample
from fbeeg.participant_gains import participant_gains


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman rho = sum(a b) / sqrt(sum a^2 sum b^2), a, b centred average ranks; NaN if one is constant."""
    rx = sps.rankdata(np.asarray(x, dtype=float), method="average")
    ry = sps.rankdata(np.asarray(y, dtype=float), method="average")
    a, b = rx - rx.mean(), ry - ry.mean()
    denominator = math.sqrt(float(a @ a) * float(b @ b))
    return float((a @ b) / denominator) if math.isfinite(denominator) and denominator > 0 else math.nan


def pearson(x: np.ndarray, y: np.ndarray) -> float:
    """Pearson r from centred values; NaN when either vector is constant."""
    a, b = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    a, b = a - a.mean(), b - b.mean()
    denominator = math.sqrt(float(a @ a) * float(b @ b))
    return float((a @ b) / denominator) if math.isfinite(denominator) and denominator > 0 else math.nan


def ordinal_generator(seed: int, ordinal: int) -> np.random.Generator:
    """``default_rng(SeedSequence([seed, ordinal]))``: one independent stream per test of a family."""
    return np.random.default_rng(np.random.SeedSequence([int(seed), int(ordinal)]))


def association_test(x: np.ndarray, y: np.ndarray, permutation_seed: int, bootstrap_seed: int, ordinal: int, permutations: int,
                     bootstraps: int, level: float = 0.95) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """Spearman test with permutation p and bootstrap interval; returns the row and both replicate arrays.

    Generators ``SeedSequence([permutation_seed, ordinal])`` (x permuted; p = (1 + #{|rho*| >= |rho|})
    / (B + 1)) and ``SeedSequence([bootstrap_seed, ordinal])`` (participants resampled with
    ``integers(0, n, n)``; percentile interval). Raises if an input or a bootstrap replicate is not finite.
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise RuntimeError("Association input contains non-finite values.")
    rho = spearman(x, y)
    rng = ordinal_generator(permutation_seed, ordinal)
    permuted = np.array([spearman(rng.permutation(x), y) for _ in range(permutations)])
    rng = ordinal_generator(bootstrap_seed, ordinal)
    resampled = np.empty(bootstraps)
    for b in range(bootstraps):
        index = stats.bootstrap_indices(len(x), 1, rng)[0]
        resampled[b] = spearman(x[index], y[index])
    if not np.isfinite(resampled).all():
        raise RuntimeError("A bootstrap replicate is not finite.")
    interval = stats.percentile_interval(resampled, level)
    row = {"n": len(x), "spearman_rho": rho, "pearson_descriptive": pearson(x, y),
           "permutation_p": float((1 + np.count_nonzero(np.abs(permuted) >= abs(rho))) / (permutations + 1)),
           "bootstrap_ci_lower": interval["lower"], "bootstrap_ci_upper": interval["upper"],
           "permutations": permutations, "bootstraps": bootstraps}
    return row, permuted, resampled


def mediation_paths(exposure: np.ndarray, mediator: np.ndarray, outcome: np.ndarray) -> dict[str, float]:
    """Paths of the linear mediation model by least squares.

    a: mediator on exposure; b and c': outcome on mediator and exposure; c: outcome on exposure;
    indirect effect a b.
    """
    ones = np.ones(len(exposure))
    designs = {"mediator": np.column_stack([ones, exposure]), "outcome": np.column_stack([ones, exposure, mediator])}
    for name, design in designs.items():
        if np.linalg.matrix_rank(design) != design.shape[1]:
            raise RuntimeError(f"Rank-deficient {name} design.")
    a = np.linalg.lstsq(designs["mediator"], mediator, rcond=None)[0]
    b = np.linalg.lstsq(designs["outcome"], outcome, rcond=None)[0]
    c = np.linalg.lstsq(designs["mediator"], outcome, rcond=None)[0]
    paths = {"a_path": float(a[1]), "b_path": float(b[2]), "direct_effect": float(b[1]), "total_effect": float(c[1]),
             "indirect_effect": float(a[1] * b[2])}
    if not all(math.isfinite(v) for v in paths.values()):
        raise RuntimeError("Non-finite mediation coefficient.")
    return paths


def _standardize(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    sd = values.std(ddof=1)
    if not math.isfinite(sd) or sd <= 0:
        raise RuntimeError("Cannot standardize a constant or non-finite variable.")
    return (values - values.mean()) / sd


def mediation_test(exposure: np.ndarray, mediator: np.ndarray, outcome: np.ndarray, seed: int, ordinal: int, bootstraps: int,
                   level: float = 0.95) -> tuple[dict[str, Any], np.ndarray]:
    """Standardized mediation paths with a participant bootstrap of a b; returns the row and the replicates.

    Variables z-scored once (ddof 1); generator ``SeedSequence([seed, ordinal])``; percentile interval
    and sign-based p = min(1, 2 (1 + #{opposite sign}) / (B + 1)).
    """
    e, m, o = _standardize(exposure), _standardize(mediator), _standardize(outcome)
    observed = mediation_paths(e, m, o)
    rng = ordinal_generator(seed, ordinal)
    indirect = np.empty(bootstraps)
    for b in range(bootstraps):
        index = stats.bootstrap_indices(len(e), 1, rng)[0]
        indirect[b] = mediation_paths(e[index], m[index], o[index])["indirect_effect"]
    value = observed["indirect_effect"]
    opposite = np.count_nonzero(indirect <= 0) if value > 0 else np.count_nonzero(indirect >= 0) if value < 0 else bootstraps
    interval = stats.percentile_interval(indirect, level)
    row = {"n": len(e), **observed, "bootstrap_p": float(min(1.0, 2.0 * (1 + opposite) / (bootstraps + 1))),
           "bootstrap_ci_lower": interval["lower"], "bootstrap_ci_upper": interval["upper"], "bootstraps": bootstraps}
    return row, indirect


def participant_table(table: pd.DataFrame, behavior: pd.DataFrame, settings: Mapping[str, Any]) -> pd.DataFrame:
    """Theta gain, symptom scores and transfer-phase behaviour per elevated-BDI participant (sorted).

    Gain: ``participant_gains.participant_gains``. Scores are carried from the trial table
    (standardized over the complete-symptom sample). Accuracies under two scorings of the test windows:
    first response in every window with a response, or windows with both left and right responses
    excluded.
    """
    participant = settings["participant"]
    sample = elevated_sample(table, settings)
    gains = participant_gains(sample, settings["gain_outcome"], settings).rename(columns={"gain": "theta_gain", "positive_level": "theta_level"})
    scores = sample.groupby(participant, sort=True)[list(settings["scores"])]
    if (scores.nunique(dropna=False) > 1).any().any():
        raise RuntimeError("Symptom scores are not constant within participant.")
    out = gains.merge(scores.first().reset_index(), on=participant, validate="one_to_one")
    behaviour = behavior.copy()
    behaviour[participant] = behaviour[participant].astype("string").str.strip()
    columns = [c for scoring in settings["behavior"].values() for c in scoring.values()]
    out = out.merge(behaviour[[participant, *columns]], on=participant, how="left", validate="one_to_one")
    if out[columns].isna().any().any():
        raise RuntimeError("Participants without behaviour.")
    return out


def symptom_behavior_associations(table: pd.DataFrame, behavior: pd.DataFrame, settings: Mapping[str, Any]) -> dict[str, pd.DataFrame]:
    """Participant table, association tests, mediation tests and their replicates (long format).

    Test k of a family (k = 1, 2, ... in family order) uses ordinal k. A family that repeats another
    family's tests under a different behavioural scoring reuses that family's seeds and ordinals. Holm
    within each family and over the mediation tests.
    """
    level = float(settings["confidence_level"])
    people = participant_table(table, behavior, settings)
    variables = {**{"theta_gain": "theta_gain"}, **{k: k for k in settings["scores"]}}
    for scoring, columns in settings["behavior"].items():
        variables.update({f"{name}_{scoring}": column for name, column in columns.items()})
    families = settings["association_families"]
    rows, permuted, resampled = [], [], []
    for family, spec in families.items():
        seeds = families[spec.get("seeds_from", family)]
        if settings.get("omit_equivalent_scoring_families") and "seeds_from" in spec:
            reference_tests = list(seeds["tests"].values())
            alternate = list(spec["tests"].values())
            if len(reference_tests) == len(alternate) and all(
                people[variables[left]].equals(people[variables[right]])
                for pair in zip(reference_tests, alternate, strict=True)
                for left, right in zip(*pair, strict=True)
            ):
                continue
        for ordinal, (test, (x, y)) in enumerate(spec["tests"].items(), start=1):
            row, perm, boot = association_test(people[variables[x]].to_numpy(float), people[variables[y]].to_numpy(float),
                                               int(seeds["permutation_seed"]), int(seeds["bootstrap_seed"]), ordinal,
                                               int(settings["permutations"]), int(settings["bootstraps"]), level)
            rows.append({"family": family, "test": test, "x": x, "y": y, **row})
            permuted.append(pd.DataFrame({"test": test, "replicate": np.arange(1, len(perm) + 1), "spearman_rho": perm}))
            resampled.append(pd.DataFrame({"test": test, "replicate": np.arange(1, len(boot) + 1), "spearman_rho": boot}))
    associations = pd.DataFrame(rows)
    associations["permutation_p_holm"] = np.nan
    for family, index in associations.groupby("family", sort=False).groups.items():
        associations.loc[index, "permutation_p_holm"] = stats.holm_adjust(associations.loc[index, "permutation_p"].to_numpy(float))

    spec = settings["mediation"]
    mediation_rows, indirect = [], []
    for ordinal, (test, path) in enumerate(spec["tests"].items(), start=1):
        row, values = mediation_test(*(people[variables[path[k]]].to_numpy(float) for k in ("exposure", "mediator", "outcome")),
                                     int(spec["bootstrap_seed"]), ordinal, int(settings["bootstraps"]), level)
        mediation_rows.append({"test": test, **path, **row})
        indirect.append(pd.DataFrame({"test": test, "replicate": np.arange(1, len(values) + 1), "indirect_effect": values}))
    mediation = pd.DataFrame(mediation_rows)
    mediation["bootstrap_p_holm"] = stats.holm_adjust(mediation["bootstrap_p"].to_numpy(float))
    return {"participants": people, "associations": associations, "mediation": mediation,
            "association_permutations": pd.concat(permuted, ignore_index=True),
            "association_bootstraps": pd.concat(resampled, ignore_index=True), "mediation_bootstraps": pd.concat(indirect, ignore_index=True)}
