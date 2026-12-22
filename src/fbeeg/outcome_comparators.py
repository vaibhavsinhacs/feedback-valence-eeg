"""Symptom models refitted to P3-minus-N2 and FCz delta outcomes (ds003474, elevated-BDI group).

Outcomes (delta power in pooled-baseline dB) come from the conventional-feature table, standardized
within participant; FCz theta is refitted alongside as the reference.
"""

from __future__ import annotations

from typing import Any, Mapping

import pandas as pd

from fbeeg import regression
from fbeeg.latent_symptom_models import attach_regressors, elevated_sample, latent_regressors, symptom_terms


def attach_conventional_outcomes(table: pd.DataFrame, features: pd.DataFrame, settings: Mapping[str, Any]) -> pd.DataFrame:
    """Add the conventional outcome columns to the EEG trial table, keeping its row order.

    ``settings['outcomes']`` maps new column names to ``features`` columns; values are used as stored
    (no restandardization). One-to-one join on the trial keys: every trial must match a feature row
    with the same feedback valence and a non-missing value.
    """
    keys, valence = list(settings["trial_keys"]), settings["valence"]
    participant = settings["participant"]
    outcomes = dict(settings["outcomes"])
    clash = [c for c in outcomes if c in table.columns]
    if clash:
        raise RuntimeError(f"Trial table already has columns {clash}.")
    table = table.copy()
    table[participant] = table[participant].astype("string").str.strip()
    source = features[[*keys, valence, *outcomes.values()]].copy()
    source[participant] = source[participant].astype("string").str.strip()
    source = source.rename(columns={valence: "feedback_negative_feature", **{v: k for k, v in outcomes.items()}})
    if source.duplicated(keys, keep=False).any():
        raise RuntimeError("Duplicated trial keys in the conventional-feature table.")
    merged = table.merge(source, on=keys, how="left", validate="one_to_one")
    if len(merged) != len(table) or merged[list(outcomes)].isna().any().any():
        raise RuntimeError("EEG trials without conventional features.")
    if (merged[valence].astype(int) != merged["feedback_negative_feature"].astype(int)).any():
        raise RuntimeError("Feedback valence differs between the EEG trials and the conventional-feature table.")
    return merged.drop(columns="feedback_negative_feature")


def _coefficient_rows(fit: dict[str, Any], terms: list[str], labels: dict[str, Any], moderators: list[str]) -> list[dict[str, Any]]:
    rows = []
    for term in symptom_terms(terms, moderators):
        i = terms.index(term)
        rows.append({**labels, "term": term, "estimate": float(fit["beta"][i]), "cr1_se": float(fit["se"][i]),
                     "t": float(fit["t"][i]), "df": int(fit["df"]), "p": float(fit["p"][i]),
                     "ci_lower": float(fit["ci_lo"][i]), "ci_upper": float(fit["ci_hi"][i]),
                     "rows": int(fit["rows"]), "clusters": int(fit["clusters"])})
    return rows


def _fit(formula: str, frame: pd.DataFrame, participant: str, level: float) -> tuple[dict[str, Any], list[str]]:
    y, x, terms = regression.formula_design(formula, frame)
    return regression.least_squares_cr1(y, x, frame[participant].to_numpy(), level) | {"y": y, "x": x}, terms


def outcome_comparator_models(table: pd.DataFrame, features: pd.DataFrame, latents: pd.DataFrame,
                              settings: Mapping[str, Any]) -> dict[str, pd.DataFrame]:
    """Fit the direct-valence and chosen-value symptom models to each comparison outcome.

    Direct valence: y ~ participant + RT + progression + v + v x STAI + v x BDI, fitted to the reference
    and the comparison outcome. Chosen value (comparison outcome, each learning model): adds Q_c (chosen
    value centred on the participant mean), v x Q_c and STAI and BDI moderation of both. STAI and BDI
    are z-scored within the elevated-BDI group. OLS with participant-clustered CR1 errors, t tests with
    G - 1 df (``regression.least_squares_cr1``). Returns 'coefficients' (symptom interactions) and
    'wild_bootstrap' (restricted wild-cluster bootstrap-t). Wild seed: ``seed_base`` + fit offset
    (``reference_offset``, ``comparison_offset``, or ``chosen_value_offset`` + ``model_stride`` x
    learning-model index) + target index.
    """
    participant = settings["participant"]
    level = float(settings["confidence_level"])
    moderators = list(settings["moderators"])
    wild = settings["wild_bootstrap"]
    sample = elevated_sample(attach_conventional_outcomes(table, features, settings), settings)
    regressors = {model: latent_regressors(latents, model, settings) for model in settings["latent_models"]}
    rows, wild_rows = [], []
    for name, comparison in settings["comparisons"].items():
        base = int(comparison["seed_base"])
        fits = [(settings["reference_outcome"], "none", "direct_valence", sample, settings["direct_model"],
                 comparison["direct_wild_targets"], base + int(wild["reference_offset"])),
                (comparison["outcome"], "none", "direct_valence", sample, settings["direct_model"],
                 comparison["direct_wild_targets"], base + int(wild["comparison_offset"]))]
        for model_index, model in enumerate(settings["latent_models"]):
            fits.append((comparison["outcome"], model, "chosen_value", attach_regressors(sample, regressors[model], settings),
                         settings["chosen_value_model"], comparison["chosen_value_wild_targets"],
                         base + int(wild["chosen_value_offset"]) + int(wild["model_stride"]) * model_index))
        for outcome, model, specification, frame, template, targets, seed0 in fits:
            fit, terms = _fit(template.format(outcome=outcome), frame, participant, level)
            labels = {"comparison": name, "outcome": outcome, "latent_model": model, "specification": specification}
            rows.extend(_coefficient_rows(fit, terms, labels, moderators))
            for offset, term in enumerate(targets):
                seed = seed0 + offset
                result = regression.restricted_wild_cluster_t(fit["y"], fit["x"], fit, terms.index(term), seed,
                                                              int(wild["replicates"]), int(wild["batch"]), wild["weights"])
                wild_rows.append({**labels, "term": term, "seed": seed, "replicates": int(wild["replicates"]), **result})
    return {"coefficients": pd.DataFrame(rows), "wild_bootstrap": pd.DataFrame(wild_rows)}
