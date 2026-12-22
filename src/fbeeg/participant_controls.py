"""Participant-level controls for the STAI-by-valence theta association (ds003474, elevated-BDI group).

Valence-by-control interactions added to the STAI-by-valence model, and participant-level STAI
slopes of each valence condition.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd

from fbeeg import regression, stats
from fbeeg.symptoms import sample_zscore


def elevated_trials(table: pd.DataFrame, settings: Mapping[str, Any]) -> pd.DataFrame:
    """Trials of participants with BDI >= ``sample.elevated_min``, in table order, index reset."""
    participant = settings["participant"]
    table = table.copy()
    table[participant] = table[participant].astype("string").str.strip()
    keep = table[settings["sample"]["bdi"]].ge(settings["sample"]["elevated_min"])
    return table.loc[keep].reset_index(drop=True)


def participant_control_table(trials: pd.DataFrame, behavior: pd.DataFrame, settings: Mapping[str, Any]) -> pd.DataFrame:
    """Participant controls and their z-scores over participants (suffix ``_z``, ddof 1), one row each.

    From the analysed trials: EEG, negative- and positive-feedback trial counts, negative-feedback
    fraction and mean reinforcement probability of the chosen option. From ``behavior``: training
    accuracy (choice of the better option over all learning trials).
    """
    participant, valence = settings["participant"], settings["valence"]
    grouped = trials.groupby(participant, observed=True)
    controls = pd.DataFrame({
        "eeg_trial_count": grouped.size().astype(float),
        "negative_feedback_count": grouped[valence].sum().astype(float),
    })
    controls["positive_feedback_count"] = controls["eeg_trial_count"] - controls["negative_feedback_count"]
    controls["negative_feedback_fraction"] = controls["negative_feedback_count"] / controls["eeg_trial_count"]
    controls["mean_chosen_reinforcement_probability"] = grouped[settings["reinforcement_probability"]].mean().astype(float)
    controls = controls.reset_index()
    accuracy = behavior[[participant, settings["training_accuracy"]]].copy()
    accuracy[participant] = accuracy[participant].astype("string").str.strip()
    controls = controls.merge(accuracy.rename(columns={settings["training_accuracy"]: "training_accuracy"}),
                              on=participant, how="left", validate="one_to_one").sort_values(participant).reset_index(drop=True)
    if controls.isna().any().any():
        raise RuntimeError("Missing participant control values.")
    for column in ("eeg_trial_count", "negative_feedback_count", "positive_feedback_count", "negative_feedback_fraction",
                   "training_accuracy", "mean_chosen_reinforcement_probability"):
        controls[f"{column}_z"] = sample_zscore(controls[column])
    return controls


def condition_means(trials: pd.DataFrame, settings: Mapping[str, Any]) -> pd.DataFrame:
    """Participant x valence means of the outcome and covariates, with the participant's STAI score."""
    participant, valence, spec = settings["participant"], settings["valence"], settings["condition_slopes"]
    columns = {name: (column, "mean") for name, column in spec["means"].items()}
    table = trials.groupby([participant, valence], observed=True).agg(
        **columns, trial_count=(settings["outcome"], "size"), **{settings["stai"]: (settings["stai"], "first")})
    return table.reset_index().sort_values([participant, valence]).reset_index(drop=True)


def control_models(table: pd.DataFrame, behavior: pd.DataFrame, settings: Mapping[str, Any]) -> dict[str, pd.DataFrame]:
    """Fit the base and control models and the per-condition STAI slopes.

    Control models add valence x control terms to the base STAI-by-valence model with signed-PE
    branches (FCz theta z-scored within participant; STAI z-scored over the complete-symptom sample):
    OLS with participant fixed effects, participant-clustered CR1 errors, t tests with G - 1 df, and a
    restricted wild-cluster bootstrap-t of STAI x valence. Condition slopes: participant means of
    theta, RT and progression within each valence condition regressed on STAI, HC3 errors and a pairs
    bootstrap, Holm over conditions. 'targets' also gives each model's difference from the base model.
    """
    participant, level, target = settings["participant"], float(settings["confidence_level"]), settings["target"]
    wild = settings["wild_bootstrap"]
    trials = elevated_trials(table, settings)
    controls = participant_control_table(trials, behavior, settings)
    z_columns = [c for c in controls.columns if c.endswith("_z")]
    frame = trials.merge(controls[[participant, *z_columns]], on=participant, how="left", validate="many_to_one")
    coefficient_rows, target_rows, replicate_frames = [], [], []
    base_estimate = None
    for name, spec in settings["models"].items():
        terms_added = "".join(f" + {settings['valence']}:{control}" for control in spec["controls"])
        y, x, terms = regression.formula_design(settings["base_model"] + terms_added, frame)
        fit = regression.least_squares_cr1(y, x, frame[participant].to_numpy(), level)
        for i, term in enumerate(terms):
            if not term.startswith(f"C({participant})"):
                coefficient_rows.append({"model": name, "term": term, "estimate": float(fit["beta"][i]), "cr1_se": float(fit["se"][i]),
                                         "t": float(fit["t"][i]), "df": int(fit["df"]), "p": float(fit["p"][i]),
                                         "ci_lower": float(fit["ci_lo"][i]), "ci_upper": float(fit["ci_hi"][i])})
        j = terms.index(target)
        row = {"model": name, "controls": ";".join(spec["controls"]), "estimate": float(fit["beta"][j]), "cr1_se": float(fit["se"][j]),
               "t": float(fit["t"][j]), "df": int(fit["df"]), "p": float(fit["p"][j]), "ci_lower": float(fit["ci_lo"][j]),
               "ci_upper": float(fit["ci_hi"][j]), "rows": int(fit["rows"]), "columns": int(fit["columns"]), "clusters": int(fit["clusters"])}
        if base_estimate is None:
            base_estimate = row["estimate"]
        row["difference_from_base"] = row["estimate"] - base_estimate
        if spec.get("wild_seed") is not None:
            result = regression.restricted_wild_cluster_t(y, x, fit, j, int(spec["wild_seed"]), int(wild["replicates"]), int(wild["batch"]),
                                                          wild["weights"], layout=wild["layout"], return_replicates=True)
            row.update({"wild_seed": int(spec["wild_seed"]), "wild_replicates": int(wild["replicates"]), "wild_p": result["wild_p"],
                        "wild_ci_lower": result["bootstrap_t_ci_lower"], "wild_ci_upper": result["bootstrap_t_ci_upper"]})
            replicate_frames.append(pd.DataFrame({"model": name, "replicate": np.arange(1, int(wild["replicates"]) + 1),
                                                  "estimate": result["beta_star"], "cr1_se": result["se_star"], "t": result["t_star"]}))
        target_rows.append(row)

    spec = settings["condition_slopes"]
    means = condition_means(trials, settings)
    slope_rows, slope_replicates = [], []
    for condition, seed in spec["seeds"].items():
        subset = means.loc[means[settings["valence"]].eq(int(condition))].reset_index(drop=True)
        y, x, terms = regression.formula_design(spec["formula"], subset)
        j = terms.index(spec["target"])
        fit = regression.ols_hc3(y, x, level)
        boot = regression.pairs_bootstrap_coefficient(y, x, j, int(seed), int(spec["replicates"]), level)
        slope_rows.append({"feedback_negative": int(condition), "n": int(fit["rows"]), "estimate": float(fit["beta"][j]),
                           "hc3_se": float(fit["se"][j]), "t": float(fit["t"][j]), "df": int(fit["df"]), "hc3_p": float(fit["p"][j]),
                           "hc3_ci_lower": float(fit["ci_lo"][j]), "hc3_ci_upper": float(fit["ci_hi"][j]), "bootstrap_seed": int(seed),
                           "bootstrap_replicates": int(spec["replicates"]), "bootstrap_p": boot["bootstrap_p"],
                           "bootstrap_ci_lower": boot["ci_lower"], "bootstrap_ci_upper": boot["ci_upper"]})
        slope_replicates.append(pd.DataFrame({"feedback_negative": int(condition), "replicate": np.arange(1, int(spec["replicates"]) + 1),
                                              "estimate": boot["estimates"]}))
    slopes = pd.DataFrame(slope_rows)
    slopes["hc3_p_holm"] = stats.holm_adjust(slopes["hc3_p"].to_numpy())
    slopes["bootstrap_p_holm"] = stats.holm_adjust(slopes["bootstrap_p"].to_numpy())
    return {"participant_controls": controls, "coefficients": pd.DataFrame(coefficient_rows), "targets": pd.DataFrame(target_rows),
            "wild_bootstrap_replicates": pd.concat(replicate_frames, ignore_index=True), "condition_means": means,
            "condition_slopes": slopes, "condition_slope_replicates": pd.concat(slope_replicates, ignore_index=True)}
