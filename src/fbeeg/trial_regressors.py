"""Trialwise Q-learning latents and valence-conditioned prediction-error regressors (ds003474).

Also the per-participant support of the PE magnitude within each valence and structural checks of the regressors.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from fbeeg import qlearning
from fbeeg.behavior_fit import participant_sequences
from fbeeg.qlearning import QLearningParameters

LATENT_COLUMNS = [
    "rl_model", "rl_identifiability_flag", "trial_index_zero_based", "chosen_index", "unchosen_index",
    "q_chosen_pre", "q_unchosen_pre", "choice_probability", "choice_log_probability",
    "prediction_error_signed", "prediction_error_absolute", "prediction_error_positive",
    "prediction_error_negative", "prediction_error_negative_absolute", "alpha_used", "q_chosen_post",
]
SUPPORT_MEASURES = [
    "n_trials", "pe_magnitude_mean", "pe_magnitude_sd", "pe_magnitude_minimum", "pe_magnitude_maximum",
    "pe_magnitude_range", "pe_magnitude_unique_exact", "pe_magnitude_within_sum_squares",
]
TRIAL_SUPPORT_COLUMNS = [
    "pe_magnitude_mean_positive", "pe_magnitude_mean_negative", "pe_magnitude_sd_positive", "pe_magnitude_sd_negative",
    "positive_pe_practically_low_variance", "negative_pe_practically_low_variance", "pe_practically_low_variance_both",
    "pe_practically_low_variance_either", "pe_exactly_degenerate_either", "pe_support_flag",
]


def model_fits(fits: pd.DataFrame, model: str) -> pd.DataFrame:
    """Rows of ``fits`` for ``model`` (one per participant), without the model column; raises on duplicates."""
    if "model" not in fits.columns:
        raise ValueError("The fit table needs a 'model' column.")
    selected = fits.loc[fits["model"].astype("string").eq(model)].drop(columns="model")
    if selected.empty:
        raise ValueError(f"No fits for model {model!r}.")
    if selected["participant_id"].duplicated().any():
        raise ValueError(f"Duplicate participants among the {model} fits.")
    return selected.reset_index(drop=True)


def trial_latents(trials: pd.DataFrame, fits: pd.DataFrame, model: str, settings: Mapping[str, Any]) -> pd.DataFrame:
    """Latents of every training trial at the participant's fitted parameters (``qlearning.trajectory``).

    Values are taken before feedback: Q_t(a_t), Q_t(u_t), P(a_t), delta_t = r_t - Q_t(a_t), |delta_t|,
    max(delta_t, 0), min(delta_t, 0), |min(delta_t, 0)|, alpha used and Q_{t+1}(a_t). One-rate fits use ``alpha``
    when present; ``identifiability_flag`` defaults to 'none'; ``settings`` is the ``behavior`` section. One row
    per trial keyed by ``participant_id`` and ``trial_number_phase`` (order of ``participant_sequences``).
    """
    selected = model_fits(fits, model).set_index("participant_id")
    frames = []
    for item in participant_sequences(trials):
        pid = item["participant_id"]
        if pid not in selected.index:
            raise ValueError(f"No {model} fit for {pid}.")
        row = selected.loc[pid]
        if model == "one_rate" and "alpha" in selected.columns and pd.notna(row["alpha"]):
            parameters = QLearningParameters(float(row["alpha"]), float(row["alpha"]), float(row["beta"]))
        else:
            parameters = QLearningParameters(float(row["alpha_positive"]), float(row["alpha_negative"]), float(row["beta"]))
        sequence = item["sequence"]
        path = qlearning.trajectory(sequence, parameters, settings)
        delta = path["prediction_error"]
        flag = str(row["identifiability_flag"]) if "identifiability_flag" in selected.columns and pd.notna(row["identifiability_flag"]) else "none"
        frames.append(pd.DataFrame({
            "participant_id": pid,
            "trial_number_phase": item["trials"]["trial_number_phase"].to_numpy(),
            "rl_model": model,
            "rl_identifiability_flag": flag,
            "trial_index_zero_based": np.arange(sequence.n_trials),
            "chosen_index": sequence.chosen,
            "unchosen_index": sequence.unchosen,
            "q_chosen_pre": path["q_chosen_pre"],
            "q_unchosen_pre": path["q_unchosen_pre"],
            "choice_probability": path["choice_probability"],
            "choice_log_probability": np.log(path["choice_probability"]),
            "prediction_error_signed": delta,
            "prediction_error_absolute": np.abs(delta),
            "prediction_error_positive": np.maximum(delta, 0.0),
            "prediction_error_negative": np.minimum(delta, 0.0),
            "prediction_error_negative_absolute": np.abs(np.minimum(delta, 0.0)),
            "alpha_used": path["alpha_used"],
            "q_chosen_post": path["q_chosen_post"],
        }))
    return pd.concat(frames, ignore_index=True)


def trial_regressors(trials: pd.DataFrame, latents: pd.DataFrame, keys: Sequence[str]) -> pd.DataFrame:
    """Training trials (input row order kept) joined one-to-one with ``latents`` on ``keys``, plus regressors.

    feedback_positive = reward, feedback_negative = 1 - reward, signed_pe_raw = delta, pe_magnitude_raw = |delta|;
    positive_/negative_pe_magnitude = |delta| 1[valence], 0 on the other valence;
    pe_magnitude_within_participant_valence_centered = |delta_t| - mean of |delta| in the trial's participant-by-
    valence cell, also split by valence. Centring within each cell makes the valence-split centred regressors
    orthogonal to the valence indicators within participant. Raises ValueError when the key sets differ or repeat.
    """
    keys = list(keys)
    if trials.duplicated(keys).any() or latents.duplicated(keys).any():
        raise ValueError("Trial keys repeat.")
    if set(map(tuple, trials[keys].to_numpy())) != set(map(tuple, latents[keys].to_numpy())):
        raise ValueError("Trials and latents cover different trials.")
    table = trials.assign(_row=np.arange(len(trials))).merge(latents, on=keys, how="inner", validate="one_to_one", sort=False)
    table = table.sort_values("_row", kind="stable").drop(columns="_row").reset_index(drop=True)
    table["feedback_positive"] = table["reward"].astype(int)
    table["feedback_negative"] = 1 - table["feedback_positive"]
    table["signed_pe_raw"] = table["prediction_error_signed"].astype(float)
    table["pe_magnitude_raw"] = table["prediction_error_absolute"].astype(float)
    positive = table["feedback_positive"].eq(1)
    negative = table["feedback_negative"].eq(1)
    table["positive_pe_magnitude"] = np.where(positive, table["pe_magnitude_raw"], 0.0)
    table["negative_pe_magnitude"] = np.where(negative, table["pe_magnitude_raw"], 0.0)
    cell_mean = table.groupby(["participant_id", "feedback_valence"], observed=True)["pe_magnitude_raw"].transform("mean")
    centred = table["pe_magnitude_raw"] - cell_mean
    table["pe_magnitude_within_participant_valence_centered"] = centred
    table["positive_pe_within_participant_valence_centered"] = np.where(positive, centred, 0.0)
    table["negative_pe_within_participant_valence_centered"] = np.where(negative, centred, 0.0)
    return table


def pe_support(table: pd.DataFrame, fits: pd.DataFrame, model: str, fit_columns: Sequence[str],
               practical_sd: float, exact_sd: float) -> pd.DataFrame:
    """Per-participant support of the PE magnitude within each valence, with the model's fit columns.

    Columns ``<measure>_<valence>`` for ``SUPPORT_MEASURES`` (SD with ddof = 1, 0 for a single trial),
    ``<valence>_pe_practically_low_variance`` (SD <= ``practical_sd``), ``<valence>_pe_exactly_degenerate``
    (SD <= ``exact_sd``), their both/either combinations and ``pe_support_flag`` (exactly_degenerate >
    practical_low_variance_both_valences > practical_low_variance_one_valence > adequate_within_valence_variation),
    then the available ``fit_columns``. Sorted by participant; raises ValueError unless every participant has
    trials of both valences.
    """
    valence = table["feedback_valence"].astype("string")
    per_participant = valence.groupby(table["participant_id"], observed=True).nunique()
    if not set(valence.dropna().unique()) == {"positive", "negative"} or valence.isna().any() or not per_participant.eq(2).all():
        raise ValueError("Every participant needs trials of both valences (positive and negative).")
    grouped = (table.groupby(["participant_id", "feedback_valence"], observed=True)["pe_magnitude_raw"]
               .agg(n_trials="size", pe_magnitude_mean="mean", pe_magnitude_sd="std", pe_magnitude_minimum="min",
                    pe_magnitude_maximum="max", pe_magnitude_unique_exact="nunique").reset_index())
    grouped["pe_magnitude_sd"] = grouped["pe_magnitude_sd"].fillna(0.0)
    grouped["pe_magnitude_range"] = grouped["pe_magnitude_maximum"] - grouped["pe_magnitude_minimum"]
    squares = table[["participant_id", "feedback_valence"]].assign(
        _sq=table["pe_magnitude_within_participant_valence_centered"].to_numpy(dtype=float) ** 2)
    within = (squares.groupby(["participant_id", "feedback_valence"], observed=True)["_sq"].sum()
              .rename("pe_magnitude_within_sum_squares").reset_index())
    grouped = grouped.merge(within, on=["participant_id", "feedback_valence"], how="left", validate="one_to_one")
    wide = grouped.pivot(index="participant_id", columns="feedback_valence", values=SUPPORT_MEASURES)
    wide.columns = [f"{measure}_{valence}" for measure, valence in wide.columns]
    support = wide.reset_index()
    for valence in ("positive", "negative"):
        sd = support[f"pe_magnitude_sd_{valence}"]
        support[f"{valence}_pe_practically_low_variance"] = sd.le(practical_sd)
        support[f"{valence}_pe_exactly_degenerate"] = sd.le(exact_sd)
    low_pos, low_neg = support["positive_pe_practically_low_variance"], support["negative_pe_practically_low_variance"]
    support["pe_practically_low_variance_both"] = low_pos & low_neg
    support["pe_practically_low_variance_either"] = low_pos | low_neg
    support["pe_exactly_degenerate_either"] = support["positive_pe_exactly_degenerate"] | support["negative_pe_exactly_degenerate"]
    support["pe_support_flag"] = np.select(
        [support["pe_exactly_degenerate_either"], support["pe_practically_low_variance_both"], support["pe_practically_low_variance_either"]],
        ["exactly_degenerate", "practical_low_variance_both_valences", "practical_low_variance_one_valence"],
        default="adequate_within_valence_variation")
    selected = model_fits(fits, model)
    carried = ["participant_id", *[c for c in fit_columns if c in selected.columns and c != "participant_id"]]
    support = support.merge(selected[carried], on="participant_id", how="left", validate="one_to_one")
    return support.sort_values("participant_id", kind="stable").reset_index(drop=True)


def attach_support(table: pd.DataFrame, support: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    """Trial table with those of ``columns`` present in ``support`` added per participant (many-to-one)."""
    carried = ["participant_id", *[c for c in columns if c in support.columns and c != "participant_id"]]
    return table.merge(support[carried], on="participant_id", how="left", validate="many_to_one")


def design_diagnostics(table: pd.DataFrame, predictors: Sequence[str]) -> dict[str, Any]:
    """Rank, column count and 2-norm condition number of [1, z(predictors)] (z with ddof = 0; constant -> 0)."""
    columns = []
    for name in predictors:
        values = table[name].to_numpy(dtype=float)
        sd = float(np.std(values, ddof=0))
        columns.append(np.zeros_like(values) if sd == 0.0 else (values - float(np.mean(values))) / sd)
    predictors_z = np.column_stack(columns)
    design = np.column_stack([np.ones(len(table)), predictors_z])
    return {"rank": int(np.linalg.matrix_rank(design)), "columns": int(design.shape[1]),
            "condition_number": float(np.linalg.cond(design)),
            "max_abs_predictor_correlation": float(np.max(np.abs(np.corrcoef(predictors_z, rowvar=False)[np.triu_indices(len(columns), 1)])))}


def regressor_checks(table: pd.DataFrame, support: pd.DataFrame, keys: Sequence[str], limits: Mapping[str, float],
                     design_predictors: Sequence[str]) -> pd.DataFrame:
    """Structural checks of the regressor table (columns check, value, limit, passed).

    Unique trial keys; valence-split regressors zero on the other valence; |sum| of the centred PE magnitude in
    every participant-by-valence cell <= ``limits['centred_sum']``; [1, z(design_predictors)] full rank with
    condition number < ``limits['condition_number']`` and max |predictor correlation| <
    ``limits['predictor_correlation']``; one support row per participant.
    """
    rows = []

    def add(name: str, value: Any, limit: Any, passed: bool) -> None:
        rows.append({"check": name, "value": value, "limit": limit, "passed": bool(passed)})

    duplicates = int(table.duplicated(list(keys)).sum())
    add("duplicate_trial_keys", duplicates, 0, duplicates == 0)
    positive = table["feedback_positive"].eq(1)
    off = int((table.loc[~positive, ["positive_pe_magnitude", "positive_pe_within_participant_valence_centered"]] != 0).to_numpy().sum()
              + (table.loc[positive, ["negative_pe_magnitude", "negative_pe_within_participant_valence_centered"]] != 0).to_numpy().sum())
    add("nonzero_off_valence_values", off, 0, off == 0)
    cell_sum = float(table.groupby(["participant_id", "feedback_valence"], observed=True)[
        "pe_magnitude_within_participant_valence_centered"].sum().abs().max())
    add("max_abs_centred_cell_sum", cell_sum, limits["centred_sum"], cell_sum <= limits["centred_sum"])
    design = design_diagnostics(table, design_predictors)
    add("design_rank_deficit", design["columns"] - design["rank"], 0, design["rank"] == design["columns"])
    add("design_condition_number", design["condition_number"], limits["condition_number"], design["condition_number"] < limits["condition_number"])
    add("design_max_abs_predictor_correlation", design["max_abs_predictor_correlation"], limits["predictor_correlation"],
        design["max_abs_predictor_correlation"] < limits["predictor_correlation"])
    extra = len(support) - int(table["participant_id"].nunique())
    add("support_rows_minus_participants", extra, 0, extra == 0 and not support["participant_id"].duplicated().any())
    return pd.DataFrame(rows)
