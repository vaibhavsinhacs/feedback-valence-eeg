"""Predictor geometry of the within-participant valence and prediction-error (PE) designs (ds003474).

Builds the participant regression designs and reports valence-PE correlations, condition numbers,
coefficient estimability, residual PE variation and the adjusted PE coefficient's noise SE.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

from fbeeg import stats
from fbeeg.analysis_table import boolean_column, participant_label

NUISANCE_COLUMNS = ["rt_z", "progression_z"]

MODEL_COLUMNS: dict[str, list[str]] = {
    "null": [],
    "valence": ["valence_z"],
    "signed_pe": ["signed_pe_z"],
    "joint_valence_signed_pe": ["valence_z", "signed_pe_z"],
    "unsigned_surprise": ["unsigned_surprise_z"],
    "within_loss_magnitude": ["within_loss_magnitude_z"],
}


def design_trials(trials: pd.DataFrame, sample: Mapping[str, Any], columns: Mapping[str, str]) -> pd.DataFrame:
    """Trials of the analysed participants with design columns standardized within participant.

    Keeps participants with ``sample['complete_column']`` true and score >= ``sample['minimum_score']``.
    Signed PE, response time and progression arrive standardized (signed_pe_z, rt_z, progression_z);
    with z(.) using ddof=1, valence_z = z(negative-feedback indicator), unsigned_surprise_z =
    z(|signed_pe_z|) and within_loss_magnitude_z = z(indicator * |signed_pe_z|). Input columns are
    kept; rows are ordered by participant and ``columns['trial_order']`` with a fresh RangeIndex.
    """
    frame = trials.copy()
    frame["participant_id"] = frame["participant_id"].map(participant_label)
    complete = boolean_column(frame[sample["complete_column"]])
    selected = frame.loc[complete & pd.to_numeric(frame[sample["score_column"]], errors="raise").ge(sample["minimum_score"])].copy()

    valence = columns["valence"]
    selected[valence] = pd.to_numeric(selected[valence], errors="raise").astype(int)
    selected["symptom_z"] = pd.to_numeric(selected[columns["symptom"]], errors="raise")
    selected["signed_pe_z"] = pd.to_numeric(selected[columns["signed_pe"]], errors="raise")
    selected["rt_z"] = pd.to_numeric(selected[columns["response_time"]], errors="raise")
    selected["progression_z"] = pd.to_numeric(selected[columns["progression"]], errors="raise")

    parts = []
    for _, part in selected.groupby("participant_id", sort=True):
        # Trial numbers are unique within participant, so the sort is unambiguous.
        part = part.sort_values(columns["trial_order"]).copy()
        indicator = part[valence].to_numpy(dtype=float)
        magnitude = np.abs(part["signed_pe_z"].to_numpy(dtype=float))
        part["valence_z"] = stats.zscore(indicator)
        part["unsigned_surprise_z"] = stats.zscore(magnitude)
        loss_magnitude = indicator * magnitude
        if float(loss_magnitude.std(ddof=1)) <= 0:
            raise ValueError("Within-loss magnitude is constant for a participant.")
        part["within_loss_magnitude_z"] = stats.zscore(loss_magnitude)
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def design_matrix(frame: pd.DataFrame, model: str) -> tuple[np.ndarray, list[str]]:
    """Participant design matrix [1, rt_z, progression_z, model predictors] and its column names.

    Predictor names drop the ``_z`` suffix (e.g. 'valence', 'signed_pe').
    """
    if model not in MODEL_COLUMNS:
        raise ValueError(f"Unknown model: {model}")
    columns = [np.ones(len(frame), dtype=float)] + [frame[c].to_numpy(dtype=float) for c in NUISANCE_COLUMNS]
    names = ["intercept", *NUISANCE_COLUMNS]
    for column in MODEL_COLUMNS[model]:
        columns.append(frame[column].to_numpy(dtype=float))
        names.append(column[: -len("_z")])
    return np.column_stack(columns), names


def coefficient_weight(design: np.ndarray, index: int, estimability_tolerance: float) -> tuple[np.ndarray, dict[str, Any]]:
    """Minimum-norm least-squares weight vector of one coefficient, with rank diagnostics.

    w = row ``index`` of the pseudoinverse X+ (estimate w'y). The coefficient is estimable when e_index
    lies in the row space of X: ||e - X+ X e|| <= ``estimability_tolerance``. The effective condition
    number uses singular values above eps * max(shape) * s_max.
    """
    x = np.asarray(design, dtype=float)
    if not np.isfinite(x).all():
        raise ValueError("Design contains non-finite values.")
    rank = int(np.linalg.matrix_rank(x))
    n_columns = int(x.shape[1])
    pseudoinverse = np.linalg.pinv(x)
    weight = pseudoinverse[int(index), :]
    target = np.zeros(n_columns, dtype=float)
    target[int(index)] = 1.0
    residual = float(np.linalg.norm(target - (pseudoinverse @ x) @ target))
    singular_values = np.linalg.svd(x, compute_uv=False)
    positive = singular_values[singular_values > np.finfo(float).eps * max(x.shape) * singular_values.max()]
    effective_condition = float(positive.max() / positive.min()) if len(positive) > 0 else math.inf
    return weight, {
        "rank": rank,
        "n_columns": n_columns,
        "rank_deficient": bool(rank < n_columns),
        "target_estimable": bool(residual <= estimability_tolerance),
        "estimability_residual": residual,
        "condition_number_effective": effective_condition,
    }


def residualize(values: np.ndarray, design: np.ndarray) -> np.ndarray:
    """Least-squares residuals y - X b of ``values`` (vector or columns) on ``design``."""
    return values - design @ np.linalg.lstsq(design, values, rcond=None)[0]


def participant_geometry(
    trials: pd.DataFrame,
    noise_sd: float,
    estimability_tolerance: float,
    carry_columns: Sequence[str] = (),
) -> pd.DataFrame:
    """Per-participant geometry of the joint design X = [1, rt_z, progression_z, valence_z, signed_pe_z].

    r and partial_r (after residualizing on the nuisance columns) are valence-PE correlations;
    partial_vif = 1 / (1 - partial_r^2) (inf if |partial_r| >= 1); residual_pe_sd is the SD of PE
    after also removing valence; pe_noise_se = noise_sd ||w|| is the adjusted PE coefficient's SE under
    independent homoscedastic noise. ``carry_columns`` are copied from each participant's first trial.
    """
    rows = []
    for participant, part in trials.groupby("participant_id", sort=True):
        x, _ = design_matrix(part, "joint_valence_signed_pe")
        valence, pe = x[:, 3:].T
        adjusted = residualize(x[:, 3:], x[:, :3])
        r = np.corrcoef(valence, pe)[0, 1]
        partial_r = np.corrcoef(adjusted.T)[0, 1]
        weight, diagnostics = coefficient_weight(x, 4, estimability_tolerance)
        row = {
            "participant_id": participant,
            "n_trials": len(part),
            "r": r,
            "partial_r": partial_r,
            "partial_vif": 1 / (1 - partial_r * partial_r) if abs(partial_r) < 1 else np.inf,
            "condition_number": np.linalg.cond(x),
            "rank": diagnostics["rank"],
            "target_estimable": diagnostics["target_estimable"],
            "estimability_residual": diagnostics["estimability_residual"],
            "residual_pe_sd": residualize(pe, x[:, :4]).std(ddof=1),
            "pe_noise_se": noise_sd * np.linalg.norm(weight),
        }
        for column in carry_columns:
            row[column] = part[column].iloc[0]
        rows.append(row)
    return pd.DataFrame(rows)


def pooled_predictor_geometry(valence: np.ndarray, signed_pe: np.ndarray, vif_floor: float) -> dict[str, float]:
    """Pooled valence-PE correlation r, VIF and condition number of [1, valence, signed_pe].

    VIF = 1 / max(1 - r^2, ``vif_floor``).
    """
    matrix = np.column_stack([np.ones(len(valence)), valence, signed_pe])
    condition = float(np.linalg.cond(matrix))
    correlation = float(scipy_stats.pearsonr(valence, signed_pe).statistic)
    return {
        "predictor_correlation": correlation,
        "joint_vif": float(1.0 / max(1.0 - correlation**2, vif_floor)),
        "joint_condition_number": condition,
    }


def design_summary(trials: pd.DataFrame, estimability_tolerance: float, vif_floor: float) -> dict[str, Any]:
    """Pooled geometry plus participant estimability fractions and rank-deficient count for the joint design.

    The rank-deficient count is the maximum over the adjusted valence and PE coefficients.
    """
    estimable = {3: [], 4: []}
    deficient = {3: [], 4: []}
    for _, part in trials.groupby("participant_id", sort=True):
        x, _ = design_matrix(part.reset_index(drop=True), "joint_valence_signed_pe")
        for index in (3, 4):
            _, diagnostics = coefficient_weight(x, index, estimability_tolerance)
            estimable[index].append(diagnostics["target_estimable"])
            deficient[index].append(diagnostics["rank_deficient"])
    pooled = pooled_predictor_geometry(
        trials["valence_z"].to_numpy(dtype=float), trials["signed_pe_z"].to_numpy(dtype=float), vif_floor
    )
    return {
        "n_participants": int(trials["participant_id"].nunique()),
        "n_trials": int(len(trials)),
        **pooled,
        "joint_participant_estimable_fraction_valence": float(np.asarray(estimable[3], dtype=bool).mean()),
        "joint_participant_estimable_fraction_signed_pe": float(np.asarray(estimable[4], dtype=bool).mean()),
        "joint_rank_deficient_participant_count": max(int(np.sum(deficient[3])), int(np.sum(deficient[4]))),
    }


def run_geometry(trials: pd.DataFrame, sample: Mapping[str, Any], settings: Mapping[str, Any]) -> dict[str, pd.DataFrame]:
    """Design trials, per-participant geometry and design summary (``geometry`` config section)."""
    design = design_trials(trials, sample, settings["columns"])
    participants = participant_geometry(
        design, settings["pe_noise_sd"], settings["estimability_tolerance"], settings["participant_flags"]
    )
    summary = design_summary(design, settings["estimability_tolerance"], settings["vif_floor"])
    predictors = design[[settings["columns"]["valence"], "signed_pe_z"]].copy()
    predictors.columns = ["feedback_negative", "signed_pe_z"]
    return {"participant_geometry": participants, "design_summary": pd.DataFrame([summary]), "predictors": predictors}
