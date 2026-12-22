"""Trial-level analysis table of ds003474: regressors joined with FCz theta, plus participant symptom scores.

Also parses participant identifiers and Boolean flag columns of trial tables.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

KEYS = ["participant_id", "trial_number_phase"]


def join_theta(regressors: pd.DataFrame, theta: pd.DataFrame, shared_columns: Sequence[str]) -> pd.DataFrame:
    """Inner one-to-one join of learning-trial regressors with single-trial theta, in regressor order.

    Keys (participant_id, trial_number_phase); theta rows are the retained EEG epochs and each needs a
    regressor row. ``shared_columns`` must be equal on every joined row; theta-only columns are appended.
    """
    for frame in (regressors, theta):
        if frame.duplicated(KEYS).any():
            raise ValueError("Duplicate trial keys.")
    left = regressors.set_index(KEYS)
    right = theta.set_index(KEYS)
    missing = right.index.difference(left.index)
    if len(missing):
        raise ValueError(f"{len(missing)} theta rows without a regressor row")
    for column in shared_columns:
        a = left.loc[right.index, column]
        b = right[column]
        if not (a.astype(str).to_numpy() == b.astype(str).to_numpy()).all():
            raise ValueError(f"Column {column} differs between the regressor and theta tables.")
    theta_only = [c for c in theta.columns if c not in regressors.columns]
    return regressors.merge(theta[[*KEYS, *theta_only]], on=KEYS, how="inner", validate="one_to_one", sort=False)


def bdi_group(values: pd.Series, low_max: int, elevated_min: int) -> pd.Series:
    """BDI-II band label of each value.

    low_bdi_le_<low_max>, intermediate_bdi_<low_max + 1>_to_<elevated_min - 1>,
    elevated_bdi_ge_<elevated_min>, or missing.
    """
    numeric = pd.to_numeric(values, errors="coerce").astype(float)
    groups = pd.Series("missing", index=values.index, dtype="string")
    groups.loc[numeric <= low_max] = f"low_bdi_le_{low_max}"
    groups.loc[(numeric > low_max) & (numeric < elevated_min)] = f"intermediate_bdi_{low_max + 1}_to_{elevated_min - 1}"
    groups.loc[numeric >= elevated_min] = f"elevated_bdi_ge_{elevated_min}"
    return groups


def sample_z(values: pd.Series) -> pd.Series:
    """(x - mean) / SD (ddof 1)."""
    numeric = pd.to_numeric(values, errors="raise").astype(float)
    sd = float(numeric.std(ddof=1))
    if not np.isfinite(sd) or sd <= 0:
        raise ValueError("Sample SD is not positive.")
    return (numeric - float(numeric.mean())) / sd


def residual_on(predictor: pd.Series, outcome: pd.Series) -> pd.Series:
    """Residuals of outcome ~ 1 + predictor (OLS by lstsq) on rows where both are present; NaN elsewhere."""
    x = pd.to_numeric(predictor, errors="coerce").astype(float)
    y = pd.to_numeric(outcome, errors="coerce").astype(float)
    complete = x.notna() & y.notna()
    design = np.column_stack([np.ones(int(complete.sum())), x[complete].to_numpy(dtype=float)])
    target = y[complete].to_numpy(dtype=float)
    coefficients, _, rank, _ = np.linalg.lstsq(design, target, rcond=None)
    if rank != 2:
        raise ValueError("Residualization design is rank deficient.")
    residuals = pd.Series(np.nan, index=predictor.index, dtype=float)
    residuals.loc[complete] = target - design @ coefficients
    return residuals


def participant_symptoms(participants: pd.DataFrame, settings: Mapping[str, Any]) -> pd.DataFrame:
    """Participant symptom columns: BDI-II band, completeness, z-scores and BDI-residualized STAI.

    Complete = BDI and STAI both present. Over complete participants: BDI and STAI z-scores (ddof 1),
    STAI residualized on raw BDI by OLS with intercept, and that residual's z-score. Output names come
    from ``settings['columns']``.
    """
    names = settings["columns"]
    bdi, stai = participants[settings["bdi_column"]], participants[settings["stai_column"]]
    out = participants[["participant_id"]].copy()
    out[settings["bdi_column"]] = bdi
    out[settings["stai_column"]] = stai
    out[names["group"]] = bdi_group(bdi, int(settings["bdi_bands"]["low_max"]), int(settings["bdi_bands"]["elevated_min"]))
    complete = pd.to_numeric(bdi, errors="coerce").notna() & pd.to_numeric(stai, errors="coerce").notna()
    out[names["complete"]] = complete
    for column, source in ((names["bdi_z"], bdi), (names["stai_z"], stai)):
        out[column] = np.nan
        out.loc[complete, column] = sample_z(source[complete])
    out[names["stai_residual"]] = residual_on(bdi, stai)
    out[names["stai_residual_z"]] = np.nan
    out.loc[complete, names["stai_residual_z"]] = sample_z(out.loc[complete, names["stai_residual"]])
    return out


def within_participant_z(table: pd.DataFrame, source: str) -> pd.Series:
    """(x - participant mean) / participant SD (ddof 1); every participant needs SD > 0."""
    numeric = pd.to_numeric(table[source], errors="raise").astype(float)
    grouped = numeric.groupby(table["participant_id"], sort=False)
    sds = grouped.transform(lambda values: values.std(ddof=1))
    if (sds.isna() | sds.le(0)).any():
        raise ValueError(f"Within-participant SD of {source} is not positive.")
    return (numeric - grouped.transform("mean")) / sds


def symptom_table(base: pd.DataFrame, symptoms: pd.DataFrame, z_columns: Sequence[str]) -> pd.DataFrame:
    """Many-to-one join of participant symptoms onto the trials, plus within-participant z-scores.

    Every participant must match. Each of ``z_columns`` gets ``<column>_within_participant_z``, except
    ``response_time_sec``, ``trial_number_phase`` and ``signed_pe_raw``, which become
    response_time_, trial_progression_ and signed_pe_within_participant_z.
    """
    overlap = sorted(set(symptoms.columns) - {"participant_id"} & set(base.columns))
    if overlap:
        raise ValueError(f"Symptom columns already in the base table: {overlap}")
    table = base.merge(symptoms, on="participant_id", how="left", sort=False, validate="many_to_one", indicator=True)
    if not table["_merge"].eq("both").all():
        raise ValueError("Participants without symptom rows.")
    table = table.drop(columns="_merge")
    special = {"response_time_sec": "response_time_within_participant_z", "trial_number_phase": "trial_progression_within_participant_z",
               "signed_pe_raw": "signed_pe_within_participant_z"}
    for column in z_columns:
        table[special.get(column, f"{column}_within_participant_z")] = within_participant_z(table, column)
    return table


def participant_label(value: Any) -> str:
    """Canonical BIDS label 'sub-NNN' for numeric identifiers; other values unchanged."""
    text = str(value).strip()
    lowered = text.lower()
    suffix = lowered[4:] if lowered.startswith("sub-") else lowered
    return f"sub-{int(suffix):03d}" if suffix.isdigit() else text


def boolean_column(series: pd.Series) -> pd.Series:
    """Parse a Boolean column stored as bool, 'true'/'false' or '1'/'0' (any case); raises on other values."""
    if pd.api.types.is_bool_dtype(series):
        return series.astype(bool)
    mapped = series.astype(str).str.strip().str.lower().map({"true": True, "false": False, "1": True, "0": False})
    if mapped.isna().any():
        invalid = series.loc[mapped.isna()].astype(str).drop_duplicates().tolist()
        raise ValueError("Unrecognized Boolean values: " + " | ".join(invalid))
    return mapped.astype(bool)
