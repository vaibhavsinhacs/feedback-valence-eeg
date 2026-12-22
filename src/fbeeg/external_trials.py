"""Retained-trial tables of ds004532: session eligibility by trial counts, and trial joins for analysis.

Eligibility (settings ``eligibility``): a session is eligible at level n when it retains at least n positive
and n negative trials (measurement, reliability and fixed-count levels); cohort tables count eligible sessions.
Trial joins are one-to-one on (analysis_role, participant_id, session_id, pooled_event_index), every row must
match and shared columns must agree; rows are sorted by these keys.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

SESSION_KEYS = ["analysis_role", "participant_id", "session_id"]
KEYS = ["analysis_role", "participant_id", "session_id", "pooled_event_index"]
VALENCE = {8: "positive", 9: "negative"}


def as_bool(values: pd.Series) -> pd.Series:
    """True/False from booleans or their text form."""
    return values.astype(str).str.strip().str.lower().eq("true")


def valence_register(epochs: pd.DataFrame, events: pd.DataFrame, onset_atol: float) -> pd.DataFrame:
    """One session's epoch register joined one-to-one on pooled_event_index with its feedback events.

    Adds feedback_marker and feedback_valence (marker 8 positive, 9 negative); onsets must agree within
    ``onset_atol`` seconds and the events-file onset is kept. Rows sorted by pooled_event_index.
    """
    ordered = epochs.sort_values("pooled_event_index")
    merged = ordered.merge(events, on="pooled_event_index", how="left", validate="one_to_one", suffixes=("_epochs", "_events"))
    if merged["feedback_marker"].isna().any():
        raise ValueError("Epochs without a feedback event.")
    if not np.allclose(merged["feedback_onset_s_epochs"].to_numpy(dtype=float), merged["feedback_onset_s_events"].to_numpy(dtype=float),
                       rtol=0.0, atol=float(onset_atol)):
        raise ValueError("Epoch and event onsets differ.")
    merged["feedback_onset_s"] = merged["feedback_onset_s_events"]
    return merged.drop(columns=["feedback_onset_s_epochs", "feedback_onset_s_events"])


def ineligibility_reason(positive: int, negative: int, minimum: int) -> str:
    """"positive<n", "negative<n", both joined by ";", or "" when both counts reach n."""
    return ";".join(f"{name}<{minimum}" for name, count in (("positive", positive), ("negative", negative)) if count < minimum)


def session_eligibility(register: pd.DataFrame, settings: Mapping[str, Any]) -> dict[str, Any]:
    """Input and retained trials per valence and the eligibility flags of one session's valence register."""
    retained = as_bool(register["retained"])
    valence = register["feedback_valence"]
    positive = int((retained & valence.eq("positive")).sum())
    negative = int((retained & valence.eq("negative")).sum())
    measurement, reliability = int(settings["measurement_min"]), int(settings["reliability_min"])
    row = {"input_positive_trials": int(valence.eq("positive").sum()), "input_negative_trials": int(valence.eq("negative").sum()),
           "retained_positive_trials": positive, "retained_negative_trials": negative, "retained_total_trials": positive + negative,
           f"measurement_eligible_{measurement}_per_valence": positive >= measurement and negative >= measurement,
           "measurement_ineligibility_reason": ineligibility_reason(positive, negative, measurement),
           f"reliability_eligible_{reliability}_per_valence": positive >= reliability and negative >= reliability,
           "reliability_ineligibility_reason": ineligibility_reason(positive, negative, reliability)}
    for level in settings["fixed_counts"]:
        row[f"fixed_{int(level)}_eligible"] = positive >= int(level) and negative >= int(level)
    return row


def cohort_eligibility(sessions: pd.DataFrame, settings: Mapping[str, Any]) -> pd.DataFrame:
    """Per analysis_role: sessions, eligible sessions per level, minimum and median retained trials per valence."""
    measurement = f"measurement_eligible_{int(settings['measurement_min'])}_per_valence"
    reliability = f"reliability_eligible_{int(settings['reliability_min'])}_per_valence"
    rows = []
    for role, frame in sessions.groupby("analysis_role", dropna=False):
        row = {"analysis_role": role, "technical_included_sessions": len(frame), "measurement_eligible_sessions": int(frame[measurement].sum()),
               "measurement_ineligible_sessions": int((~frame[measurement].astype(bool)).sum()), "reliability_eligible_sessions": int(frame[reliability].sum())}
        for level in settings["fixed_counts"]:
            row[f"fixed_{int(level)}_eligible_sessions"] = int(frame[f"fixed_{int(level)}_eligible"].sum())
        row.update({"minimum_retained_positive": int(frame["retained_positive_trials"].min()), "minimum_retained_negative": int(frame["retained_negative_trials"].min()),
                    "median_retained_positive": float(frame["retained_positive_trials"].median()),
                    "median_retained_negative": float(frame["retained_negative_trials"].median())})
        rows.append(row)
    return pd.DataFrame(rows).sort_values("analysis_role").reset_index(drop=True)


def _one_to_one(left: pd.DataFrame, right: pd.DataFrame, suffixes: tuple[str, str]) -> pd.DataFrame:
    for frame in (left, right):
        if frame.duplicated(KEYS).any():
            raise ValueError("Duplicate trial keys.")
    merged = left.merge(right, on=KEYS, how="inner", validate="one_to_one", suffixes=suffixes, indicator=True)
    if len(merged) != len(left) or len(merged) != len(right) or not merged["_merge"].eq("both").all():
        raise ValueError("Trial keys do not match one to one.")
    return merged.drop(columns="_merge")


def feature_label_table(features: pd.DataFrame, labels: pd.DataFrame, outcome_columns: Sequence[str]) -> pd.DataFrame:
    """Trial features joined with feedback labels, adding negative_indicator (1 for negative feedback).

    Onsets must be exactly equal in both tables; markers 8 and 9 must carry positive and negative valence.
    """
    merged = _one_to_one(features, labels, ("_feature", "_label"))
    if not np.array_equal(merged["feedback_onset_s_feature"].to_numpy(float), merged["feedback_onset_s_label"].to_numpy(float)):
        raise ValueError("Feature and label onsets differ.")
    merged["feedback_onset_s"] = merged["feedback_onset_s_feature"]
    marker = pd.to_numeric(merged["feedback_marker"]).astype(int)
    if not marker.map(VALENCE).eq(merged["feedback_valence"].astype(str)).all():
        raise ValueError("Feedback markers and valence disagree.")
    merged["negative_indicator"] = merged["feedback_valence"].eq("negative").astype(int)
    columns = [*KEYS, "feedback_onset_s", "feedback_marker", "feedback_valence", "negative_indicator", *outcome_columns]
    return merged[columns].sort_values(KEYS).reset_index(drop=True)


def predictor_table(trials: pd.DataFrame, predictors: pd.DataFrame, predictor_columns: Sequence[str]) -> pd.DataFrame:
    """``trials`` (from :func:`feature_label_table`) with the predictor columns appended.

    feedback_marker, feedback_valence and negative_indicator must agree between the two tables.
    """
    shared = ["feedback_marker", "feedback_valence", "negative_indicator"]
    merged = _one_to_one(trials, predictors[[*KEYS, *shared, *predictor_columns]], ("_outcome", "_predictor"))
    for column in shared:
        if not merged[f"{column}_outcome"].astype(str).eq(merged[f"{column}_predictor"].astype(str)).all():
            raise ValueError(f"{column} differs between the trial and predictor tables.")
    merged["feedback_marker"] = pd.to_numeric(merged["feedback_marker_outcome"]).astype(int)
    merged["feedback_valence"] = merged["feedback_valence_outcome"].astype(str)
    merged["negative_indicator"] = pd.to_numeric(merged["negative_indicator_outcome"]).astype(int)
    columns = [c for c in trials.columns] + [c for c in predictor_columns]
    return merged[columns].sort_values(KEYS).reset_index(drop=True)
