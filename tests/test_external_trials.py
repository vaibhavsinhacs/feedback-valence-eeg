"""Tests of ds004532 valence registers, session eligibility and trial joins."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fbeeg.external_trials import (KEYS, cohort_eligibility, feature_label_table, ineligibility_reason, predictor_table,
                                   session_eligibility, valence_register)

RULES = {"measurement_min": 3, "reliability_min": 4, "fixed_counts": [2, 5], "onset_atol": 1e-9}


def epochs_and_events(n: int = 10) -> tuple[pd.DataFrame, pd.DataFrame]:
    epochs = pd.DataFrame({"pooled_event_index": np.arange(n)[::-1], "feedback_onset_s": np.arange(n)[::-1] * 2.0 + 1.0,
                           "retained": [True] * n})
    events = pd.DataFrame({"pooled_event_index": np.arange(n), "feedback_onset_s": np.arange(n) * 2.0 + 1.0,
                           "feedback_marker": [8, 9] * (n // 2), "feedback_valence": ["positive", "negative"] * (n // 2)})
    return epochs, events


def test_register_is_sorted_and_carries_event_valence():
    epochs, events = epochs_and_events()
    register = valence_register(epochs, events, 1e-9)
    assert register["pooled_event_index"].tolist() == list(range(10))
    assert register["feedback_valence"].tolist() == events["feedback_valence"].tolist()


def test_register_rejects_onset_mismatch():
    epochs, events = epochs_and_events()
    events.loc[3, "feedback_onset_s"] += 1e-6
    with pytest.raises(ValueError, match="onsets"):
        valence_register(epochs, events, 1e-9)


def test_eligibility_levels_and_reasons():
    epochs, events = epochs_and_events()
    epochs.loc[epochs["pooled_event_index"].isin([1, 3]), "retained"] = False  # two negatives rejected: 5 positive, 3 negative
    row = session_eligibility(valence_register(epochs, events, 1e-9), RULES)
    assert (row["retained_positive_trials"], row["retained_negative_trials"]) == (5, 3)
    assert row["measurement_eligible_3_per_valence"] and not row["reliability_eligible_4_per_valence"]
    assert row["reliability_ineligibility_reason"] == "negative<4"
    assert row["fixed_2_eligible"] and not row["fixed_5_eligible"]
    assert ineligibility_reason(1, 1, 2) == "positive<2;negative<2"


def test_cohort_summary_counts_sessions():
    sessions = pd.DataFrame({"analysis_role": ["a", "a", "b"], "retained_positive_trials": [5, 2, 7], "retained_negative_trials": [3, 6, 1],
                             "measurement_eligible_3_per_valence": [True, False, False], "reliability_eligible_4_per_valence": [False, False, False],
                             "fixed_2_eligible": [True, True, False], "fixed_5_eligible": [False, False, False]})
    summary = cohort_eligibility(sessions, RULES)
    assert summary["measurement_eligible_sessions"].tolist() == [1, 0]
    assert summary["fixed_2_eligible_sessions"].tolist() == [2, 0]
    assert summary.loc[0, "median_retained_negative"] == 4.5


def tables(n: int = 6) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    keys = pd.DataFrame({"analysis_role": "a", "participant_id": "sub-001", "session_id": "ses-01", "pooled_event_index": np.arange(n)})
    onsets = np.arange(n) * 3.5 + 0.25
    features = keys.assign(feedback_onset_s=onsets, theta=np.linspace(-1, 1, n)).iloc[::-1]
    markers = np.array([8, 9] * (n // 2))
    labels = keys.assign(feedback_onset_s=onsets, feedback_marker=markers, feedback_valence=np.where(markers == 8, "positive", "negative"))
    predictors = labels.assign(negative_indicator=(markers == 9).astype(int), pe=np.linspace(0.5, -0.5, n))
    return features, labels, predictors


def test_feature_labels_are_sorted_with_indicator():
    features, labels, _ = tables()
    trials = feature_label_table(features, labels, ["theta"])
    assert trials["pooled_event_index"].tolist() == list(range(6))
    assert trials["negative_indicator"].tolist() == [0, 1, 0, 1, 0, 1]
    assert list(trials.columns) == [*KEYS, "feedback_onset_s", "feedback_marker", "feedback_valence", "negative_indicator", "theta"]


def test_mismatched_onsets_or_valence_are_rejected():
    features, labels, _ = tables()
    shifted = features.copy()
    shifted["feedback_onset_s"] += 1e-12
    with pytest.raises(ValueError, match="onsets"):
        feature_label_table(shifted, labels, ["theta"])
    flipped = labels.copy()
    flipped.loc[0, "feedback_valence"] = "negative"
    with pytest.raises(ValueError, match="valence"):
        feature_label_table(features, flipped, ["theta"])


def test_predictors_join_one_to_one():
    features, labels, predictors = tables()
    model = predictor_table(feature_label_table(features, labels, ["theta"]), predictors, ["pe"])
    np.testing.assert_array_equal(model["pe"], predictors["pe"])
    with pytest.raises(ValueError, match="one to one"):
        predictor_table(feature_label_table(features, labels, ["theta"]), predictors.iloc[:-1], ["pe"])
