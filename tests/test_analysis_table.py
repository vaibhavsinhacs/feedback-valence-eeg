"""Tests of the trial-level analysis table: theta join, symptom scores, within-participant z-scores."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fbeeg.analysis_table import bdi_group, join_theta, participant_symptoms, residual_on, symptom_table

SETTINGS = {"bdi_column": "bdi", "stai_column": "stai", "bdi_bands": {"low_max": 6, "elevated_min": 13},
            "columns": {"group": "group", "complete": "complete", "bdi_z": "bdi_z", "stai_z": "stai_z",
                        "stai_residual": "stai_res", "stai_residual_z": "stai_res_z"}}


def trials() -> pd.DataFrame:
    rng = np.random.default_rng(3)
    frame = pd.DataFrame({"participant_id": np.repeat(["p1", "p2", "p3"], 6), "trial_number_phase": np.tile(np.arange(1, 7), 3),
                          "reward": np.tile([0, 1], 9), "signed_pe_raw": rng.normal(size=18)})
    return frame


def test_join_keeps_regressor_order_and_drops_trials_without_theta():
    regressors = trials()
    theta = regressors[["participant_id", "trial_number_phase", "reward"]].iloc[::-1].drop(index=[4, 10]).copy()
    theta["theta"] = np.arange(len(theta), dtype=float)
    joined = join_theta(regressors, theta, ["reward"])
    assert len(joined) == 16
    assert joined[["participant_id", "trial_number_phase"]].equals(regressors.drop(index=[4, 10])[["participant_id", "trial_number_phase"]].reset_index(drop=True))
    assert list(joined.columns) == [*regressors.columns, "theta"]


def test_join_rejects_disagreeing_shared_column():
    regressors = trials()
    theta = regressors[["participant_id", "trial_number_phase", "reward"]].copy()
    theta.loc[2, "reward"] = 1 - theta.loc[2, "reward"]
    with pytest.raises(ValueError, match="reward"):
        join_theta(regressors, theta, ["reward"])


def test_bdi_bands_follow_the_cutoffs():
    groups = bdi_group(pd.Series([0, 6, 7, 12, 13, None]), low_max=7, elevated_min=13)
    assert groups.tolist() == ["low_bdi_le_7", "low_bdi_le_7", "low_bdi_le_7", "intermediate_bdi_8_to_12",
                               "elevated_bdi_ge_13", "missing"]


def test_residual_is_orthogonal_to_predictor_and_mean_zero():
    rng = np.random.default_rng(0)
    x = pd.Series(rng.normal(size=40))
    y = 2.0 + 0.7 * x + pd.Series(rng.normal(size=40))
    residual = residual_on(x, y)
    assert abs(residual.mean()) < 1e-12
    assert abs(float(np.dot(residual, x))) < 1e-10


def test_symptom_scores_use_complete_participants_only():
    participants = pd.DataFrame({"participant_id": ["p1", "p2", "p3", "p4"], "bdi": [2, 14, 9, None], "stai": [30, 55, 41, 38]})
    symptoms = participant_symptoms(participants, SETTINGS)
    complete = symptoms["complete"]
    assert complete.tolist() == [True, True, True, False]
    assert np.isnan(symptoms.loc[3, "bdi_z"]) and np.isnan(symptoms.loc[3, "stai_res"])
    np.testing.assert_allclose(symptoms.loc[complete, "bdi_z"].std(ddof=1), 1.0)
    np.testing.assert_allclose(symptoms.loc[complete, "stai_res_z"].mean(), 0.0, atol=1e-12)


def test_within_participant_z_names_and_moments():
    base = trials()
    participants = pd.DataFrame({"participant_id": ["p1", "p2", "p3"], "bdi": [2, 14, 9], "stai": [30, 55, 41]})
    table = symptom_table(base, participant_symptoms(participants, SETTINGS), ["signed_pe_raw", "trial_number_phase"])
    for column in ("signed_pe_within_participant_z", "trial_progression_within_participant_z"):
        grouped = table.groupby("participant_id")[column]
        np.testing.assert_allclose(grouped.mean(), 0.0, atol=1e-12)
        np.testing.assert_allclose(grouped.std(ddof=1), 1.0)
    assert (table["bdi"].groupby(table["participant_id"]).nunique() == 1).all()
