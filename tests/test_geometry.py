"""Tests for the participant design geometry, on synthetic data."""

import numpy as np
import pandas as pd
import pytest

from fbeeg import geometry, stats


def orthogonal_to(vector: np.ndarray, basis: np.ndarray) -> np.ndarray:
    return vector - basis @ np.linalg.lstsq(basis, vector, rcond=None)[0]


def participant_frame(valence: np.ndarray, pe: np.ndarray, rt: np.ndarray, progression: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "participant_id": "sub-001",
            "valence_z": stats.zscore(valence),
            "signed_pe_z": stats.zscore(pe),
            "rt_z": stats.zscore(rt),
            "progression_z": stats.zscore(progression),
        }
    )


def test_residualize_is_idempotent_and_orthogonal():
    rng = np.random.default_rng(0)
    design = np.column_stack([np.ones(40), rng.normal(size=(40, 2))])
    values = rng.normal(size=(40, 3))
    once = geometry.residualize(values, design)
    assert np.allclose(geometry.residualize(once, design), once, atol=1e-12)
    assert np.allclose(design.T @ once, 0.0, atol=1e-10)


def test_orthogonal_predictors_have_unit_vif_and_zero_partial_r():
    rng = np.random.default_rng(1)
    n = 60
    ones = np.ones(n)
    rt = rng.normal(size=n)
    progression = orthogonal_to(rng.normal(size=n), np.column_stack([ones, rt]))
    valence = orthogonal_to(rng.normal(size=n), np.column_stack([ones, rt, progression]))
    pe = orthogonal_to(rng.normal(size=n), np.column_stack([ones, rt, progression, valence]))
    frame = participant_frame(valence, pe, rt, progression)
    row = geometry.participant_geometry(frame, noise_sd=1.0, estimability_tolerance=1e-8).iloc[0]
    assert row["partial_r"] == pytest.approx(0.0, abs=1e-12)
    assert row["partial_vif"] == pytest.approx(1.0, abs=1e-12)
    assert row["rank"] == 5 and row["target_estimable"]
    # With PE orthogonal to the other columns its residual SD is its own SD (1 after standardizing).
    assert row["residual_pe_sd"] == pytest.approx(1.0, rel=1e-12)


def test_partial_correlation_matches_closed_form_for_one_covariate():
    rng = np.random.default_rng(2)
    n = 200
    rt = rng.normal(size=n)
    valence = (rng.random(n) < 0.5).astype(float)
    pe = -0.8 * valence + 0.4 * rt + rng.normal(scale=0.5, size=n)
    # Progression orthogonal to everything else, so adjusting for it changes nothing.
    progression = orthogonal_to(rng.normal(size=n), np.column_stack([np.ones(n), rt, valence, pe]))
    frame = participant_frame(valence, pe, rt, progression)
    row = geometry.participant_geometry(frame, noise_sd=1.0, estimability_tolerance=1e-8).iloc[0]
    r = np.corrcoef(np.vstack([valence, pe, rt]))
    expected = (r[0, 1] - r[0, 2] * r[1, 2]) / np.sqrt((1 - r[0, 2] ** 2) * (1 - r[1, 2] ** 2))
    assert row["r"] == pytest.approx(r[0, 1], rel=1e-12)
    assert row["partial_r"] == pytest.approx(expected, rel=1e-10)
    assert row["partial_vif"] == pytest.approx(1 / (1 - expected**2), rel=1e-9)


def test_pe_noise_se_equals_ols_standard_error():
    rng = np.random.default_rng(3)
    n = 80
    valence = (rng.random(n) < 0.5).astype(float)
    pe = -valence + rng.normal(scale=0.6, size=n)
    frame = participant_frame(valence, pe, rng.normal(size=n), np.arange(n, dtype=float))
    row = geometry.participant_geometry(frame, noise_sd=1.25, estimability_tolerance=1e-8).iloc[0]
    x, _ = geometry.design_matrix(frame, "joint_valence_signed_pe")
    # ||row j of X+|| = sqrt([(X'X)^-1]_jj) for a full-rank design.
    assert row["pe_noise_se"] == pytest.approx(1.25 * np.sqrt(np.linalg.inv(x.T @ x)[4, 4]), rel=1e-10)
    assert row["condition_number"] == pytest.approx(np.linalg.cond(x), rel=1e-12)


def test_estimability_fails_for_duplicated_predictor():
    rng = np.random.default_rng(4)
    x = np.column_stack([np.ones(30), rng.normal(size=(30, 2))])
    _, full = geometry.coefficient_weight(x, 2, 1e-8)
    assert full["target_estimable"] and not full["rank_deficient"]
    duplicated = np.column_stack([x, x[:, 2]])
    weight, diagnostics = geometry.coefficient_weight(duplicated, 3, 1e-8)
    assert diagnostics["rank"] == 3 and diagnostics["rank_deficient"]
    assert not diagnostics["target_estimable"]
    # The minimum-norm solution splits a duplicated coefficient equally.
    assert np.allclose(weight, geometry.coefficient_weight(duplicated, 2, 1e-8)[0])


def test_design_trials_selects_sample_and_standardizes_within_participant():
    rng = np.random.default_rng(5)
    rows = []
    for p, (bdi, complete) in enumerate([(20, True), (15, True), (5, True), (30, False)]):
        for t in rng.permutation(30):
            rows.append(
                {
                    "participant_id": p + 1,
                    "trial_number_phase": int(t),
                    "feedback_negative": int(rng.random() < 0.4) if t > 1 else t,
                    "signed_pe_within_participant_z": rng.normal(),
                    "stai_z_complete_cases": 0.1 * p,
                    "bdi_total": bdi,
                    "has_complete_symptoms": complete,
                    "response_time_within_participant_z": rng.normal(),
                    "trial_progression_within_participant_z": t / 30,
                }
            )
    sample = {"complete_column": "has_complete_symptoms", "score_column": "bdi_total", "minimum_score": 13}
    columns = {
        "valence": "feedback_negative",
        "symptom": "stai_z_complete_cases",
        "signed_pe": "signed_pe_within_participant_z",
        "response_time": "response_time_within_participant_z",
        "progression": "trial_progression_within_participant_z",
        "trial_order": "trial_number_phase",
    }
    out = geometry.design_trials(pd.DataFrame(rows), sample, columns)
    assert out["participant_id"].unique().tolist() == ["sub-001", "sub-002"]
    for _, part in out.groupby("participant_id"):
        assert part["trial_number_phase"].tolist() == list(range(30))
        for column in ["valence_z", "unsigned_surprise_z", "within_loss_magnitude_z"]:
            assert part[column].mean() == pytest.approx(0.0, abs=1e-12)
            assert part[column].std(ddof=1) == pytest.approx(1.0, rel=1e-12)
        loss = part["feedback_negative"] * part["signed_pe_z"].abs()
        assert np.allclose(stats.zscore(loss.to_numpy()), part["within_loss_magnitude_z"])


def test_pooled_geometry_vif_and_floor():
    rng = np.random.default_rng(6)
    v = rng.normal(size=100)
    pe = -0.9 * v + 0.3 * rng.normal(size=100)
    pooled = geometry.pooled_predictor_geometry(v, pe, 1e-12)
    r = np.corrcoef(v, pe)[0, 1]
    assert pooled["predictor_correlation"] == pytest.approx(r, rel=1e-12)
    assert pooled["joint_vif"] == pytest.approx(1 / (1 - r**2), rel=1e-12)
    assert geometry.pooled_predictor_geometry(v, 2 * v, 1e-6)["joint_vif"] == pytest.approx(1e6)
