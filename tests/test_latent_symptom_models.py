"""Tests of the learning-model-coordinate symptom models on small synthetic data."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fbeeg import latent_symptom_models as lsm

V, Q, P, N = "feedback_negative", lsm.CHOSEN_VALUE, lsm.POSITIVE_MAGNITUDE, lsm.NEGATIVE_MAGNITUDE


def settings(**overrides):
    base = {
        "participant": "participant_id", "trial_keys": ["participant_id", "trial_number_phase"], "valence": V,
        "latent_models": ["separate_rate"], "sample": {"bdi": "bdi_total", "stai": "stai_trait_total", "elevated_min": 13},
        "moderators": ["stai_dep_z", "bdi_dep_z"], "pe_identity_tolerance": 1e-10, "confidence_level": 0.95,
        "models": {
            "chosen_value": f"y ~ C(participant_id) + {V} + {Q} + {V}:{Q} + {V}:stai_dep_z + {Q}:stai_dep_z + {V}:bdi_dep_z + {Q}:bdi_dep_z",
            "pe_magnitude": f"y ~ C(participant_id) + {V} + {P} + {N} + {V}:stai_dep_z + {P}:stai_dep_z + {V}:bdi_dep_z + {P}:bdi_dep_z",
        },
        "wild_bootstrap": {"replicates": 99, "batch": 32, "weights": "choice", "seed_base": 11, "model_stride": 10,
                           "targets": [["chosen_value", f"{V}:stai_dep_z"]]},
        "leave_one_out_targets": [["chosen_value", f"{V}:stai_dep_z"]],
    }
    base.update(overrides)
    return base


def synthetic(n_participants=10, n_trials=40, seed=0):
    rng = np.random.default_rng(seed)
    latent_rows, trial_rows = [], []
    for i in range(n_participants):
        pid = f"sub-{i:02d}"
        bdi, stai = (int(rng.integers(13, 40)) if i < n_participants - 2 else 5), 40 + 3 * i
        q = rng.uniform(0.1, 0.9, n_trials)
        reward = rng.integers(0, 2, n_trials)
        for t in range(n_trials):
            latent_rows.append({"participant_id": pid, "trial_number_phase": t, "model": "separate_rate", "reward": int(reward[t]),
                                "q_chosen_pre": q[t], "prediction_error_signed": reward[t] - q[t]})
            if t % 5:  # EEG keeps a subset of the learning trials
                trial_rows.append({"participant_id": pid, "trial_number_phase": t, V: 1 - int(reward[t]), "bdi_total": bdi,
                                   "stai_trait_total": stai, "y": rng.normal() + 0.3 * (1 - reward[t])})
    return pd.DataFrame(trial_rows), pd.DataFrame(latent_rows)


def test_regressor_centring_and_binary_reward_identity():
    _, latents = synthetic()
    reg = lsm.latent_regressors(latents, "separate_rate", settings())
    assert np.allclose(reg.groupby("participant_id")[Q].mean(), 0.0, atol=1e-12)
    positive = reg[lsm.LATENT_VALENCE].eq(0)
    assert np.allclose(reg.loc[positive].groupby("participant_id")[P].mean(), 0.0, atol=1e-12)
    assert np.all(reg.loc[positive, N] == 0.0) and np.all(reg.loc[~positive, P] == 0.0)
    # positive feedback: |delta| = 1 - Q, so the centred magnitude is minus the valence-centred chosen value
    raw = latents.loc[positive.to_numpy()]
    q_cell = raw["q_chosen_pre"] - raw.groupby("participant_id")["q_chosen_pre"].transform("mean")
    assert np.allclose(reg.loc[positive, P].to_numpy(), -q_cell.to_numpy(), atol=1e-12)


def test_prediction_error_identity_is_enforced():
    _, latents = synthetic()
    latents.loc[3, "prediction_error_signed"] += 0.01
    with pytest.raises(RuntimeError, match="reward minus chosen value"):
        lsm.latent_regressors(latents, "separate_rate", settings())


def test_elevated_sample_standardizes_scores():
    trials, _ = synthetic()
    sample = lsm.elevated_sample(trials, settings())
    scores = sample.drop_duplicates("participant_id")
    assert scores["participant_id"].nunique() == 8 and scores["bdi_total"].min() >= 13
    for column in ("stai_dep_z", "bdi_dep_z"):
        assert abs(scores[column].mean()) < 1e-12 and abs(scores[column].std(ddof=1) - 1.0) < 1e-12


def test_symptom_terms():
    terms = ["Intercept", V, Q, f"{V}:{Q}", f"{V}:stai_dep_z", f"{V}:{Q}:bdi_dep_z"]
    assert lsm.symptom_terms(terms, ["stai_dep_z", "bdi_dep_z"]) == [f"{V}:stai_dep_z", f"{V}:{Q}:bdi_dep_z"]


def test_models_run_and_are_reproducible():
    trials, latents = synthetic()
    first = lsm.latent_symptom_models(trials, latents, settings())
    second = lsm.latent_symptom_models(trials, latents, settings())
    coefficients = first["coefficients"]
    assert set(coefficients["specification"]) == {"chosen_value", "pe_magnitude"}
    assert len(coefficients) == 8 and coefficients["clusters"].eq(8).all()
    assert first["wild_bootstrap"]["seed"].tolist() == [11]
    assert 0 < first["wild_bootstrap"]["wild_p"].iloc[0] <= 1
    assert len(first["leave_one_out"]) == 8 and first["leave_one_out_summary"]["n_refits"].tolist() == [8]
    pd.testing.assert_frame_equal(first["wild_bootstrap"], second["wild_bootstrap"])


def test_valence_mismatch_is_detected():
    trials, latents = synthetic()
    trials.loc[trials.index[0], V] = 1 - trials.loc[trials.index[0], V]
    with pytest.raises(RuntimeError, match="valence differs"):
        lsm.latent_symptom_models(trials, latents, settings())
