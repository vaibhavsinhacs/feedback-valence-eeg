"""Tests of the outcome-comparator symptom models on small synthetic data."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fbeeg import outcome_comparators as oc
from fbeeg.latent_symptom_models import CHOSEN_VALUE

V, Q = "feedback_negative", CHOSEN_VALUE


def settings():
    return {
        "participant": "participant_id", "trial_keys": ["participant_id", "trial_number_phase"], "valence": V,
        "latent_models": ["separate_rate", "one_rate"], "sample": {"bdi": "bdi_total", "stai": "stai_trait_total", "elevated_min": 13},
        "moderators": ["stai_dep_z", "bdi_dep_z"], "pe_identity_tolerance": 1e-10, "confidence_level": 0.95,
        "outcomes": {"comparator_z": "comparator_feature_z"}, "reference_outcome": "theta_z",
        "direct_model": f"{{outcome}} ~ C(participant_id) + {V} + {V}:stai_dep_z + {V}:bdi_dep_z",
        "chosen_value_model": f"{{outcome}} ~ C(participant_id) + {V} + {Q} + {V}:{Q} + {V}:stai_dep_z + {Q}:bdi_dep_z",
        "wild_bootstrap": {"replicates": 99, "batch": 32, "weights": "choice", "reference_offset": 0, "comparison_offset": 100,
                           "chosen_value_offset": 200, "model_stride": 10},
        "comparisons": {"comparator": {"outcome": "comparator_z", "seed_base": 1000, "direct_wild_targets": [f"{V}:stai_dep_z"],
                                       "chosen_value_wild_targets": [f"{V}:stai_dep_z", f"{Q}:bdi_dep_z"]}},
    }


def synthetic(n_participants=12, n_trials=40, seed=0, slope=0.4):
    """Trials whose comparator outcome has a valence x STAI interaction of ``slope`` per STAI unit plus N(0, 1e-6^2) noise."""
    rng = np.random.default_rng(seed)
    trials, features, latents = [], [], []
    for i in range(n_participants):
        pid = f"sub-{i:02d}"
        bdi, stai = int(rng.integers(13, 40)), 40.0 + 3 * i
        q = rng.uniform(0.1, 0.9, n_trials)
        reward = rng.integers(0, 2, n_trials)
        offset = rng.normal()
        for t in range(n_trials):
            negative = 1 - int(reward[t])
            for model in ("separate_rate", "one_rate"):
                latents.append({"participant_id": pid, "trial_number_phase": t, "model": model, "reward": int(reward[t]),
                                "q_chosen_pre": q[t], "prediction_error_signed": reward[t] - q[t]})
            trials.append({"participant_id": pid, "trial_number_phase": t, V: negative, "bdi_total": bdi,
                           "stai_trait_total": stai, "theta_z": rng.normal()})
            features.append({"participant_id": pid, "trial_number_phase": t, V: negative,
                             "comparator_feature_z": offset + slope * negative * stai + 1e-6 * rng.normal()})
    return pd.DataFrame(trials), pd.DataFrame(features).sample(frac=1.0, random_state=1), pd.DataFrame(latents)


def test_attach_keeps_trial_order_and_values():
    trials, features, _ = synthetic()
    merged = oc.attach_conventional_outcomes(trials, features, settings())
    assert merged["trial_number_phase"].tolist() == trials["trial_number_phase"].tolist()
    expected = trials.merge(features, on=["participant_id", "trial_number_phase"], how="left")["comparator_feature_z"]
    assert np.array_equal(merged["comparator_z"].to_numpy(), expected.to_numpy())


def test_attach_rejects_missing_trials_and_valence_mismatch():
    trials, features, _ = synthetic()
    with pytest.raises(RuntimeError, match="without conventional features"):
        oc.attach_conventional_outcomes(trials, features.iloc[1:], settings())
    features.loc[features.index[0], V] = 1 - features.loc[features.index[0], V]
    with pytest.raises(RuntimeError, match="valence differs"):
        oc.attach_conventional_outcomes(trials, features, settings())


def test_direct_model_recovers_interaction_and_seeds_follow_rule():
    trials, features, latents = synthetic()
    result = oc.outcome_comparator_models(trials, features, latents, settings())
    c = result["coefficients"].set_index(["outcome", "latent_model", "specification", "term"])
    stai_sd = np.std(40.0 + 3 * np.arange(12), ddof=1)
    direct = c.loc[("comparator_z", "none", "direct_valence", f"{V}:stai_dep_z")]
    assert direct["estimate"] == pytest.approx(0.4 * stai_sd, rel=1e-5)
    assert direct["clusters"] == 12 and direct["df"] == 11
    assert c.loc[("comparator_z", "none", "direct_valence", f"{V}:bdi_dep_z"), "estimate"] == pytest.approx(0.0, abs=1e-5)
    # chosen value carries no signal: the valence x STAI coefficient is unchanged by adding it
    assert c.loc[("comparator_z", "separate_rate", "chosen_value", f"{V}:stai_dep_z"), "estimate"] == pytest.approx(0.4 * stai_sd, rel=1e-5)
    wild = result["wild_bootstrap"]
    assert wild["seed"].tolist() == [1000, 1100, 1200, 1201, 1210, 1211]
    assert set(wild["outcome"]) == {"theta_z", "comparator_z"}


def test_models_are_reproducible():
    trials, features, latents = synthetic(slope=0.0)
    features["comparator_feature_z"] += np.random.default_rng(3).normal(size=len(features))
    first = oc.outcome_comparator_models(trials, features, latents, settings())
    second = oc.outcome_comparator_models(trials, features, latents, settings())
    pd.testing.assert_frame_equal(first["wild_bootstrap"], second["wild_bootstrap"])
    assert first["wild_bootstrap"]["wild_p"].between(0, 1).all()
