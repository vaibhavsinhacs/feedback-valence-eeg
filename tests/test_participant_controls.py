"""Tests of the participant-control models, HC3 regression and bootstrap helpers on small synthetic data."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from fbeeg import participant_controls as pc
from fbeeg import regression

V, S = "feedback_negative", "stai_z"


def settings():
    return {
        "participant": "participant_id", "valence": V, "sample": {"bdi": "bdi_total", "elevated_min": 13}, "outcome": "y", "stai": S,
        "reinforcement_probability": "p_chosen", "training_accuracy": "train_accuracy", "confidence_level": 0.95,
        "base_model": f"y ~ C(participant_id) + rt + {V} + {V}:{S}", "target": f"{V}:{S}",
        "models": {"no_controls": {"controls": [], "wild_seed": None},
                   "eeg_trial_count": {"controls": ["eeg_trial_count_z"], "wild_seed": 5},
                   "all_controls": {"controls": ["eeg_trial_count_z", "training_accuracy_z"], "wild_seed": 6}},
        "wild_bootstrap": {"replicates": 49, "batch": 16, "weights": "choice", "layout": "replicate_major"},
        "condition_slopes": {"means": {"mean_y": "y", "mean_rt": "rt"}, "formula": f"mean_y ~ {S} + mean_rt", "target": S,
                             "replicates": 99, "seeds": {0: 1, 1: 2}},
    }


def synthetic(n_participants=14, seed=0):
    rng = np.random.default_rng(seed)
    rows, behavior = [], []
    for i in range(n_participants):
        pid = f"sub-{i:02d}"
        stai = rng.normal()
        for t in range(int(rng.integers(20, 40))):
            negative = int(rng.integers(0, 2))
            rows.append({"participant_id": pid, "trial": t, V: negative, "bdi_total": 5 if i == 0 else 20, S: stai,
                         "rt": rng.normal(), "p_chosen": rng.uniform(), "y": 0.5 * negative * stai + rng.normal()})
        behavior.append({"participant_id": pid, "train_accuracy": rng.uniform(0.5, 0.9)})
    return pd.DataFrame(rows), pd.DataFrame(behavior)


def test_control_table_counts_and_standardization():
    table, behavior = synthetic()
    trials = pc.elevated_trials(table, settings())
    controls = pc.participant_control_table(trials, behavior, settings())
    assert len(controls) == 13 and "sub-00" not in set(controls["participant_id"])
    counts = trials.groupby("participant_id").size()
    assert np.array_equal(controls.set_index("participant_id")["eeg_trial_count"].to_numpy(), counts.to_numpy(dtype=float))
    np.testing.assert_allclose(controls["positive_feedback_count"] + controls["negative_feedback_count"], controls["eeg_trial_count"])
    for column in [c for c in controls.columns if c.endswith("_z")]:
        assert abs(controls[column].mean()) < 1e-12 and abs(controls[column].std(ddof=1) - 1) < 1e-12


def test_ols_hc3_matches_statsmodels():
    rng = np.random.default_rng(1)
    x = sm.add_constant(rng.normal(size=(40, 2)))
    y = x @ np.array([0.2, 1.0, -0.5]) + rng.normal(size=40) * (1 + np.abs(x[:, 1]))
    fit = regression.ols_hc3(y, x)
    reference = sm.OLS(y, x).fit(cov_type="HC3")
    np.testing.assert_allclose(fit["beta"], reference.params, rtol=1e-12)
    np.testing.assert_allclose(fit["se"], reference.bse, rtol=1e-10)
    assert fit["df"] == 37


def test_pairs_bootstrap_is_reproducible_and_detects_a_slope():
    rng = np.random.default_rng(2)
    x = np.column_stack([np.ones(30), rng.normal(size=30)])
    y = 2.0 * x[:, 1] + 0.1 * rng.normal(size=30)
    first = regression.pairs_bootstrap_coefficient(y, x, 1, seed=3, replicates=199)
    second = regression.pairs_bootstrap_coefficient(y, x, 1, seed=3, replicates=199)
    assert np.array_equal(first["estimates"], second["estimates"])
    assert first["bootstrap_p"] == pytest.approx(2 / 200)
    assert first["ci_lower"] < 2.0 < first["ci_upper"]


def test_replicate_major_wild_bootstrap_does_not_depend_on_block_size():
    table, _ = synthetic()
    y, x, terms = regression.formula_design(f"y ~ C(participant_id) + rt + {V} + {V}:{S}", table)
    fit = regression.least_squares_cr1(y, x, table["participant_id"].to_numpy())
    j = terms.index(f"{V}:{S}")
    small = regression.restricted_wild_cluster_t(y, x, fit, j, 7, 50, 3, "choice", layout="replicate_major", return_replicates=True)
    large = regression.restricted_wild_cluster_t(y, x, fit, j, 7, 50, 64, "choice", layout="replicate_major", return_replicates=True)
    column = regression.restricted_wild_cluster_t(y, x, fit, j, 7, 50, 64, "choice", return_replicates=True)
    np.testing.assert_allclose(small["t_star"], large["t_star"], rtol=1e-12)
    assert not np.allclose(large["t_star"], column["t_star"])


def test_control_models_run():
    table, behavior = synthetic()
    result = pc.control_models(table, behavior, settings())
    targets = result["targets"].set_index("model")
    assert targets.loc["no_controls", "difference_from_base"] == 0.0
    assert targets["clusters"].eq(13).all() and targets.loc["all_controls", "columns"] == targets.loc["no_controls", "columns"] + 2
    assert targets["wild_seed"].dropna().tolist() == [5, 6]
    assert len(result["wild_bootstrap_replicates"]) == 2 * 49
    slopes = result["condition_slopes"]
    assert slopes["feedback_negative"].tolist() == [0, 1] and (slopes["bootstrap_p_holm"] >= slopes["bootstrap_p"]).all()
    assert len(result["condition_means"]) == 26
