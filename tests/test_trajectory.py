"""Coefficient attribution with Q-learning trajectories on simulated sequences."""

from __future__ import annotations

import numpy as np
import pandas as pd

from fbeeg import qlearning
from fbeeg.behavior_recovery import residualize_on_reward
from fbeeg.config import load_analysis_config
from fbeeg.qlearning import QLearningParameters
from fbeeg.trajectory import recovery_summary, sufficient_statistic_projection, trajectory_design, trajectory_recovery

CONFIG = load_analysis_config()


def _participant(seed: int, true: QLearningParameters, refit: QLearningParameters, n_trials: int = 160):
    settings = CONFIG["behavior"]
    rng = np.random.default_rng(seed)
    pairs = np.array([[0, 1], [2, 3], [4, 5]])[rng.integers(0, 3, n_trials)]
    sequence = qlearning.simulate_choices(pairs, np.array(settings["recovery"]["reward_probabilities"]), true, seed, settings)
    z = qlearning.trajectory(sequence, true, settings)["prediction_error"]
    zhat = qlearning.trajectory(sequence, refit, settings)["prediction_error"]
    reward = sequence.reward
    x = 1 - reward
    z_perp, zhat_perp = residualize_on_reward(z, reward), residualize_on_reward(zhat, reward)
    row = {"r": np.corrcoef(x, z)[0, 1], "g": np.corrcoef(x, zhat)[0, 1], "rho": np.corrcoef(z_perp, zhat_perp)[0, 1],
           "true_residual_fraction": np.std(z_perp) / np.std(z), "fitted_residual_fraction": np.std(zhat_perp) / np.std(zhat), "n_trials": n_trials}
    return row, {"valence": x, "true_pe": z, "refit_pe": zhat}


def test_sufficient_statistics_match_trial_level_projection():
    row, traj = _participant(3, QLearningParameters(0.3, 0.15, 4.0), QLearningParameters(0.22, 0.2, 5.5))
    mapping, loading = sufficient_statistic_projection(pd.DataFrame([row]))
    design = trajectory_design(traj["valence"], traj["true_pe"], traj["refit_pe"], progression=False)
    assert np.max(np.abs(design["mapping"] - mapping[0])) < 1e-10
    covariance = design["noise_loading"] @ design["noise_loading"].T
    np.testing.assert_allclose(covariance, loading[0] @ loading[0].T, atol=1e-12)
    assert design["diagnostics"]["min_rank"] == design["diagnostics"]["n_columns"] == 3


def test_identical_refit_gives_identical_oracle_and_refit_coefficients():
    params = QLearningParameters(0.3, 0.15, 4.0)
    _, traj = _participant(4, params, params)
    for progression in (False, True):
        design = trajectory_design(traj["valence"], traj["true_pe"], traj["refit_pe"], progression)
        np.testing.assert_allclose(design["mapping"][:2], design["mapping"][2:], atol=1e-12)
        np.testing.assert_allclose(design["noise_loading"][:2], design["noise_loading"][2:], atol=1e-12)
        assert abs(design["diagnostics"]["PE_mapping"] - 1) < 1e-12 and abs(design["diagnostics"]["valence_mapping"]) < 1e-12


def test_trajectory_recovery_structure_and_checks():
    rows, trajectories = [], {}
    rng = np.random.default_rng(0)
    for i in range(8):
        ap, an = rng.uniform(0.1, 0.5, 2)
        true = QLearningParameters(ap, an, 4.0)
        refit = QLearningParameters(min(ap * 1.2, 0.9), an * 0.9, 4.5)
        row, traj = _participant(10 + i, true, refit)
        pid = f"p{i}"
        rows.append({"participant_id": pid, "group": "DEP" if i < 6 else "CTL", **row})
        trajectories[pid] = traj
    settings = {**CONFIG["fidelity"], "replicates": 40, "trajectory": {**CONFIG["fidelity"]["trajectory"], "assignments": 2}}
    out = trajectory_recovery(pd.DataFrame(rows), trajectories, settings)
    checks, recovery = out["checks"], out["recovery"]
    assert len(checks) == 2 * 6 and set(checks["participant_id"]) == {f"p{i}" for i in range(6)}
    assert (checks["relative_direct_ols_error"] < 1e-7).all()
    # sufficient-statistics comparison only for the design without progression
    assert checks.loc[~checks["progression"], "max_mapping_error_vs_summary"].max() < 1e-9
    assert checks.loc[checks["progression"], "max_mapping_error_vs_summary"].isna().all()
    assert len(recovery) == 2 * 2 * 3 * 3 * 5
    assert set(recovery["subset"]) == {"all", "support_gt_0.01", "condition_le_100", "condition_le_1000", "condition_le_10000"}
    summary = recovery_summary(recovery)
    assert len(summary) == 2 * 5 * 3 * 3
    assert (summary["oracle_target_detection_min"] <= summary["oracle_target_detection_max"]).all()
