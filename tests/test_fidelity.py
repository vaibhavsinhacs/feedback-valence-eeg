"""Tests for the residual-fidelity mapping and the controlled attribution simulation."""

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from scipy import stats as sps

from fbeeg import fidelity

VERIFICATION = {
    "coefficients": [0.23, 0.61],
    "draws": 3,
    "tolerances": {"projection": 1e-9, "pseudoinverse": 1e-8, "equal_models": 1e-10, "mapping": 1e-9},
}
SETTINGS = {
    "replicates": 200, "mechanisms": ["signed_pe", "valence", "null"], "noise_levels": [0.75, 2.0],
    "base_effect": 0.35, "symptom_slope": 0.275, "heterogeneity_sd": 0.35, "detection_alpha": 0.05,
    "criteria": {"recovery": 0.6, "target_detection": 0.6, "competing_detection": 0.2},
}


@pytest.mark.parametrize("r,g,rho", [(-0.965, -0.965, 0.5), (-0.8, -0.95, 0.8), (0.3, 0.5, -0.5), (0.0, 0.0, 0.0)])
def test_residual_mapping_equals_general_mapping(r, g, rho):
    f = fidelity.overall_fidelity(r, g, rho)
    assert np.allclose(fidelity.residual_attribution_mapping(r, g, rho), fidelity.attribution_mapping(r, g, f), atol=1e-12)


def test_mapping_identities():
    # Perfect fidelity with equal overlap: the fitted model attributes everything correctly.
    assert np.allclose(fidelity.residual_attribution_mapping(-0.8, -0.8, 1.0), (0.0, 1.0))
    # r = g: f = r^2 + (1 - r^2) rho, b_tilde = rho, a_tilde = r (1 - rho).
    r, rho = -0.965, 0.5
    assert fidelity.overall_fidelity(r, r, rho) == pytest.approx(r * r + (1 - r * r) * rho)
    assert np.allclose(fidelity.residual_attribution_mapping(r, r, rho), (r * (1 - rho), rho))
    # Fitted PE proportional to the generating PE plus independent noise (g = r f).
    r, f = -0.9, 0.8
    a_tilde, b_tilde = fidelity.attribution_mapping(r, r * f, f)
    assert b_tilde == pytest.approx(f * (1 - r * r) / (1 - (r * f) ** 2))
    assert a_tilde == pytest.approx(r * (1 - f * f) / (1 - (r * f) ** 2))


def test_controlled_designs_hit_target_geometry():
    r, g, rho = -0.9, -0.8, 0.5
    mapping, loading, error = fidelity.controlled_attribution_designs(r, g, 40, rho, 5, 11, 1011, VERIFICATION)
    assert mapping.shape == (5, 4, 2) and loading.shape == (5, 4, 80)
    assert error < 1e-9
    a_tilde, b_tilde = fidelity.residual_attribution_mapping(r, g, rho)
    assert np.allclose(mapping[:, 3, 1], b_tilde) and np.allclose(mapping[:, 2, 1], a_tilde)
    # The oracle model recovers unit effects exactly.
    assert np.allclose(mapping[:, :2, :], np.eye(2))


def test_noise_loading_reproduces_coefficient_covariance():
    rng = np.random.default_rng(3)
    design = fidelity.controlled_design(-0.5, -0.5, 0.8, 30, rng)
    p = fidelity.coefficient_projection(design)
    assert np.allclose(p["noise_loading"] @ p["noise_loading"].T, p["weights"] @ p["weights"].T, atol=1e-12)


def test_second_level_summary_matches_statsmodels():
    rng = np.random.default_rng(5)
    x = rng.normal(size=25)
    truth = 0.35 + 0.275 * x[:, None] + 0.35 * rng.normal(size=(25, 60))
    y = truth + rng.normal(size=(25, 60)) * np.exp(x[:, None] / 2)
    summary = fidelity.second_level_summary(x, y, truth, sps.t.ppf(0.975, 23))
    fits = [sm.OLS(y[:, j], sm.add_constant(x)).fit() for j in range(60)]
    assert summary["symptom_slope"] == pytest.approx(np.mean([fit.params[1] for fit in fits]))
    assert summary["detection"] == np.mean([fit.pvalues[1] < 0.05 for fit in fits])
    assert summary["hc3_detection"] == np.mean([fit.get_robustcov_results(cov_type="HC3", use_t=True).pvalues[1] < 0.05 for fit in fits])
    assert summary["recovery"] == pytest.approx(np.mean([np.corrcoef(y[:, j], truth[:, j])[0, 1] for j in range(60)]))
    spearman = [sps.spearmanr(y[:, j], truth[:, j]).statistic for j in range(60)]
    assert summary["spearman_recovery"] == pytest.approx(np.mean(spearman))
    assert summary["median_spearman_recovery"] == pytest.approx(np.median(spearman))


def test_perfect_fidelity_gives_identical_oracle_and_refit_rows():
    mapping, loading, _ = fidelity.controlled_attribution_designs(-0.8, -0.8, 40, 1.0, 20, 5, 1005, VERIFICATION)
    covariate = fidelity.normal_quantile_scores(20)
    rows = fidelity.simulate_attribution(mapping, loading, covariate, {"rho": 1.0}, {"all": np.ones(20, bool)}, 9, SETTINGS)
    for row in rows:
        assert row["oracle_target_detection"] == row["refit_target_detection"]
        if row["mechanism"] != "null":
            assert row["oracle_target_recovery"] == pytest.approx(row["refit_target_recovery"], abs=1e-12)
        else:
            assert np.isnan(row["oracle_target_recovery"]) and not row["oracle_pass"]


def test_simulation_is_deterministic_for_a_seed():
    mapping, loading, _ = fidelity.controlled_attribution_designs(-0.5, -0.5, 20, 0.5, 10, 1, 1001, VERIFICATION)
    covariate = fidelity.normal_quantile_scores(10)
    first = fidelity.simulate_attribution(mapping, loading, covariate, {}, {"all": np.ones(10, bool)}, 4, SETTINGS)
    second = fidelity.simulate_attribution(mapping, loading, covariate, {}, {"all": np.ones(10, bool)}, 4, SETTINGS)
    assert pd.DataFrame(first).equals(pd.DataFrame(second))


def test_stable_boundaries():
    cells = []
    for count, passed in zip([20, 40, 60, 100], [True, False, True, True]):
        cells.append({"grid": "equal", "r": 0.5, "g": 0.5, "rho": 1.0, "noise_sd": 1.25, "mechanism": "signed_pe", "trials_per_valence": count, "refit_pass": passed})
    for count, passed in zip([20, 40, 60, 100], [True, True, True, False]):
        cells.append({"grid": "equal", "r": 0.5, "g": 0.5, "rho": 0.5, "noise_sd": 1.25, "mechanism": "signed_pe", "trials_per_valence": count, "refit_pass": passed})
    bounds = fidelity.stable_boundaries(pd.DataFrame(cells), [20, 40, 60, 100], ["refit_pass"]).set_index("rho")
    assert bounds.loc[1.0, "refit_pass_stable_min"] == 60
    assert np.isnan(bounds.loc[0.5, "refit_pass_stable_min"])


def test_trial_noise_uses_direct_ols_for_every_draw():
    mapping, weights, _ = fidelity.controlled_attribution_designs(-.95, -.95, 20, .8, 4, 8, 200, VERIFICATION)
    scores = fidelity.normal_quantile_scores(4)
    latent, noise = fidelity.attribution_draws(weights, scores, 100, SETTINGS)
    rng = np.random.default_rng(100)
    rng.normal(size=latent.shape)
    designs = np.random.default_rng(8)
    for i in range(4):
        d = fidelity.controlled_design(-.95, -.95, .8, 20, designs)
        y = d["z"][:, None] * latent[i] + rng.normal(size=(40, latent.shape[1]))
        direct = np.vstack([np.linalg.lstsq(np.column_stack([d["base"], d[col]]), y, rcond=None)[0][-2:]
                            for col in ("z", "zhat")])
        np.testing.assert_allclose(noise[i] + mapping[i, :, 1, None] * latent[i], direct, atol=1e-12)
