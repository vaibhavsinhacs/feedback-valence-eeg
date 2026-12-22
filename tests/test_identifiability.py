"""Tests for the exact-design recovery simulation, on synthetic designs."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats as scipy_stats

from fbeeg import config, geometry, identifiability

SAMPLE = {"complete_column": "complete", "score_column": "bdi", "minimum_score": 13}
COLUMNS = {
    "valence": "negative",
    "symptom": "stai",
    "signed_pe": "pe",
    "response_time": "rt",
    "progression": "progression",
    "trial_order": "trial_number_phase",
}


def synthetic_design_trials(n_participants=24, n_trials=80, overlap=0.3, seed=0):
    """Design trials with a weakly overlapping valence and PE (well-conditioned designs)."""
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(n_participants):
        stai = rng.normal()
        for t in range(n_trials):
            negative = int(rng.random() < 0.5)
            rows.append(
                {
                    "participant_id": f"sub-{p + 1:03d}",
                    "trial_number_phase": t,
                    "negative": negative,
                    "pe": -overlap * negative + rng.normal(),
                    "rt": rng.normal(),
                    "progression": t / n_trials,
                    "stai": stai,
                    "bdi": 20,
                    "complete": True,
                }
            )
    return geometry.design_trials(pd.DataFrame(rows), SAMPLE, COLUMNS)


def settings():
    return config.load_analysis_config()["identifiability"]


def build(trials):
    s = settings()
    return identifiability.build_exact_design(trials, s["models"], s["estimators"], 1e-8, 1e-12, 2)


def test_noiseless_outcomes_return_the_generating_coefficients():
    trials = synthetic_design_trials()
    design = build(trials)
    latent = np.random.default_rng(1).normal(size=(design["n_participants"], 3))
    for mechanism, estimator in [("valence", "valence_direct"), ("signed_pe", "signed_pe_adjusted_for_valence"), ("unsigned_surprise", "unsigned_surprise")]:
        signal = identifiability.mechanism_signal(design["trials"], latent, mechanism, [0.7, 0.7])
        estimates = identifiability.participant_coefficients(design, signal)
        assert np.allclose(estimates[estimator], latent, atol=1e-10)
    mixed = identifiability.mechanism_signal(design["trials"], latent, "mixed_valence_signed_pe", [0.7, 0.7])
    estimates = identifiability.participant_coefficients(design, mixed)
    assert np.allclose(estimates["valence_adjusted_for_pe"], 0.7 * latent, atol=1e-10)
    assert np.allclose(estimates["signed_pe_adjusted_for_valence"], 0.7 * latent, atol=1e-10)


def test_bic_selects_the_generating_model_on_a_well_conditioned_design():
    trials = synthetic_design_trials(seed=2)
    design = build(trials)
    s = settings()
    rng = np.random.default_rng(3)
    for mechanism, model in [("valence", "valence"), ("signed_pe", "signed_pe"), ("null", "null")]:
        latent = 0.6 + 0.2 * rng.normal(size=(design["n_participants"], 20))
        signal = identifiability.mechanism_signal(design["trials"], latent, mechanism, [0.7, 0.7])
        outcomes = signal + rng.normal(size=signal.shape)
        selected = identifiability.select_model_bic(design, outcomes, s["models"], 1e-12)
        assert np.mean(np.asarray(s["models"])[selected] == model) >= 0.9


def test_symptom_slope_tests_match_linear_regression():
    rng = np.random.default_rng(4)
    x = rng.normal(size=30)
    y = np.column_stack([0.5 * x + rng.normal(size=30), rng.normal(size=30)])
    slopes, se, p = identifiability.symptom_slope_tests(x, y)
    for j in range(2):
        fit = scipy_stats.linregress(x, y[:, j])
        assert slopes[j] == pytest.approx(fit.slope, rel=1e-12)
        assert se[j] == pytest.approx(fit.stderr, rel=1e-10)
        assert p[j] == pytest.approx(fit.pvalue, rel=1e-8)


def test_simulation_is_reproducible_and_null_draws_an_extra_latent():
    trials = synthetic_design_trials(n_participants=20, n_trials=50, seed=5)
    design = build(trials)
    s = settings()
    first = identifiability.simulate_exact_design(design, "valence", 1.0, 15, np.random.default_rng(7), s)
    again = identifiability.simulate_exact_design(design, "valence", 1.0, 15, np.random.default_rng(7), s)
    assert pd.DataFrame(first["rows"]).equals(pd.DataFrame(again["rows"]))
    assert np.array_equal(first["latent"], again["latent"])
    # The null mechanism draws (participants x replicates) normals twice before the noise.
    rng = np.random.default_rng(8)
    null = identifiability.simulate_exact_design(design, "null", 1.0, 15, rng, s)
    reference = np.random.default_rng(8)
    reference.normal(size=(20, 15))
    assert np.array_equal(null["latent"], s["heterogeneity_sd"] * reference.normal(size=(20, 15)))
    rows = pd.DataFrame(null["rows"]).set_index("estimator_id")
    assert rows.loc["valence_direct", "positive_slope_rate"] == 1.0  # every finite slope counts under the null


def test_fixed_count_designs_are_balanced_and_reproducible():
    trials = synthetic_design_trials(n_participants=10, n_trials=120, seed=6)
    cohorts = {"minimum_40": {"minimum_per_valence": 40, "counts": [20]}}
    designs = identifiability.fixed_count_designs(trials, np.random.default_rng(9), "negative", "trial_number_phase", cohorts, 2)
    assert len(designs) == 3 and designs[0][1]["design_family"] == "exact"
    frame = designs[1][0]
    counts = frame.groupby(["participant_id", "negative"]).size()
    assert (counts == 20).all()
    assert not frame.duplicated(["participant_id", "trial_number_phase"]).any()
    again = identifiability.fixed_count_designs(trials, np.random.default_rng(9), "negative", "trial_number_phase", cohorts, 2)
    pd.testing.assert_frame_equal(frame, again[1][0])


def test_recovery_sensitivity_drops_the_worst_conditioned_designs():
    rng = np.random.default_rng(10)
    latent = rng.normal(size=(8, 50))
    adjusted = latent + 0.1 * rng.normal(size=(8, 50))
    adjusted[7] = 1e6 * rng.normal(size=50)  # the worst-conditioned design produces extreme estimates
    conditions = np.array([3.0, 5.0, 4.0, 2.0, 8.0, 6.0, 7.0, 1e6])
    rows = identifiability.recovery_sensitivity(latent, adjusted, latent, conditions, [0, 1, 2])
    assert [r["n"] for r in rows] == [8, 7, 6]
    assert rows[1]["median_pearson"] > rows[0]["median_pearson"]
    assert rows[1]["median_marginal"] == pytest.approx(1.0)


def test_mixed_generator_moments_and_zero_noise():
    from fbeeg import generator_comparison as gc

    s = settings()
    design = build(synthetic_design_trials())
    symptom = design["symptom"]
    cfg = dict(s, replicates=6000)
    for r in (0, .5, -.5):
        slopes = gc.mixed_slopes(symptom, cfg, r, np.random.default_rng(950))
        v, p = (slopes[k].ravel() for k in ("valence", "signed_pe"))
        assert np.corrcoef(v, p)[0, 1] == pytest.approx(r, abs=.01)
        for values, weight in zip((v, p), s["mixed_weights"]):
            mean = s["base_effect"] + s["symptom_slope"] * symptom.mean()
            sd = np.hypot(s["symptom_slope"] * symptom.std(), s["heterogeneity_sd"])
            assert values.mean() == pytest.approx(weight * mean, abs=.005)
            assert values.std() == pytest.approx(weight * sd, abs=.005)
    slopes, batch = gc.mixed_batch(design, dict(s, replicates=5), .5, 0, np.random.default_rng(254))
    signal = sum(identifiability.mechanism_signal(design["trials"], b, k, s["mixed_weights"]) for k, b in slopes.items())
    for key, b in slopes.items():
        est = batch["estimates"][gc.ESTIMATORS[key][1]]
        scale = np.stack([signal[part].std(axis=0, ddof=1) for part in design["participant_slices"]])
        np.testing.assert_allclose(est * scale, b, atol=1e-12)


def test_selected_slope_absence_and_matched_summary():
    from fbeeg import generator_comparison as gc

    s = dict(settings(), replicates=3)
    b = np.tile(np.arange(6)[:, None], (1, 3))
    both = b.copy()
    both[:, 0] *= -1
    batch = dict(selected=[s["models"].index(k) for k in ("valence", "signed_pe", gc.JOINT)],
                 signal_rms=np.ones(3), estimates=dict(valence_direct=b, valence_adjusted_for_pe=both))
    draws = gc.recovery_draws({"valence": b}, batch, s["models"])
    assert draws.selected_pearson.isna().tolist() == [False, True, False]
    selection, recovery = gc.summarize(draws.assign(method="example", noise_id="low", generator="valence"), s)
    assert selection["count"].sum() == 3
    assert recovery.draws.tolist() == [2, 2, 3]
    for key in ["pearson", "spearman"]:
        np.testing.assert_allclose(recovery[key], [1., 0., 1.], atol=1e-12)
    assert gc.median_interval(np.arange(120), .95) == (59.5, 48, 71)


def test_single_predictor_cross_recovery_keeps_both_targets():
    from fbeeg import generator_comparison as gc

    config = dict(settings(), replicates=8)
    v = np.tile(np.arange(6.)[:, None], (1, 8))
    slopes = {"valence": v, "signed_pe": -v}
    estimates = {k: slopes[key] for key, names in gc.ESTIMATORS.items() for k in names}
    batch = dict(selected=np.zeros(8, dtype=int), signal_rms=np.ones(8), estimates=estimates)
    draws = gc.recovery_draws(slopes, batch, config["models"])
    table = gc.single_recovery(draws.assign(method="test", generator="mixed_test", noise_id="moderate"), config)
    assert len(table) == 4
    for row in table.itertuples():
        expected = 1 if row.target == row.estimator else -1
        np.testing.assert_allclose([row.pearson, row.spearman, row.pearson_lower, row.spearman_upper], expected)
