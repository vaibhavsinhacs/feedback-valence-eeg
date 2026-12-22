"""Tests for split-half reliability of participant markers, on synthetic data."""

import numpy as np
import pandas as pd
import pytest

from fbeeg import reliability, stats


def test_icc_matches_anova_formulas_and_identities():
    rng = np.random.default_rng(2)
    x = rng.normal(size=25)
    y = 0.8 * x + 0.5 * rng.normal(size=25) + 0.3
    icc31, icc32, ms_r, ms_e = reliability.icc_consistency(x, y)
    data = np.column_stack([x, y])
    n, k = data.shape
    row = data.mean(axis=1)
    ss_rows = k * np.sum((row - data.mean()) ** 2)
    ss_cols = n * np.sum((data.mean(axis=0) - data.mean()) ** 2)
    ss_error = np.sum((data - data.mean()) ** 2) - ss_rows - ss_cols
    assert ms_r == pytest.approx(ss_rows / (n - 1))
    assert ms_e == pytest.approx(ss_error / ((n - 1) * (k - 1)))
    assert icc31 == pytest.approx((ms_r - ms_e) / (ms_r + ms_e))
    # For two measurements, ICC(3,2) is the Spearman-Brown step-up of ICC(3,1).
    assert icc32 == pytest.approx(2 * icc31 / (1 + icc31))
    # Consistency ICC ignores a constant offset between halves.
    assert reliability.icc_consistency(x, x + 5.0)[0] == pytest.approx(1.0)
    rows31, rows32 = reliability.icc_consistency_rows(np.vstack([x, x]), np.vstack([y, y]))
    assert rows31 == pytest.approx([icc31, icc31]) and rows32 == pytest.approx([icc32, icc32])


def test_bootstrap_with_identity_resample_equals_point_estimates():
    rng = np.random.default_rng(3)
    x = rng.normal(size=20)
    y = x + rng.normal(size=20)
    point = reliability.reliability_statistics(x, y, 1e-15)
    boot = reliability.bootstrap_reliability(x, y, np.tile(np.arange(20), (3, 1)), 1e-15)
    for name in reliability.STATISTICS:
        assert boot[name] == pytest.approx([point[name]] * 3, rel=1e-12)
    assert point["spearman_brown_pearson"] == pytest.approx(stats.spearman_brown(point["pearson_r"], 1e-15))


def test_participant_marker_recovers_noiseless_slope():
    rng = np.random.default_rng(4)
    frame = pd.DataFrame({"v": rng.integers(0, 2, 30).astype(float), "z1": rng.normal(size=30), "z2": rng.normal(size=30)})
    frame["y"] = 1.0 + 0.7 * frame["v"] + 0.2 * frame["z1"] - 0.1 * frame["z2"]
    fit = reliability.participant_marker(frame, "v", "y", ["z1", "z2"], multiplier=-1.0)
    assert fit["valid"] and fit["rank"] == 4
    assert fit["coefficient"] == pytest.approx(0.7) and fit["marker"] == pytest.approx(-0.7)
    assert fit["residual_sum_squares"] == pytest.approx(0.0, abs=1e-20)
    frame["z2"] = frame["z1"]
    assert reliability.participant_marker(frame, "v", "y", ["z1", "z2"])["failure_reason"] == "singular_design"


def test_split_half_assignments_ranks_and_labels():
    trials = pd.DataFrame({"participant_id": ["p1"] * 7 + ["p2"] * 4, "t": [7, 3, 1, 2, 5, 6, 4, 2, 1, 4, 3]})
    out = reliability.split_half_assignments(trials, ["participant_id", "t"])
    p1 = out.loc[out["participant_id"].eq("p1")]
    assert p1["t"].tolist() == [1, 2, 3, 4, 5, 6, 7]
    assert p1["split_included"].tolist() == [True] * 6 + [False]
    assert p1["odd_even_half"].tolist()[:6] == ["odd", "even"] * 3
    assert p1["first_second_half"].tolist() == ["first"] * 3 + ["second"] * 3 + ["omitted_final_odd_trial"]
    assert out.loc[out["participant_id"].eq("p2"), "split_n"].unique().tolist() == [4]


def test_go_nogo_classification_and_accuracy():
    trials = pd.DataFrame(
        {
            "participant_id": ["sub-1", "1", "sub-001", "sub-001", "sub-002"],
            "option_1": ["A", "B", "A", "C", "A"],
            "option_2": ["C", "D", "B", "D", "C"],
            "chosen_option": ["A", "D", "A", "C", "C"],
            "usable_for_test_behavior": [True, True, True, True, True],
            "trial_number_phase": [1, 2, 3, 4, 1],
            "stimulus_onset_sec": [1.0, 2.0, 3.0, 4.0, 1.0],
        }
    )
    out = reliability.go_nogo_test_trials(trials, ["sub-001"])
    assert out["participant_id"].unique().tolist() == ["sub-001"]
    assert out["behavior_class"].tolist() == ["Go", "NoGo"]
    assert out["behavior_accuracy"].tolist() == [1.0, 1.0]


def test_valence_counts_minimum():
    trials = pd.DataFrame({"participant_id": ["a"] * 5 + ["b"] * 3, "feedback_valence": ["negative", "positive", "positive", "negative", "positive", "negative", "negative", "positive"], "x": [1.0] * 7 + [np.nan]})
    counts = reliability.valence_counts(trials, ["a", "b"], ["x"]).set_index("participant_id")
    assert counts.loc["a", "minimum_valence_count"] == 2
    assert counts.loc["b", "positive"] == 0 and counts.loc["b", "minimum_valence_count"] == 0


def test_balanced_random_halves_are_disjoint_balanced_and_reproducible():
    pools = [np.arange(0, 20), np.arange(20, 50)]
    h1, h2 = reliability.balanced_random_halves(np.random.default_rng(9), pools, 8)
    assert len(h1) == len(h2) == 8
    assert not set(h1) & set(h2)
    assert sum(v < 20 for v in h1) == 4 and sum(v < 20 for v in h2) == 4
    again = reliability.balanced_random_halves(np.random.default_rng(9), pools, 8)
    assert np.array_equal(h1, again[0]) and np.array_equal(h2, again[1])


def synthetic_trials(n_participants=12, n_trials=60, seed=0):
    """Trials with a participant-specific valence effect visible in every outcome."""
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(n_participants):
        effect = rng.normal(0.5, 0.5)
        for t in range(n_trials):
            negative = int(rng.random() < 0.5)
            pe = rng.normal() - negative
            rows.append(
                {
                    "participant_id": f"p{p:02d}",
                    "trial_id": f"p{p:02d}_t{t:03d}",
                    "order": t,
                    "negative": negative,
                    "pe": pe,
                    "rt": rng.normal(),
                    "prog": t / n_trials,
                    "theta": effect * negative + rng.normal(scale=0.5),
                    "erp": effect * negative + rng.normal(scale=0.5),
                }
            )
    return pd.DataFrame(rows)


def test_count_sensitivity_is_reproducible_and_complete():
    trials = synthetic_trials()
    participants = sorted(trials["participant_id"].unique())
    arrays = reliability.count_sensitivity_arrays(trials, participants, ["order"], "negative", "pe", ["rt", "prog"], ["theta", "erp"], "theta")
    counts = reliability.valence_counts(trials.assign(feedback_valence=np.where(trials["negative"] == 1, "negative", "positive")), participants, ["theta"])
    minimum = dict(zip(counts["participant_id"], counts["minimum_valence_count"]))
    args = dict(
        participants=participants,
        minimum_counts=minimum,
        series={"all": {"code": 1, "counts": [10]}},
        draws=5,
        seed=11,
        measures=["valence_theta", "pe_theta", "valence_erp"],
        valence_measures=["valence_theta", "valence_erp"],
        valence_multipliers=[1.0, 1.0],
        pe_measure="pe_theta",
        pool_order=["negative", "positive"],
        sb_tolerance=1e-15,
    )
    draws, markers = reliability.count_sensitivity(arrays, **args)
    again, _ = reliability.count_sensitivity(arrays, **args)
    assert len(draws) == 5 * 3 and draws["valid"].all()
    assert len(markers) == 5 * len(participants) * 2 * 3
    pd.testing.assert_frame_equal(draws, again)
    summary = reliability.summarize_count_sensitivity(draws, 5, [0.025, 0.5, 0.975])
    assert (summary["spearman_brown_lower"] <= summary["spearman_brown_median"]).all()


def test_count_half_markers_match_participant_marker_on_same_rows():
    trials = synthetic_trials(n_participants=1, n_trials=70, seed=8)
    trials["rewp"] = -0.4 * trials["negative"] + 0.3 * trials["rt"] + np.random.default_rng(1).normal(scale=0.5, size=len(trials))
    trials = trials.sample(frac=1.0, random_state=3)  # arrays and the reference frame must apply the same ordering
    participant = "p00"
    covariates = ["rt", "prog"]
    valence_outcomes = ["theta", "erp", "rewp"]
    multipliers = [1.0, 1.0, -1.0]
    arrays = reliability.count_sensitivity_arrays(trials, [participant], ["order"], "negative", "pe", covariates, valence_outcomes, "theta")[participant]
    frame = trials.sort_values("order", kind="mergesort").reset_index(drop=True)
    assert arrays["trial_id"].tolist() == frame["trial_id"].tolist()
    subsample = np.random.default_rng(12).choice(len(frame), size=30, replace=False)
    for rows in (subsample, np.arange(len(frame))):
        markers, failures = reliability.count_half_markers(arrays, rows, ["v_theta", "v_erp", "v_rewp"], multipliers, "pe_theta")
        assert not failures
        same_rows = frame.iloc[rows]
        for measure, outcome, multiplier in zip(["v_theta", "v_erp", "v_rewp"], valence_outcomes, multipliers):
            expected = reliability.participant_marker(same_rows, "negative", outcome, covariates, multiplier)
            assert expected["valid"]
            assert markers[measure] == pytest.approx(expected["marker"], rel=1e-12, abs=1e-12)
        expected_pe = reliability.participant_marker(same_rows, "pe", "theta", covariates)
        assert markers["pe_theta"] == pytest.approx(expected_pe["marker"], rel=1e-12, abs=1e-12)


def test_split_half_reliability_end_to_end_on_synthetic_markers():
    trials = synthetic_trials(n_participants=15, n_trials=80, seed=5)
    trials = trials.merge(reliability.split_half_assignments(trials[["participant_id", "trial_id", "order"]], ["participant_id", "order"])[["trial_id", "split_included", "odd_even_half", "first_second_half"]], on="trial_id")
    participants = sorted(trials["participant_id"].unique())
    measures = {"gain": {"predictor": "negative", "outcome": "theta", "multiplier": 1.0}}
    schemes = {"odd_even": ["odd", "even"], "first_second": ["first", "second"]}
    markers = reliability.split_half_markers(trials, participants, measures, schemes, ["rt", "prog"])
    assert len(markers) == 15 * 2 * 2
    indices = stats.bootstrap_indices(15, 200, 1)
    table, distributions = reliability.split_half_reliability(markers, participants, ["gain"], schemes, indices, 0.95, 1e-15, 0.95)
    assert len(table) == 2 * len(reliability.STATISTICS)
    sb = table.loc[table["statistic"].eq("spearman_brown_pearson")]
    assert (sb["ci_lower"] <= sb["estimate"]).all() and (sb["estimate"] <= sb["ci_upper"]).all()
    assert distributions[("gain", "odd_even")]["pearson_r"].shape == (200,)
