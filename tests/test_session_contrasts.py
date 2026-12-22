"""Tests for session-level valence effects and their reliability, on synthetic data."""

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from fbeeg import session_contrasts, stats


def synthetic_sessions(n_sessions=10, n_trials=120, effect=0.4, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(n_sessions):
        session_effect = effect + rng.normal(scale=0.2)
        offset = rng.normal()
        for t in range(n_trials):
            valence = "negative" if rng.random() < 0.45 else "positive"
            rows.append(
                {
                    "analysis_role": "cohort",
                    "participant_id": f"sub-{s // 2:03d}",
                    "session_id": f"ses-{s % 2 + 1:02d}",
                    "pooled_event_index": t,
                    "feedback_valence": valence,
                    "negative_indicator": int(valence == "negative"),
                    "y": offset + session_effect * (valence == "negative") + rng.normal(),
                }
            )
    return pd.DataFrame(rows).sort_values(["participant_id", "session_id", "pooled_event_index"]).reset_index(drop=True)


def test_fixed_effect_matches_dummy_ols_with_cluster_errors():
    trials = synthetic_sessions()
    fit = session_contrasts.session_fixed_effect_cr1(trials, trials["y"].to_numpy())
    groups = pd.factorize(trials["participant_id"] + "::" + trials["session_id"], sort=True)[0]
    design = np.column_stack([np.eye(groups.max() + 1)[groups], trials["negative_indicator"].to_numpy(float)])
    ols = sm.OLS(trials["y"].to_numpy(), design).fit(cov_type="cluster", cov_kwds={"groups": groups, "use_correction": True, "df_correction": True})
    assert fit["estimate"] == pytest.approx(ols.params[-1], rel=1e-10)
    assert fit["se"] == pytest.approx(ols.bse[-1], rel=1e-8)
    assert fit["within_estimate"] == pytest.approx(fit["estimate"], rel=1e-10)
    assert fit["df"] == 9 and fit["n_sessions"] == 10
    assert fit["ci_lower"] < fit["estimate"] < fit["ci_upper"]


def test_session_contrasts_are_mean_differences():
    trials = synthetic_sessions(n_sessions=3, n_trials=40)
    table = session_contrasts.session_contrasts(trials, "y")
    first = trials.loc[trials["participant_id"].eq("sub-000") & trials["session_id"].eq("ses-01")]
    expected = first.loc[first["feedback_valence"].eq("negative"), "y"].mean() - first.loc[first["feedback_valence"].eq("positive"), "y"].mean()
    assert table.loc[0, "contrast"] == pytest.approx(expected)
    assert len(table) == 3


def test_half_contrasts_use_even_number_of_trials():
    trials = synthetic_sessions(n_sessions=2, n_trials=41)
    halves = session_contrasts.session_half_contrasts(trials, "y", "first_second")
    assert halves["split_trials"].tolist() == [40, 40]
    counts = halves[["half_1_positive_trials", "half_1_negative_trials", "half_2_positive_trials", "half_2_negative_trials"]].sum(axis=1)
    assert counts.tolist() == [40, 40]
    with pytest.raises(ValueError):
        session_contrasts.session_half_contrasts(trials, "y", "random")


def test_half_contrast_reliability_of_identical_halves_is_one():
    halves = pd.DataFrame({"half_1_contrast": np.arange(8.0), "half_2_contrast": np.arange(8.0) * 2 + 1})
    summary, boot_r, boot_sb = session_contrasts.half_contrast_reliability(halves, stats.bootstrap_indices(8, 50, 0), 1e-8, stats.TINY)
    assert summary["pearson_r"] == pytest.approx(1.0) and summary["spearman_brown"] == pytest.approx(1.0)
    assert np.nanmax(np.abs(boot_sb[np.isfinite(boot_sb)] - 1.0)) < 1e-12


def test_valence_counts_and_fixed_count_reliability():
    trials = synthetic_sessions(n_sessions=6, n_trials=100, seed=3)
    counts = session_contrasts.session_valence_counts(trials, {"at_least_30": 30, "at_least_200": 200})
    assert counts["at_least_30"].all() and not counts["at_least_200"].any()
    keys = sorted(zip(counts["participant_id"], counts["session_id"]))
    args = dict(trials=trials, cohorts={10: keys, 20: keys}, outcome="y", draws=6, seed=4, valence_order=["positive", "negative"], sb_tolerance=1e-8)
    draws, summary = session_contrasts.fixed_count_reliability(**args)
    again, _ = session_contrasts.fixed_count_reliability(**args)
    assert len(draws) == 12 and summary["n_sessions"].tolist() == [6, 6]
    pd.testing.assert_frame_equal(draws, again)


def test_half_contrast_spearman_uses_same_pairs_and_average_ranks():
    halves = pd.DataFrame({"half_1_contrast": [1, 2, 2, 9], "half_2_contrast": [2, 1, 3, 4]})
    summary, _, _ = session_contrasts.half_contrast_reliability(halves, stats.bootstrap_indices(4, 50, 0), 1e-8, stats.TINY)
    rho = np.corrcoef([1, 2.5, 2.5, 4], [2, 1, 3, 4])[0, 1]
    assert summary["spearman_r"] == pytest.approx(rho)
    assert summary["spearman_brown_spearman"] == pytest.approx(2 * rho / (1 + rho))


def test_eog_sensitivity_keeps_theta_scale_and_aligns_trials():
    from fbeeg.eog import theta_sensitivity

    trials = synthetic_sessions(n_trials=40)
    keys = ["analysis_role", "participant_id", "session_id", "pooled_event_index"]
    rng = np.random.default_rng(48)
    groups = np.repeat(np.arange(10), 40)
    x = rng.normal(size=(len(trials), 2))
    z = x.reshape(10, 40, 2)
    z = ((z - z.mean(axis=1, keepdims=True)) / z.std(axis=1, ddof=1, keepdims=True)).reshape(-1, 2)
    ocular = trials[keys + ["negative_indicator"]].assign(peak_to_peak=np.exp(groups) * (5 + x[:, 0]),
                                                        signed_mean=x[:, 1])
    spec = dict(feature="y", trial_keys=keys, confidence_level=.95, eog_trim_quantile=.9)
    result = theta_sensitivity(trials, ocular.iloc[::-1], spec).set_index("analysis")
    design = np.column_stack([np.eye(10)[groups], z, trials.negative_indicator])
    fit = sm.OLS(trials.y, design).fit(cov_type="cluster", cov_kwds={"groups": groups})
    assert result.loc["adjusted", "estimate"] == pytest.approx(fit.params.iloc[-1])
    assert result.loc["adjusted", "se"] == pytest.approx(fit.bse.iloc[-1])
    keep = x[:, 0] <= np.repeat(np.quantile(x[:, 0].reshape(10, 40), .9, axis=1), 40)
    trimmed = session_contrasts.session_fixed_effect_cr1(trials[keep], trials.y[keep].to_numpy())
    assert result.loc["trimmed", "estimate"] == pytest.approx(trimmed["estimate"])
    assert result.loc["trimmed", "n_trials"] == 360
    with pytest.raises(ValueError, match="differ"):
        theta_sensitivity(trials, ocular.iloc[1:], spec)
