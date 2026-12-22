"""Fixed-effects regression with CR1 errors and the population model comparison on synthetic data."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from statsmodels.stats.sandwich_covariance import cov_cluster

from fbeeg import population_models, regression
from fbeeg.population_models import pairwise_heldout_comparison, run_population_models, session_cross_validation


def _grouped_data(seed: int = 3, groups: int = 12, per_group: int = 40):
    rng = np.random.default_rng(seed)
    codes = np.repeat(np.arange(groups), per_group)
    x = rng.normal(size=(len(codes), 2)) + rng.normal(size=(groups, 2))[codes]
    y = 2.0 * rng.normal(size=groups)[codes] + x @ np.array([0.5, -0.3]) + rng.normal(size=len(codes))
    return y, x, codes


def test_absorbed_fixed_effects_equal_dummy_regression_with_cluster_errors():
    y, x, codes = _grouped_data()
    fit = regression.absorbed_fixed_effects_cr1(y, x, codes)
    dummies = (codes[:, None] == np.unique(codes)[None, :]).astype(float)
    ols = sm.OLS(y, np.column_stack([x, dummies])).fit()
    np.testing.assert_allclose(fit["beta"], ols.params[:2], rtol=1e-10)
    covariance = cov_cluster(ols, codes, use_correction=True)
    np.testing.assert_allclose(fit["se"], np.sqrt(np.diag(covariance))[:2], rtol=1e-8)
    assert fit["n_parameters"] == 12 + 2 and fit["df"] == 11
    np.testing.assert_allclose(fit["rss"], ols.ssr, rtol=1e-10)
    np.testing.assert_allclose(fit["log_likelihood"], ols.llf, rtol=1e-10)
    np.testing.assert_allclose(fit["bic"], -2 * ols.llf + 14 * math.log(len(y)), rtol=1e-10)


def test_demeaning_methods_agree_and_remove_group_means():
    y, x, codes = _grouped_data()
    a = regression.demean_by_group(x, codes, method="numpy")
    b = regression.demean_by_group(x, codes, method="pandas")
    np.testing.assert_allclose(a, b, atol=1e-13)
    for code in np.unique(codes):
        np.testing.assert_allclose(a[codes == code].mean(axis=0), 0.0, atol=1e-13)


def test_partial_r2():
    assert regression.partial_r2(10.0, 8.0) == pytest.approx(0.2)


SETTINGS = {
    "outcome": "theta", "valence": "negative", "cohorts": ["a", "b"],
    "pe_columns": {"one_rate": "pe1", "dual_rate": "pe2"},
    "models": {"valence_only": ["valence"], "signed_PE_only": ["pe"], "joint": ["valence", "pe"]},
    "confidence_level": 0.95, "holm_family": {"cohort": "a", "latent_model": "one_rate"},
    "cross_validation": {"comparisons": [["joint", "valence_only"], ["signed_PE_only", "valence_only"], ["joint", "signed_PE_only"]],
                         "replicates": 199, "bootstrap_seed": 11, "signflip_seed_offset": 1000,
                         "interval_probabilities": [0.025, 0.975], "full_sample_tolerances": {"coefficient": 5e-9, "rss": 5e-6}},
}


def _trials(seed: int = 5) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for cohort in ("a", "b"):
        for participant in range(8):
            n = 30 + participant
            negative = rng.integers(0, 2, n).astype(float)
            pe1 = 0.8 * (0.5 - negative) + rng.normal(scale=0.5, size=n)
            pe2 = pe1 + rng.normal(scale=0.3, size=n)
            theta = 0.4 * negative + rng.normal(size=n)
            rows.append(pd.DataFrame({"analysis_role": cohort, "participant_id": f"sub-{cohort}{participant:02d}", "session_id": "ses-1",
                                      "theta": theta, "negative": negative, "pe1": pe1, "pe2": pe2}))
    return pd.concat(rows, ignore_index=True)


def test_heldout_log_likelihood_matches_direct_computation():
    trials = _trials()
    folds = session_cross_validation(trials, SETTINGS)
    row = folds.loc[(folds["analysis_role"] == "a") & (folds["latent_model"] == "one_rate") & (folds["EEG_model"] == "valence_only")].iloc[0]
    cohort = trials.loc[trials["analysis_role"] == "a"]
    held = cohort["participant_id"] == row["heldout_participant_id"]

    def centered(frame, column):
        return frame[column] - frame.groupby("participant_id")[column].transform("mean")

    train, test = cohort.loc[~held], cohort.loc[held]
    slope = float(np.sum(centered(train, "negative") * centered(train, "theta")) / np.sum(centered(train, "negative") ** 2))
    variance = float(np.sum((centered(train, "theta") - slope * centered(train, "negative")) ** 2) / len(train))
    residual = centered(test, "theta") - slope * centered(test, "negative")
    expected = -0.5 * len(test) * math.log(2 * math.pi * variance) - 0.5 * float(np.sum(residual ** 2)) / variance
    assert row["test_Gaussian_log_likelihood"] == pytest.approx(expected, rel=1e-10)
    assert row["n_test_trials"] == len(test)


def test_population_model_tables_and_holm_family():
    out = run_population_models(_trials(), SETTINGS)
    assert len(out["models"]) == 12 and len(out["coefficients"]) == 16 and len(out["pairwise"]) == 12
    holm = out["coefficients"].dropna(subset=["Holm_adjusted_p"])
    assert set(holm["analysis_role"]) == {"a"} and set(holm["latent_model"]) == {"one_rate"} and len(holm) == 2
    p = np.sort(holm["two_sided_p_value"].to_numpy())
    np.testing.assert_allclose(np.sort(holm["Holm_adjusted_p"].to_numpy()), [min(1, 2 * p[0]), min(1, max(2 * p[0], p[1]))])
    assert (out["full_sample_agreement"]["absolute_RSS_difference"] < 1e-9).all()
    assert out["models"].groupby(["analysis_role", "latent_model"])["delta_BIC_within_family"].min().eq(0).all()


def test_pairwise_comparison_is_deterministic():
    folds = session_cross_validation(_trials(), SETTINGS)
    first, second = pairwise_heldout_comparison(folds, SETTINGS), pairwise_heldout_comparison(folds, SETTINGS)
    pd.testing.assert_frame_equal(first, second)
    assert ((first["session_signflip_p_two_sided"] > 0) & (first["session_signflip_p_two_sided"] <= 1)).all()


def test_heldout_total_interval_brackets_total():
    rng = np.random.default_rng(1)
    rows = []
    for s in range(12):
        for model, shift in (("joint", 0.5), ("valence_only", 0.0)):
            rows.append({"analysis_role": "c", "latent_model": "m", "EEG_model": model, "heldout_participant_id": f"p{s}",
                         "heldout_session_id": "1", "test_Gaussian_log_likelihood": shift + rng.normal()})
    settings = {"cohorts": ["c"], "pe_columns": {"m": "x"},
                "cross_validation": {"comparisons": [["joint", "valence_only"]], "replicates": 999, "bootstrap_seed": 5, "interval_probabilities": [0.025, 0.975]}}
    out = population_models.heldout_total_intervals(pd.DataFrame(rows), settings).iloc[0]
    assert out["bootstrap_CI_lower"] < out["total_delta_test_log_likelihood"] < out["bootstrap_CI_upper"]
