"""Formula models with participant fixed effects, CR1 inference, wild-cluster bootstrap and symptom scales on synthetic data."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fbeeg import regression
from fbeeg.symptoms import context_formula, reported_terms, sample_zscore


def _panel(seed: int = 2, participants: int = 14, trials: int = 30, slope: float = 0.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    frames = []
    for i in range(participants):
        trait = rng.normal()
        valence = rng.integers(0, 2, trials).astype(float)
        theta = rng.normal() + (0.3 + slope * trait) * valence + 0.2 * rng.normal(size=trials) * trait + rng.normal(size=trials)
        frames.append(pd.DataFrame({"participant_id": f"sub-{i:03d}", "trait": trait, "valence": valence,
                                    "rt": rng.normal(size=trials), "theta": theta}))
    return pd.concat(frames, ignore_index=True)


FORMULA = "theta ~ C(participant_id) + rt + valence + valence:trait"


def test_least_squares_and_statsmodels_paths_agree():
    data = _panel()
    y, x, terms = regression.formula_design(FORMULA, data)
    direct = regression.least_squares_cr1(y, x, data["participant_id"])
    library = regression.statsmodels_cr1(FORMULA, data, "participant_id")
    assert terms == library["terms"]
    np.testing.assert_allclose(direct["beta"], library["beta"], rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(direct["se"], library["se"], rtol=1e-8)
    assert direct["df"] == library["df"] == 13
    np.testing.assert_allclose(direct["cr1_factor"], 14 / 13 * (len(y) - 1) / (len(y) - x.shape[1]))


def test_linear_combination():
    data = _panel()
    y, x, terms = regression.formula_design(FORMULA, data)
    fit = regression.least_squares_cr1(y, x, data["participant_id"])
    single = regression.linear_combination(fit, terms, {"valence:trait": 1.0})
    j = terms.index("valence:trait")
    assert single["estimate"] == pytest.approx(fit["beta"][j]) and single["se"] == pytest.approx(fit["se"][j])
    both = regression.linear_combination(fit, terms, {"valence": 1.0, "valence:trait": 1.0})
    i = terms.index("valence")
    expected = fit["cov"][i, i] + fit["cov"][j, j] + 2 * fit["cov"][i, j]
    assert both["se"] ** 2 == pytest.approx(expected)


def test_wild_cluster_weight_draws_coincide_and_null_p_is_not_extreme():
    data = _panel(slope=0.0)
    y, x, terms = regression.formula_design(FORMULA, data)
    fit = regression.least_squares_cr1(y, x, data["participant_id"])
    target = terms.index("valence:trait")
    integers = regression.restricted_wild_cluster_t(y, x, fit, target, seed=7, replicates=499, batch=64, weights="integers")
    choice = regression.restricted_wild_cluster_t(y, x, fit, target, seed=7, replicates=499, batch=64, weights="choice")
    assert integers == choice
    p_values = []
    for seed in range(8):
        null = _panel(seed=100 + seed, slope=0.0)
        y0, x0, t0 = regression.formula_design(FORMULA, null)
        f0 = regression.least_squares_cr1(y0, x0, null["participant_id"])
        p_values.append(regression.restricted_wild_cluster_t(y0, x0, f0, t0.index("valence:trait"), seed, 199, 64)["wild_p"])
    assert 0.2 < np.mean(p_values) < 0.8


def test_wild_cluster_detects_a_strong_effect():
    data = _panel(slope=1.5, participants=20)
    y, x, terms = regression.formula_design(FORMULA, data)
    fit = regression.least_squares_cr1(y, x, data["participant_id"])
    result = regression.restricted_wild_cluster_t(y, x, fit, terms.index("valence:trait"), seed=1, replicates=199, batch=64)
    assert result["wild_p"] < 0.05
    assert result["bootstrap_t_ci_lower"] < result["observed_estimate"] < result["bootstrap_t_ci_upper"]


def test_leave_one_cluster_out_matches_direct_refit():
    data = _panel()
    loo = regression.leave_one_cluster_out(FORMULA, data, "participant_id", "valence:trait")
    assert len(loo) == 14 and loo["left_out"].is_monotonic_increasing
    sub = data.loc[data["participant_id"] != "sub-003"]
    y, x, terms = regression.formula_design(FORMULA, sub)
    beta = np.linalg.lstsq(x, y, rcond=None)[0][terms.index("valence:trait")]
    assert float(loo.loc[loo["left_out"] == "sub-003", "estimate"].iloc[0]) == pytest.approx(beta, rel=1e-9)


def test_context_formula_and_reported_terms():
    model = {"outcome": "y", "terms": "C(participant_id) + v + p", "moderators": ["a", "b"]}
    assert context_formula(model, ["v", "p"]) == "y ~ C(participant_id) + v + p + v:a + p:a + v:b + p:b"
    assert reported_terms(model, ["v", "p"]) == ["v:a", "p:a", "v:b", "p:b"]
    assert reported_terms({**model, "report": ["v:a"]}, ["v", "p"]) == ["v:a"]


def test_sample_zscore():
    z = sample_zscore(pd.Series([1.0, 2.0, 3.0, 6.0]))
    assert z.mean() == pytest.approx(0.0, abs=1e-15) and z.std(ddof=1) == pytest.approx(1.0)
    with pytest.raises(RuntimeError):
        sample_zscore(pd.Series([2.0, 2.0]))
