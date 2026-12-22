"""Tests of the symptom feature profile helpers on synthetic data."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import statsmodels.formula.api as smf
from scipy import stats as sps
from statsmodels.stats.multitest import multipletests

from fbeeg import participant_gains as pg
from fbeeg import stats
from fbeeg.symptom_feature_profile import SymptomModel, within_participant_z

SETTINGS = {"participant": "participant_id", "valence": "v", "covariates": ["rt"], "moderators": {"STAI": "s", "BDI": "d"},
            "confidence_level": 0.95}


def _toy(seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(12):
        s, d = rng.normal(), rng.normal()
        for _ in range(30):
            v, rt = int(rng.integers(0, 2)), rng.normal()
            rows.append({"participant_id": f"p{i:02d}", "v": v, "rt": rt, "s": s, "d": d,
                         "y": 0.5 * i + 0.2 * rt + (0.3 + 0.4 * s - 0.1 * d) * v + rng.normal(scale=0.5)})
    return pd.DataFrame(rows)


def test_benjamini_hochberg_matches_statsmodels():
    p = np.random.default_rng(3).uniform(size=40) ** 2
    np.testing.assert_allclose(stats.benjamini_hochberg(p), multipletests(p, method="fdr_bh")[1], rtol=0, atol=1e-15)


def test_within_participant_z_has_unit_sd_in_each_participant():
    frame = _toy()
    z = within_participant_z(frame, "y", "participant_id")
    summary = z.groupby(frame["participant_id"]).agg(["mean", lambda s: s.std(ddof=1)])
    np.testing.assert_allclose(summary.iloc[:, 0], 0, atol=1e-12)
    np.testing.assert_allclose(summary.iloc[:, 1], 1, atol=1e-12)


def test_symptom_model_equals_dummy_variable_ols():
    frame = _toy()
    rows = {r["symptom"]: r for r in SymptomModel(frame, SETTINGS).fit(frame["y"].to_numpy())}
    fit = smf.ols("y ~ C(participant_id) + rt + v + v:s + v:d", data=frame).fit()
    assert rows["STAI"]["estimate"] == pytest.approx(fit.params["v:s"], rel=1e-10)
    assert rows["BDI"]["estimate"] == pytest.approx(fit.params["v:d"], rel=1e-10)
    assert rows["STAI"]["df"] == 11 and rows["STAI"]["clusters"] == 12 and rows["STAI"]["rows"] == len(frame)


def test_residual_permutation_tests_statistics_and_reproducibility():
    rng = np.random.default_rng(4)
    table = pd.DataFrame({"x": rng.normal(size=30), "c": rng.normal(size=30)})
    table["y"] = table["x"] + table["c"] + rng.normal(size=30)
    specs = {"partial": {"x": "x", "y": "y", "controls": ["c"]}, "plain": {"x": "x", "y": "y", "controls": []}}
    first = pg.residual_permutation_tests(table, specs, 11, 12, 499, 499, 0.95)
    second = pg.residual_permutation_tests(table, specs, 11, 12, 499, 499, 0.95)
    pd.testing.assert_frame_equal(first, second)
    plain = first.set_index("test").loc["plain"]
    assert plain["statistic"] == pytest.approx(sps.spearmanr(table["x"], table["y"]).statistic)
    partial = first.set_index("test").loc["partial"]
    assert partial["statistic"] == pytest.approx(pg.partial_rank_correlation(table["x"], table["y"], table["c"]))
    assert 1 / 500 <= partial["permutation_p"] <= 1
    assert partial["bootstrap_ci_lower"] < partial["statistic"] < partial["bootstrap_ci_upper"]
