"""Tests of the symptom, theta-gain and behaviour association helpers on synthetic data."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats as sps

from fbeeg import symptom_behavior as sb


def test_spearman_and_pearson_match_scipy_and_numpy():
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=40), rng.normal(size=40)
    y[:5] = y[5]  # ties
    assert sb.spearman(x, y) == pytest.approx(sps.spearmanr(x, y).statistic, abs=1e-14)
    assert sb.pearson(x, y) == pytest.approx(np.corrcoef(x, y)[0, 1], abs=1e-14)
    assert np.isnan(sb.spearman(x, np.ones(40)))


def test_association_test_streams_are_reproducible_and_ordinal_specific():
    rng = np.random.default_rng(1)
    x = rng.normal(size=30)
    y = x + rng.normal(size=30)
    first = sb.association_test(x, y, 11, 12, 1, 199, 199)
    again = sb.association_test(x, y, 11, 12, 1, 199, 199)
    other = sb.association_test(x, y, 11, 12, 2, 199, 199)
    np.testing.assert_array_equal(first[1], again[1])
    np.testing.assert_array_equal(first[2], again[2])
    assert not np.array_equal(first[1], other[1])
    row = first[0]
    assert 1 / 200 <= row["permutation_p"] <= 1
    assert row["bootstrap_ci_lower"] <= row["spearman_rho"] <= row["bootstrap_ci_upper"]


def test_mediation_paths_decompose_the_total_effect():
    rng = np.random.default_rng(2)
    e = rng.normal(size=50)
    m = 0.6 * e + rng.normal(size=50)
    o = 0.3 * e + 0.5 * m + rng.normal(size=50)
    paths = sb.mediation_paths(e, m, o)
    # with least squares on one sample, c = c' + a b exactly
    assert paths["total_effect"] == pytest.approx(paths["direct_effect"] + paths["indirect_effect"], abs=1e-12)
    row, values = sb.mediation_test(e, m, o, 5, 1, 199)
    assert len(values) == 199 and 0 < row["bootstrap_p"] <= 1
