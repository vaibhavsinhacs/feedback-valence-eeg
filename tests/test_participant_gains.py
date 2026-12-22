"""Tests of participant gains and rank-association tests on synthetic data."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats as sps

from fbeeg import participant_gains as pg

SETTINGS = {"participant": "participant_id", "valence": "v", "covariates": ["rt"]}


def test_gain_recovers_the_valence_coefficient():
    rng = np.random.default_rng(0)
    rows = []
    for i, gain in enumerate([0.5, -0.2, 1.3]):
        for _ in range(40):
            v, rt = int(rng.integers(0, 2)), rng.normal()
            rows.append({"participant_id": f"p{i}", "v": v, "rt": rt, "y": 0.1 + gain * v + 0.3 * rt})
    gains = pg.participant_gains(pd.DataFrame(rows), "y", SETTINGS)
    np.testing.assert_allclose(gains["gain"], [0.5, -0.2, 1.3], atol=1e-12)
    np.testing.assert_allclose(gains["positive_level"], 0.1, atol=1e-12)
    assert gains["n_trials"].tolist() == [40, 40, 40]


def test_partial_rank_correlation_identities():
    rng = np.random.default_rng(1)
    x, control = rng.normal(size=30), rng.normal(size=30)
    # a monotone transform of x is perfectly rank-correlated with x whatever the control
    assert pg.partial_rank_correlation(x, 2 * x + 1, control) == pytest.approx(1.0)
    # ranks make the statistic invariant to increasing transforms of every variable
    y = x + rng.normal(size=30)
    assert pg.partial_rank_correlation(np.exp(x), y ** 3, 5 * control - 2) == pytest.approx(pg.partial_rank_correlation(x, y, control))


def test_rank_association_test_is_reproducible_and_consistent_with_scipy():
    rng = np.random.default_rng(2)
    x = rng.normal(size=25)
    y = x + rng.normal(size=25)
    first = pg.rank_association_test(x, y, seed=4, permutations=199, bootstraps=199)
    second = pg.rank_association_test(x, y, seed=4, permutations=199, bootstraps=199)
    assert first == second
    assert first["statistic"] == pytest.approx(sps.spearmanr(x, y).statistic)
    assert first["permutation_p"] == pytest.approx(1 / 200)
    assert first["bootstrap_ci_lower"] < first["statistic"] < first["bootstrap_ci_upper"]
