"""Tests for the BDI-adjusted partial Spearman association of a trait with the feedback contrast."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats as sps

from fbeeg import config
from fbeeg import external_traits as et

ANALYSIS = config.load_analysis_config()


def scores(n=40, seed=0):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=n)
    x = 0.5 * z + rng.normal(size=n)
    y = 0.6 * x - 0.4 * z + rng.normal(size=n)
    return x, y, z


def test_partial_spearman_is_rank_based_and_matches_the_residual_definition():
    x, y, z = scores()
    rho = et.partial_spearman(x, y, z)
    rx = sps.rankdata(x) - np.polyval(np.polyfit(sps.rankdata(z), sps.rankdata(x), 1), sps.rankdata(z))
    ry = sps.rankdata(y) - np.polyval(np.polyfit(sps.rankdata(z), sps.rankdata(y), 1), sps.rankdata(z))
    assert rho == pytest.approx(np.corrcoef(rx, ry)[0, 1], rel=1e-10)
    # invariant to strictly increasing transformations of each variable
    assert et.partial_spearman(np.exp(x), y ** 3, 2 * z + 1) == pytest.approx(rho, rel=1e-12)
    # with an unrelated covariate of constant rank effect, x paired with itself gives 1
    assert et.partial_spearman(x, x, z) == pytest.approx(1.0)


def test_permutation_test_is_reproducible_and_valid():
    x, y, z = scores()
    observed, p, draws, exceedances = et.permutation_test(x, y, z, seed=11, replicates=499)
    again = et.permutation_test(x, y, z, seed=11, replicates=499)
    assert observed == et.partial_spearman(x, y, z)
    assert p == again[1] and np.array_equal(draws, again[2])
    assert p == (1 + exceedances) / 500
    assert p < 0.01  # strong association


def test_permutation_p_is_not_small_under_independence():
    rng = np.random.default_rng(2)
    x, y, z = rng.normal(size=60), rng.normal(size=60), rng.normal(size=60)
    p_values = [et.permutation_test(x, rng.normal(size=60), z, seed=s, replicates=199)[1] for s in range(20)]
    assert 0.2 < np.mean(p_values) < 0.8
    assert et.permutation_test(x, y, z, seed=0, replicates=199)[1] > 0.0


def test_bootstrap_draws_and_plot_points():
    x, y, z = scores()
    draws = et.bootstrap(x, y, z, seed=3, replicates=200)
    assert np.isfinite(draws).all() and np.array_equal(draws, et.bootstrap(x, y, z, seed=3, replicates=200))
    points = et.plot_points(x, y, z)
    assert points.iloc[:, 0].is_monotonic_increasing
    assert np.corrcoef(points.iloc[:, 0], points.iloc[:, 1])[0, 1] == pytest.approx(et.partial_spearman(x, y, z), rel=1e-12)
    assert points.std(ddof=1).to_numpy() == pytest.approx([1.0, 1.0])


def test_trait_cohort_joins_scores_to_session_contrasts():
    settings, external = ANALYSIS["external_traits"], ANALYSIS["external"]
    outcome = settings["outcome"]
    rows = []
    for i, participant in enumerate(["sub-01", "sub-02", "sub-03"]):
        for t in range(6):
            valence = "negative" if t % 2 else "positive"
            rows.append({"analysis_role": settings["cohort"], "participant_id": participant, "session_id": "ses-01", "pooled_event_index": t,
                         "feedback_valence": valence, outcome: (i + 1.0) if valence == "negative" else 0.0})
    trials = pd.DataFrame(rows)
    people = pd.DataFrame({"participant_id": ["sub-02", "sub-01", "sub-04"], "BIS": [20, 18, 15], "BDI": [3, 5, 1]})
    cohort = et.trait_cohort(people, trials, settings, external)
    assert cohort["participant_id"].tolist() == ["sub-01", "sub-02"]
    assert cohort["contrast"].tolist() == [1.0, 2.0]
    assert cohort["BIS"].tolist() == [18, 20]
