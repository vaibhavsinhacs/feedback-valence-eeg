"""Tests for elementary statistics: correlations, Spearman-Brown, intervals, resampling, Holm."""

import numpy as np
import pytest
from scipy import stats as sps

from fbeeg import stats


@pytest.fixture
def xy():
    rng = np.random.default_rng(1)
    x = rng.normal(size=40)
    y = 0.6 * x + rng.normal(size=40)
    return x, y


def test_pearson_forms_agree_with_numpy(xy):
    x, y = xy
    expected = np.corrcoef(x, y)[0, 1]
    assert stats.pearson(x, y) == pytest.approx(expected, rel=1e-12)
    assert stats.pearson(x, y, stats.TINY, inner_product=True) == pytest.approx(expected, rel=1e-12)
    rows = stats.pearson_rows(np.vstack([x, y]), np.vstack([y, x]))
    assert rows == pytest.approx([expected, expected], rel=1e-12)


def test_pearson_undefined_for_constant_or_nonfinite_input(xy):
    x, _ = xy
    assert np.isnan(stats.pearson(x, np.ones_like(x)))
    assert np.isnan(stats.pearson(x, np.ones_like(x), stats.TINY, inner_product=True))
    bad = x.copy()
    bad[3] = np.nan
    assert np.isnan(stats.pearson(x, bad, stats.TINY, inner_product=True))
    assert np.isnan(stats.pearson(x[:1], x[:1], stats.TINY, inner_product=True))


def test_spearman_matches_scipy_with_ties():
    x = np.array([1.0, 2.0, 2.0, 3.0, 5.0, 4.0, 4.0])
    y = np.array([2.0, 1.0, 3.0, 3.0, 6.0, 5.0, 4.0])
    assert stats.spearman(x, y) == pytest.approx(sps.spearmanr(x, y).statistic, rel=1e-12)


def test_spearman_brown_values_and_guard():
    assert stats.spearman_brown(0.5, 1e-15) == pytest.approx(2.0 / 3.0)
    assert stats.spearman_brown(0.0, 1e-15) == 0.0
    assert np.isnan(stats.spearman_brown(-1.0, 1e-15))
    assert np.isnan(stats.spearman_brown(-1.0 + 1e-10, 1e-8))
    assert np.isfinite(stats.spearman_brown(-1.0 + 1e-10, 1e-15))
    out = stats.spearman_brown(np.array([0.5, np.nan, 1.0]), 1e-15)
    assert out[0] == pytest.approx(2.0 / 3.0) and np.isnan(out[1]) and out[2] == 1.0


def test_percentile_interval_known_quantiles_and_invalid_counts():
    values = np.r_[np.arange(101, dtype=float), np.nan]
    interval = stats.percentile_interval(values, probabilities=(0.025, 0.975))
    assert interval["lower"] == pytest.approx(2.5)
    assert interval["upper"] == pytest.approx(97.5)
    assert interval["n_valid"] == 101 and interval["n_invalid"] == 1
    assert interval["valid_fraction"] == pytest.approx(101 / 102)
    lo, hi = stats.central_probabilities(0.95)
    assert lo == pytest.approx(0.025) and hi == pytest.approx(0.975)
    assert np.isnan(stats.percentile_interval(np.array([np.nan]))["lower"])


def test_bootstrap_indices_shape_dtype_and_stream():
    a = stats.bootstrap_indices(46, 100, 7, "int16")
    b = stats.bootstrap_indices(46, 100, 7, "int16")
    assert a.shape == (100, 46) and a.dtype == np.int16
    assert a.min() >= 0 and a.max() <= 45
    assert np.array_equal(a, b)
    # A generator argument is advanced, so consecutive calls continue one stream.
    rng = np.random.default_rng(7)
    first = stats.bootstrap_indices(10, 5, rng)
    second = stats.bootstrap_indices(10, 5, rng)
    joint = np.random.default_rng(7).integers(0, 10, size=(5, 10))
    assert np.array_equal(first, joint)
    assert not np.array_equal(first, second)


def test_sign_flip_test_extremes():
    summary, draws = stats.sign_flip_test(np.full(30, 2.0), seed=3, replicates=999)
    assert summary["signflip_exceedances"] == 0
    assert summary["signflip_p"] == pytest.approx(1 / 1000)
    assert draws.shape == (999,)
    summary, _ = stats.sign_flip_test(np.zeros(10), seed=3, replicates=99)
    assert summary["signflip_p"] == 1.0


def test_bootstrap_mean_interval_contains_mean(xy):
    x, _ = xy
    summary, means = stats.bootstrap_mean(x, seed=5, replicates=999)
    assert summary["bootstrap_lower"] < x.mean() < summary["bootstrap_upper"]
    assert means.shape == (999,)


def test_holm_adjust_known_values():
    adjusted = stats.holm_adjust(np.array([0.01, 0.04, 0.03]))
    assert adjusted == pytest.approx([0.03, 0.06, 0.06])
    assert stats.holm_adjust(np.array([0.6, 0.7])) == pytest.approx([1.0, 1.0])


@pytest.mark.parametrize("dtype", ["int16", "int64"])
def test_paired_and_subset_bootstrap_streams(dtype):
    expected = np.random.default_rng(41)
    actual = np.random.default_rng(41)
    for n in [46, 37, 37]:
        rows = stats.bootstrap_indices(n, 11, actual, dtype)
        assert rows.tobytes() == expected.integers(0, n, (11, n), dtype=dtype).tobytes()
        restart = stats.bootstrap_indices(n, 11, 41, dtype)
        assert restart.tobytes() == np.random.default_rng(41).integers(0, n, (11, n), dtype=dtype).tobytes()


@pytest.mark.parametrize("weights", ["integers", "choice"])
def test_wild_weights_and_permutation_stream(weights):
    expected = np.random.default_rng(42)
    actual = np.random.default_rng(42)
    for shape in [(46, 128), (46, 15), (143, 46)]:
        signs = (2.0 * expected.integers(0, 2, size=shape) - 1.0 if weights == "integers"
                 else expected.choice([-1.0, 1.0], size=shape))
        assert stats.sign_weights(actual, shape, weights).tobytes() == signs.tobytes()
    pool = np.arange(53) * 3
    sample = expected.permutation(expected.choice(pool, 24, replace=False))
    assert stats.shuffled_sample(pool, 24, actual).tobytes() == sample.tobytes()
    assert actual.permutation(53).tobytes() == expected.permutation(53).tobytes()
