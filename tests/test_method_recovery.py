import numpy as np
from scipy.stats import spearmanr

from fbeeg.method_recovery import correlation, metrics


def test_correlation_matches_pearson_per_row():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(4, 30))
    y = 0.5 * x + rng.normal(size=(4, 30))
    expected = [np.corrcoef(a, b)[0, 1] for a, b in zip(x, y)]
    np.testing.assert_allclose(correlation(x, y), expected, rtol=1e-12)


def test_correlation_of_constant_estimates_is_undefined():
    x = np.arange(5.0)
    assert np.isnan(correlation(x, np.full(5, 2.0)))


def test_metrics_of_monotone_distortion():
    rng = np.random.default_rng(4)
    x = rng.normal(size=40)
    y = np.exp(x)
    m = metrics(x, y)
    assert m["spearman"] == 1.0
    np.testing.assert_allclose(m["spearman"], spearmanr(x, y).statistic)
    np.testing.assert_allclose(m["rmse"], np.sqrt(np.mean((y - x) ** 2)))
    np.testing.assert_allclose(m["median_error"], np.median(y - x))


def test_metrics_of_shifted_estimates():
    x = np.linspace(0.1, 0.9, 9)
    m = metrics(x, x + 0.2)
    np.testing.assert_allclose([m["pearson"], m["rmse"], m["median_error"]], [1.0, 0.2, 0.2])
