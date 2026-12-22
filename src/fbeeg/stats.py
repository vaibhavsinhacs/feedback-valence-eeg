"""Shared statistics: correlations, Spearman-Brown step-up, percentile intervals, resampling,
sign-flip tests and multiple-comparison adjustment. Tolerances and quantiles are explicit
arguments because analyses set them differently; callers pass values from config/analysis.yaml.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

TINY = float(np.finfo(float).tiny)


def pearson_rows(x: np.ndarray, y: np.ndarray, min_denominator: float = 0.0) -> np.ndarray:
    """Row-wise Pearson correlation of two (rows, n) arrays; returns shape (rows,).

    r_i = sum_j (x_ij - xbar_i)(y_ij - ybar_i) / sqrt(sum_j (x_ij - xbar_i)^2 sum_j (y_ij - ybar_i)^2),
    sums by ``numpy.sum`` along axis 1. r_i is NaN unless the numerator is finite and the
    denominator is finite and strictly greater than ``min_denominator``.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.shape != y.shape:
        raise ValueError("Correlation arrays must have equal shapes.")
    xc = x - x.mean(axis=1, keepdims=True)
    yc = y - y.mean(axis=1, keepdims=True)
    numerator = np.sum(xc * yc, axis=1)
    denominator = np.sqrt(np.sum(xc**2, axis=1) * np.sum(yc**2, axis=1))
    result = np.full(x.shape[0], np.nan, dtype=float)
    valid = np.isfinite(numerator) & np.isfinite(denominator) & (denominator > min_denominator)
    result[valid] = numerator[valid] / denominator[valid]
    return result


def pearson_columns(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Column-wise Pearson correlation of two (n, columns) arrays; returns shape (columns,).

    r_j = sum_i (x_ij - xbar_j)(y_ij - ybar_j) / sqrt(sum_i (x_ij - xbar_j)^2 sum_i (y_ij - ybar_j)^2),
    sums by ``numpy.sum`` along axis 0; NaN where the denominator is not strictly positive.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.shape != y.shape:
        raise ValueError("Correlation arrays must have equal shapes.")
    xc = x - x.mean(axis=0, keepdims=True)
    yc = y - y.mean(axis=0, keepdims=True)
    denominator = np.sqrt(np.sum(xc * xc, axis=0) * np.sum(yc * yc, axis=0))
    return np.divide(np.sum(xc * yc, axis=0), denominator, out=np.full(x.shape[1], np.nan), where=denominator > 0)


def pearson(x: np.ndarray, y: np.ndarray, min_denominator: float = 0.0, *, inner_product: bool = False) -> float:
    """Pearson r of two vectors, by :func:`pearson_rows` or (``inner_product``) by dot products.

    The inner-product form is used for the session-level point estimate; it returns NaN for
    unequal lengths, fewer than two values or non-finite input.
    """
    if not inner_product:
        return float(pearson_rows(np.asarray(x, float)[None, :], np.asarray(y, float)[None, :], min_denominator)[0])
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) != len(y) or len(x) < 2 or not np.isfinite(x).all() or not np.isfinite(y).all():
        return np.nan
    xc = x - np.mean(x)
    yc = y - np.mean(y)
    denominator = math.sqrt(float(np.dot(xc, xc)) * float(np.dot(yc, yc)))
    if not np.isfinite(denominator) or denominator <= min_denominator:
        return np.nan
    return float(np.dot(xc, yc) / denominator)


def average_ranks(values: np.ndarray) -> np.ndarray:
    """Ranks 1..n with tied values given the mean of their ranks (scipy ``rankdata``, method 'average')."""
    from scipy.stats import rankdata

    return rankdata(np.asarray(values, dtype=float), method="average")


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman rank correlation: :func:`pearson` applied to average ranks."""
    return pearson(average_ranks(x), average_ranks(y))


def spearman_brown(r: Any, tolerance: float) -> Any:
    """Spearman-Brown step-up from a half-length to a full-length correlation (scalar or array).

    r_SB = 2 r / (1 + r); NaN where r is not finite or |1 + r| <= ``tolerance``.
    """
    scalar = np.ndim(r) == 0
    values = np.atleast_1d(np.asarray(r, dtype=float))
    denominator = 1.0 + values
    result = np.full(values.shape, np.nan, dtype=float)
    valid = np.isfinite(values) & (np.abs(denominator) > tolerance)
    result[valid] = (2.0 * values[valid]) / denominator[valid]
    return float(result[0]) if scalar else result


def zscore(values: np.ndarray) -> np.ndarray:
    """Standardize a vector, (x - mean) / SD (ddof=1); ValueError if SD is zero or non-finite."""
    array = np.asarray(values, dtype=float)
    sd = float(array.std(ddof=1))
    if not np.isfinite(sd) or sd <= 0:
        raise ValueError("Cannot standardize a constant or non-finite vector.")
    return (array - float(array.mean())) / sd


def zscore_columns(values: np.ndarray) -> np.ndarray:
    """Standardize each column of a 2-D array (ddof=1); raises ValueError on a constant column."""
    array = np.asarray(values, dtype=float)
    means = array.mean(axis=0, keepdims=True)
    sds = array.std(axis=0, ddof=1, keepdims=True)
    if not np.isfinite(sds).all() or (sds <= 0).any():
        raise ValueError("Cannot standardize one or more columns.")
    return (array - means) / sds


def central_probabilities(level: float) -> tuple[float, float]:
    """Lower and upper quantile probabilities of a central interval: ((1-level)/2, 1-(1-level)/2)."""
    tail = (1.0 - level) / 2.0
    return tail, 1.0 - tail


def percentile_interval(
    values: np.ndarray,
    level: float = 0.95,
    probabilities: Sequence[float] | None = None,
) -> dict[str, float]:
    """Percentile interval of the finite values of a resampling distribution.

    Linear-interpolated ``numpy.quantile`` at ``probabilities``, or at
    :func:`central_probabilities` of ``level`` if not given. Returns lower, upper, n_valid,
    n_invalid and valid_fraction; bounds are NaN when no value is finite.
    """
    values = np.asarray(values, dtype=float)
    valid = values[np.isfinite(values)]
    n_total = int(values.size)
    n_valid = int(valid.size)
    fraction = float(n_valid / n_total) if n_total > 0 else math.nan
    if probabilities is None:
        probabilities = central_probabilities(level)
    if n_valid == 0:
        lower = upper = math.nan
    else:
        lower, upper = np.quantile(valid, list(probabilities), method="linear")
    return {
        "lower": float(lower),
        "upper": float(upper),
        "n_valid": n_valid,
        "n_invalid": n_total - n_valid,
        "valid_fraction": fraction,
    }


def bootstrap_indices(
    n: int, replicates: int, seed: int | np.random.Generator, dtype: str | None = None
) -> np.ndarray:
    """Nonparametric bootstrap indices over n units, shape (replicates, n).

    Draws ``integers(0, n, size=(replicates, n), dtype=dtype)`` from ``default_rng(seed)``, or
    from ``seed`` itself if it is a Generator (advancing its stream). The integer dtype changes
    the stream, so it is part of the specification.
    """
    rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
    if dtype is None:
        return rng.integers(0, n, size=(replicates, n))
    return rng.integers(0, n, size=(replicates, n), dtype=np.dtype(dtype))


def shuffled_sample(pool: np.ndarray, count: int, rng: np.random.Generator) -> np.ndarray:
    """``count`` elements of ``pool``: ``rng.choice`` without replacement, then ``rng.permutation``.

    Callers split the permuted sample into halves.
    """
    positions = rng.choice(len(pool), size=count, replace=False)
    return pool[rng.permutation(positions)]


def sign_weights(rng: np.random.Generator, shape: tuple[int, int], weights: str = "choice") -> np.ndarray:
    """Rademacher (+/-1) signs of ``shape`` for a randomization or wild bootstrap test.

    Drawn as ``2 integers(0, 2) - 1`` ('integers') or ``choice([-1, 1])`` ('choice'); the shape's
    axis order fixes the stream order.
    """
    if weights == "integers":
        return 2.0 * rng.integers(0, 2, size=shape, endpoint=False) - 1.0
    if weights == "choice":
        return rng.choice(np.array([-1.0, 1.0]), size=shape, replace=True)
    raise ValueError(f"Unknown weights: {weights}")


def sign_flip_test(values: np.ndarray, seed: int, replicates: int) -> tuple[dict[str, Any], np.ndarray]:
    """Two-sided sign-flip randomization test of a zero mean.

    Signs s_bj are drawn by ``default_rng(seed).choice([-1, 1], size=(replicates, n))``.
    The randomization statistic is m_b = mean_j(s_bj v_j) and
    p = (1 + #{b : |m_b| >= |mean(v)|}) / (replicates + 1).
    Returns (summary, randomization means).
    """
    values = np.asarray(values, dtype=float)
    observed = float(np.mean(values))
    rng = np.random.default_rng(seed)
    signs = sign_weights(rng, (replicates, len(values)))
    draws = np.mean(signs * values[None, :], axis=1)
    exceedances = int(np.sum(np.abs(draws) >= abs(observed)))
    p_value = float((1 + exceedances) / (replicates + 1))
    return (
        {
            "n": int(len(values)),
            "mean": observed,
            "n_positive": int(np.sum(values > 0)),
            "signflip_replicates": int(replicates),
            "signflip_seed": int(seed),
            "signflip_exceedances": exceedances,
            "signflip_p": p_value,
        },
        draws,
    )


def bootstrap_mean(
    values: np.ndarray, seed: int, replicates: int, level: float = 0.95
) -> tuple[dict[str, Any], np.ndarray]:
    """Percentile bootstrap interval for a mean over independent units.

    Indices come from :func:`bootstrap_indices` (default integer dtype); the
    bootstrap statistic is the mean of the resampled values.
    """
    values = np.asarray(values, dtype=float)
    indices = bootstrap_indices(len(values), replicates, seed)
    means = np.mean(values[indices], axis=1)
    interval = percentile_interval(means, level)
    return (
        {
            "bootstrap_replicates": int(replicates),
            "bootstrap_seed": int(seed),
            "bootstrap_valid": interval["n_valid"],
            "bootstrap_valid_fraction": interval["valid_fraction"],
            "bootstrap_lower": interval["lower"],
            "bootstrap_upper": interval["upper"],
        },
        means,
    )


def holm_adjust(p_values: np.ndarray) -> np.ndarray:
    """Holm step-down adjusted p-values.

    With p sorted ascending, p_(i) adjusted = max_{j<=i} (m - j + 1) p_(j),
    clipped to [0, 1] (Holm 1979).
    """
    p_values = np.asarray(p_values, dtype=float)
    order = np.argsort(p_values)
    ranked = p_values[order]
    adjusted_ranked = np.maximum.accumulate((len(ranked) - np.arange(len(ranked))) * ranked)
    adjusted = np.empty_like(adjusted_ranked)
    adjusted[order] = np.clip(adjusted_ranked, 0.0, 1.0)
    return adjusted


def benjamini_hochberg(p_values: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (q-values).

    With p sorted ascending, q_(i) = min_{j>=i} p_(j) / (j / m), clipped at 1
    (Benjamini and Hochberg 1995); computed as in ``statsmodels``
    ``multipletests(method='fdr_bh')``.
    """
    p_values = np.asarray(p_values, dtype=float)
    order = np.argsort(p_values)
    ranked = p_values[order]
    m = len(ranked)
    raw = ranked / (np.arange(1, m + 1) / float(m))
    adjusted_ranked = np.minimum.accumulate(raw[::-1])[::-1]
    adjusted_ranked[adjusted_ranked > 1] = 1
    adjusted = np.empty_like(adjusted_ranked)
    adjusted[order] = adjusted_ranked
    return adjusted
