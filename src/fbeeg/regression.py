"""Linear models with group fixed effects (absorbed or as patsy dummies) and CR1 cluster-robust
inference, linear combinations, a restricted wild-cluster bootstrap-t, leave-one-cluster-out
refits, HC3 OLS and a pairs bootstrap.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
import pandas as pd
import patsy
import statsmodels.formula.api as smf
from scipy import sparse
from scipy import stats as sps
from statsmodels.stats.sandwich_covariance import cov_cluster

from fbeeg import stats


def group_codes(first: Sequence[Any], second: Sequence[Any], separator: str = "::") -> tuple[np.ndarray, list[str]]:
    """Integer codes of ``first`` + separator + ``second`` labels in sorted order; (codes, labels)."""
    keys = pd.Series(first).astype(str).reset_index(drop=True) + separator + pd.Series(second).astype(str).reset_index(drop=True)
    levels = sorted(keys.unique())
    mapping = {level: index for index, level in enumerate(levels)}
    return keys.map(mapping).to_numpy(dtype=int), levels


def demean_by_group(values: np.ndarray, groups: np.ndarray, method: str = "numpy") -> np.ndarray:
    """Values (vector or columns) minus their group means.

    'numpy': subtract ``numpy.mean`` per group in sorted code order; 'pandas': subtract
    ``groupby(groups, sort=False).transform('mean')``. They differ only in the last bit.
    """
    if method == "numpy":
        output = np.asarray(values, dtype=float).copy()
        for code in np.unique(groups):
            mask = groups == code
            output[mask] -= np.mean(output[mask], axis=0)
        return output
    if method == "pandas":
        array = np.asarray(values, dtype=float)
        frame = pd.DataFrame(array.reshape(len(array), -1))
        centered = frame - frame.groupby(pd.Series(np.asarray(groups)), sort=False).transform("mean")
        out = centered.to_numpy(float)
        return out[:, 0] if array.ndim == 1 else out
    raise ValueError(f"Unknown method: {method}")


def cluster_meat(x: np.ndarray, residual: np.ndarray, groups: np.ndarray, *, stacked: bool = False) -> np.ndarray:
    """Cluster-robust meat sum_g (X_g'u_g)(X_g'u_g)', clusters in sorted order.

    ``stacked`` (session dummy designs) forms S'S from the stacked scores; otherwise (within and
    participant designs) outer products are accumulated in order. The reductions differ in
    floating point even when the scores agree.
    """
    codes = np.unique(groups)
    scores = np.empty((len(codes), x.shape[1])) if stacked else None
    meat = np.zeros((x.shape[1], x.shape[1]))
    for i, code in enumerate(codes):
        mask = groups == code
        score = x[mask].T @ residual[mask]
        if stacked:
            scores[i] = score
        else:
            meat += np.outer(score, score)
    return scores.T @ scores if stacked else meat


def gaussian_log_likelihood(rss: float, n: int) -> float:
    """Maximized Gaussian log likelihood of a least-squares fit.

    logL = -n/2 (log 2 pi + 1 + log(RSS/n)), with RSS/n floored at the smallest positive float.
    """
    variance = max(rss / n, np.finfo(float).tiny)
    return float(-0.5 * n * (math.log(2.0 * math.pi) + 1.0 + math.log(variance)))


def absorbed_fixed_effects_cr1(y: np.ndarray, x: np.ndarray, groups: np.ndarray, level: float = 0.95) -> dict[str, Any]:
    """Slopes of y on x with absorbed group fixed effects and CR1 errors clustered by group.

    With y~, X~ demeaned within group (numpy method; slopes equal the dummy-variable fit):
    beta = (X~'X~)^-1 X~'y~; V = c (X~'X~)^-1 [sum_g X~_g'u_g u_g'X~_g] (X~'X~)^-1,
    c = G/(G-1) (N-1)/(N-K), K = G + p; t tests and intervals with G - 1 df (Cameron and
    Miller 2015). Also within R^2 = 1 - RSS/TSS, Gaussian logL, AIC = -2 logL + 2K,
    BIC = -2 logL + K log N, population SDs of the demeaned data, standardized slopes
    beta SD_x / SD_y, cond of the scaled X~'X~ and, for two predictors, r and VIF = 1/(1 - r^2).
    Raises RuntimeError for a rank-deficient design or invalid covariance.
    """
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    y_within = demean_by_group(y, groups)
    x_within = demean_by_group(x, groups)
    n, p = len(y), x_within.shape[1]
    n_groups = len(np.unique(groups))
    k = n_groups + p
    rank = int(np.linalg.matrix_rank(x_within))
    if rank != p:
        raise RuntimeError(f"Rank-deficient design: rank {rank}, predictors {p}.")
    xtx_inverse = np.linalg.inv(x_within.T @ x_within)
    beta = xtx_inverse @ (x_within.T @ y_within)
    residual = y_within - x_within @ beta
    meat = cluster_meat(x_within, residual, groups)
    if n_groups <= 1 or n <= k:
        raise RuntimeError("CR1 small-sample correction is not estimable.")
    factor = float((n_groups / (n_groups - 1.0)) * ((n - 1.0) / (n - k)))
    covariance = factor * xtx_inverse @ meat @ xtx_inverse
    variances = np.diag(covariance)
    if not np.isfinite(variances).all() or np.any(variances < -1e-12):
        raise RuntimeError("Invalid CR1 covariance diagonal.")
    se = np.sqrt(np.clip(variances, 0.0, None))
    if np.any(se <= 0.0):
        raise RuntimeError("A CR1 standard error is not positive.")
    df = n_groups - 1
    t_values = beta / se
    p_values = 2.0 * sps.t.sf(np.abs(t_values), df=df)
    critical = float(sps.t.ppf(stats.central_probabilities(level)[1], df=df))
    rss = float(np.dot(residual, residual))
    tss = float(np.dot(y_within, y_within))
    log_likelihood = gaussian_log_likelihood(rss, n)
    x_scales = np.std(x_within, axis=0, ddof=0)
    y_scale = float(np.std(y_within, ddof=0))
    scaled = x_within / x_scales
    if p == 2:
        correlation = float(np.corrcoef(x_within[:, 0], x_within[:, 1])[0, 1])
        vif = float(1.0 / (1.0 - correlation ** 2))
    else:
        correlation, vif = math.nan, 1.0
    return {
        "n_groups": n_groups, "n": n, "n_predictors": p, "n_parameters": k, "rank": rank, "cr1_factor": factor, "df": df,
        "beta": beta, "se": se, "t": t_values, "p": p_values,
        "ci_lower": beta - critical * se, "ci_upper": beta + critical * se,
        "rss": rss, "tss": tss, "within_r2": float(1.0 - rss / tss), "rmse": float(math.sqrt(rss / n)),
        "log_likelihood": log_likelihood,
        "aic": float(-2.0 * log_likelihood + 2.0 * k), "bic": float(-2.0 * log_likelihood + k * math.log(n)),
        "x_sd": x_scales, "y_sd": y_scale, "standardized_beta": beta * x_scales / y_scale,
        "condition_number": float(np.linalg.cond(scaled.T @ scaled)),
        "predictor_correlation": correlation, "vif": vif,
    }


def within_group_least_squares(y_within: np.ndarray, x_within: np.ndarray) -> tuple[np.ndarray, float]:
    """(beta, RSS) of demeaned y on demeaned X by ``numpy.linalg.lstsq``; raises RuntimeError if X is rank deficient."""
    rank = int(np.linalg.matrix_rank(x_within))
    if rank != x_within.shape[1]:
        raise RuntimeError(f"Rank-deficient design: rank {rank}, columns {x_within.shape[1]}.")
    beta = np.linalg.lstsq(x_within, y_within, rcond=None)[0]
    residual = y_within - x_within @ beta
    return beta, float(residual @ residual)


def partial_r2(rss_reduced: float, rss_full: float) -> float:
    """Incremental variance explained, (RSS_reduced - RSS_full) / RSS_reduced."""
    return (rss_reduced - rss_full) / rss_reduced


def cluster_codes(labels: Sequence[Any]) -> tuple[np.ndarray, list[str]]:
    """Integer cluster codes in sorted label order (labels as stripped strings); returns (codes, levels)."""
    series = pd.Series(labels).astype("string").str.strip().reset_index(drop=True)
    codes, levels = pd.factorize(series, sort=True)
    return np.asarray(codes, dtype=int), [str(level) for level in levels]


def formula_design(formula: str, data: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Outcome vector, design matrix and column names of a patsy formula (missing values raise)."""
    y_frame, x_frame = patsy.dmatrices(formula, data.reset_index(drop=True), return_type="dataframe", NA_action="raise")
    return y_frame.iloc[:, 0].to_numpy(dtype=float), x_frame.to_numpy(dtype=float), list(x_frame.columns)


def _inference(beta: np.ndarray, covariance: np.ndarray, n_clusters: int, level: float) -> dict[str, Any]:
    se = np.sqrt(np.clip(np.diag(covariance), 0.0, None))
    t_values = beta / se
    df = n_clusters - 1
    critical = float(sps.t.ppf(stats.central_probabilities(level)[1], df=df))
    return {"se": se, "t": t_values, "df": df, "p": 2.0 * sps.t.sf(np.abs(t_values), df=df),
            "ci_lo": beta - critical * se, "ci_hi": beta + critical * se}


def least_squares_cr1(y: np.ndarray, x: np.ndarray, clusters: Sequence[Any], level: float = 0.95) -> dict[str, Any]:
    """OLS by ``numpy.linalg.lstsq`` with CR1 cluster-robust covariance.

    V = c (X'X)^-1 [sum_g X_g'u_g u_g'X_g] (X'X)^-1, symmetrized, c = G/(G-1) (N-1)/(N-p) with
    p design columns including fixed-effect dummies; t tests and intervals with G - 1 df
    (Cameron and Miller 2015). Also returns (X'X)^-1, cluster codes, cond(X) and R^2. Raises
    RuntimeError for a rank-deficient design, non-finite data or invalid variances.
    """
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    if not np.isfinite(y).all() or not np.isfinite(x).all():
        raise RuntimeError("Non-finite design or outcome.")
    n, p = x.shape
    rank = int(np.linalg.matrix_rank(x))
    if rank != p:
        raise RuntimeError(f"Design not full rank: rank {rank}, columns {p}.")
    codes, levels = cluster_codes(clusters)
    n_clusters = len(levels)
    if n_clusters <= 1:
        raise RuntimeError("Fewer than two clusters.")
    beta = np.linalg.lstsq(x, y, rcond=None)[0]
    residual = y - x @ beta
    xtx_inverse = np.linalg.inv(x.T @ x)
    meat = cluster_meat(x, residual, codes)
    factor = n_clusters / (n_clusters - 1) * (n - 1) / (n - p)
    covariance = factor * xtx_inverse @ meat @ xtx_inverse
    covariance = (covariance + covariance.T) / 2.0
    variances = np.diag(covariance)
    if not np.isfinite(variances).all() or np.any(variances <= 0):
        raise RuntimeError("Invalid CR1 variances.")
    return {"beta": beta, "cov": covariance, **_inference(beta, covariance, n_clusters, level),
            "rows": n, "columns": p, "rank": rank, "clusters": n_clusters, "codes": codes, "xtx_inv": xtx_inverse, "cr1_factor": factor,
            "condition_number": float(np.linalg.cond(x)),
            "r_squared": float(1.0 - np.sum(residual ** 2) / np.sum((y - np.mean(y)) ** 2))}


def statsmodels_cr1(formula: str, data: pd.DataFrame, cluster: str, level: float = 0.95) -> dict[str, Any]:
    """OLS of a formula by statsmodels with CR1 covariance ``cov_cluster(use_correction=True)``.

    The estimator of :func:`least_squares_cr1` through a different (pseudoinverse) solver; t tests
    with G - 1 df. Also returns the design, outcome, term names, (X'X)^-1, cluster codes, rank,
    cond(X), R^2, adjusted R^2 and residual RMSE sqrt(RSS / (N - rank)).
    """
    model = smf.ols(formula=formula, data=data, missing="raise")
    fit = model.fit()
    x = np.asarray(model.exog, dtype=float)
    used = data.loc[pd.Index(model.data.row_labels)]
    codes, levels = cluster_codes(used[cluster])
    beta = np.asarray(fit.params, dtype=float)
    covariance = np.asarray(cov_cluster(fit, codes, use_correction=True), dtype=float)
    n, p = x.shape
    rank = int(np.linalg.matrix_rank(x))
    residual = np.asarray(fit.resid, dtype=float)
    n_clusters = len(levels)
    return {"beta": beta, "cov": covariance, **_inference(beta, covariance, n_clusters, level),
            "terms": list(model.exog_names), "x": x, "y": np.asarray(model.endog, dtype=float),
            "rows": n, "columns": p, "rank": rank, "clusters": n_clusters, "codes": codes, "cluster_labels": used[cluster],
            "xtx_inv": np.linalg.inv(x.T @ x), "cr1_factor": n_clusters / (n_clusters - 1) * (n - 1) / (n - p),
            "condition_number": float(np.linalg.cond(x)), "r_squared": float(fit.rsquared), "adjusted_r_squared": float(fit.rsquared_adj),
            "residual_rmse": float(np.sqrt(np.sum(residual ** 2) / (n - rank)))}


def linear_combination(fit: dict[str, Any], terms: list[str], weights: dict[str, float], level: float = 0.95) -> dict[str, float]:
    """Linear combination L'beta of named coefficients, variance L'VL, t test with the fit's df."""
    vector = np.zeros(len(terms), dtype=float)
    for term, weight in weights.items():
        if term not in terms:
            raise RuntimeError(f"Linear-combination term missing: {term}")
        vector[terms.index(term)] = float(weight)
    estimate = float(vector @ fit["beta"])
    variance = float(vector @ fit["cov"] @ vector)
    if not np.isfinite(variance) or variance <= 0:
        raise RuntimeError("Invalid linear-combination variance.")
    se = float(np.sqrt(variance))
    t_value = estimate / se
    df = int(fit["df"])
    critical = float(sps.t.ppf(stats.central_probabilities(level)[1], df=df))
    return {"estimate": estimate, "se": se, "t": float(t_value), "df": df, "p": float(2.0 * sps.t.sf(abs(t_value), df=df)),
            "ci_lo": float(estimate - critical * se), "ci_hi": float(estimate + critical * se)}


def restricted_wild_cluster_t(y: np.ndarray, x: np.ndarray, fit: dict[str, Any], target: int, seed: int, replicates: int,
                              batch: int, weights: str = "integers",
                              interval_probabilities: Sequence[float] = (0.025, 0.975),
                              layout: str = "cluster_major", return_replicates: bool = False) -> dict[str, Any]:
    """Restricted Rademacher wild-cluster bootstrap-t for coefficient ``target``.

    Cameron, Gelbach and Miller (2008). Under H0 (beta_target = 0) the restricted lstsq fit
    y = X_0 b_0 + e_0 gives y* = X_0 b_0 + w_g(i) e_0,i, one weight per cluster. Each y* is
    refitted with the full design: t* = beta*_target / SE*, SE*^2 = c sum_g (sum_{i in g} h_i u*_i)^2,
    h = X (X'X)^-1 e_target, c the fit's CR1 factor. Weights come from ``default_rng(seed)``
    via :func:`fbeeg.stats.sign_weights`, either as (G, batch) blocks, one column per replicate
    ('cluster_major'), or as one (B, G) draw, one row per replicate ('replicate_major', still
    evaluated in blocks of ``batch``).
    p = (1 + #{|t*| >= |t|}) / (B + 1); interval [beta - q_hi SE, beta - q_lo SE] from linear
    quantiles of t* at ``interval_probabilities``, with beta, SE and t from ``fit``.
    ``return_replicates`` adds 'beta_star', 'se_star' and 't_star'.
    """
    restricted = np.delete(x, target, axis=1)
    restricted_beta, _, restricted_rank, _ = np.linalg.lstsq(restricted, y, rcond=None)
    if restricted_rank != restricted.shape[1]:
        raise RuntimeError("Restricted design is rank deficient.")
    fitted = restricted @ restricted_beta
    residual = y - fitted
    codes, n_clusters, n = fit["codes"], int(fit["clusters"]), int(fit["rows"])
    projection = fit["xtx_inv"] @ x.T
    leverage = x @ fit["xtx_inv"][:, target]
    aggregation = sparse.csr_matrix((np.ones(n, dtype=float), (codes, np.arange(n))), shape=(n_clusters, n))
    rng = np.random.default_rng(seed)

    if layout == "replicate_major":
        all_weights = stats.sign_weights(rng, (replicates, n_clusters), weights)
    elif layout != "cluster_major":
        raise ValueError(f"Unknown layout: {layout}")
    t_star = np.empty(replicates, dtype=float)
    beta_target = np.empty(replicates, dtype=float)
    se_target = np.empty(replicates, dtype=float)
    done = 0
    while done < replicates:
        size = min(batch, replicates - done)
        if layout == "replicate_major":
            cluster_weights = all_weights[done:done + size].T
        else:
            cluster_weights = stats.sign_weights(rng, (n_clusters, size), weights)
        y_star = fitted[:, None] + residual[:, None] * cluster_weights[codes, :]
        beta_star = projection @ y_star
        residual_star = y_star - x @ beta_star
        scores = aggregation @ (leverage[:, None] * residual_star)
        variance = fit["cr1_factor"] * np.sum(np.square(scores), axis=0)
        if not np.isfinite(variance).all() or np.any(variance <= 0):
            raise RuntimeError("Invalid bootstrap variance.")
        beta_target[done:done + size] = beta_star[target, :]
        se_target[done:done + size] = np.sqrt(variance)
        t_star[done:done + size] = beta_star[target, :] / np.sqrt(variance)
        done += size
    observed_t = float(fit["t"][target])
    estimate, se = float(fit["beta"][target]), float(fit["se"][target])
    q_low, q_high = np.quantile(t_star, list(interval_probabilities), method="linear")
    return {"observed_estimate": estimate, "observed_cr1_se": se, "observed_t": observed_t,
            "wild_p": float((1 + np.sum(np.abs(t_star) >= abs(observed_t))) / (replicates + 1)),
            "bootstrap_t_ci_lower": float(estimate - q_high * se), "bootstrap_t_ci_upper": float(estimate - q_low * se),
            **({"beta_star": beta_target, "se_star": se_target, "t_star": t_star} if return_replicates else {})}


def leave_one_cluster_out(formula: str, data: pd.DataFrame, cluster: str, term: str) -> pd.DataFrame:
    """Coefficient ``term`` refitted by statsmodels OLS leaving out each cluster in sorted order."""
    rows = []
    labels = data[cluster].astype(str)
    for left_out in sorted(labels.unique()):
        model = smf.ols(formula=formula, data=data.loc[labels != left_out].copy())
        fit = model.fit()
        if term not in model.exog_names:
            raise RuntimeError(f"Missing term {term}")
        rows.append({"left_out": left_out, "estimate": float(fit.params.iloc[model.exog_names.index(term)])})
    return pd.DataFrame(rows)


def ols_hc3(y: np.ndarray, x: np.ndarray, level: float = 0.95) -> dict[str, Any]:
    """OLS with HC3 heteroskedasticity-consistent covariance (MacKinnon and White 1985).

    beta = (X'X)^-1 X'y; V = (X'X)^-1 X' diag(e_i^2 / (1 - h_i)^2) X (X'X)^-1 with
    h_i = x_i (X'X)^-1 x_i'; t tests and intervals with N - rank df. Raises RuntimeError for a
    rank-deficient design, a leverage of 1 or no residual degrees of freedom.
    """
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    if not np.isfinite(y).all() or not np.isfinite(x).all():
        raise RuntimeError("Non-finite design or outcome.")
    n, p = x.shape
    rank = int(np.linalg.matrix_rank(x))
    if rank != p:
        raise RuntimeError(f"Design not full rank: rank {rank}, columns {p}.")
    bread = np.linalg.inv(x.T @ x)
    beta = bread @ (x.T @ y)
    residual = y - x @ beta
    leverage = np.sum(x @ bread * x, axis=1)
    if np.any(leverage >= 1.0):
        raise RuntimeError("Leverage of 1.")
    adjusted = residual / (1.0 - leverage)
    covariance = bread @ (x.T @ (x * (adjusted * adjusted)[:, None])) @ bread
    se = np.sqrt(np.diag(covariance))
    df = n - rank
    if df <= 0:
        raise RuntimeError("No residual degrees of freedom.")
    t_values = beta / se
    critical = float(sps.t.ppf(stats.central_probabilities(level)[1], df=df))
    return {"beta": beta, "cov": covariance, "se": se, "t": t_values, "df": df, "p": 2.0 * sps.t.sf(np.abs(t_values), df=df),
            "ci_lo": beta - critical * se, "ci_hi": beta + critical * se, "rows": n, "columns": p, "rank": rank}


def pairs_bootstrap_coefficient(y: np.ndarray, x: np.ndarray, target: int, seed: int, replicates: int,
                                level: float = 0.95) -> dict[str, Any]:
    """Case-resampling (pairs) bootstrap of one OLS coefficient.

    Each replicate draws ``integers(0, n, n)`` row indices from one ``default_rng(seed)`` stream
    and solves the normal equations of the resampled rows. Two-sided
    p = min(1, 2 min((1 + #{b* <= 0}), (1 + #{b* >= 0})) / (B + 1)); linear percentile interval.
    Raises RuntimeError if any resample is rank deficient. Also returns the replicate estimates.
    """
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    n, p = x.shape
    rng = np.random.default_rng(seed)
    estimates = np.empty(replicates, dtype=float)
    for replicate in range(replicates):
        index = stats.bootstrap_indices(n, 1, rng)[0]
        xb, yb = x[index, :], y[index]
        if np.linalg.matrix_rank(xb) != p:
            raise RuntimeError("Rank-deficient bootstrap resample.")
        estimates[replicate] = np.linalg.solve(xb.T @ xb, xb.T @ yb)[target]
    if not np.isfinite(estimates).all():
        raise RuntimeError("Non-finite bootstrap estimate.")
    lower = (1.0 + int(np.sum(estimates <= 0.0))) / (replicates + 1.0)
    upper = (1.0 + int(np.sum(estimates >= 0.0))) / (replicates + 1.0)
    low, high = np.quantile(estimates, list(stats.central_probabilities(level)), method="linear")
    return {"bootstrap_p": float(min(1.0, 2.0 * min(lower, upper))), "ci_lower": float(low), "ci_upper": float(high),
            "estimates": estimates}
