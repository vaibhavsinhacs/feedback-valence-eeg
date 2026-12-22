"""Session-specific prediction-error slopes and held-out random-slope calibration."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import chi2, binomtest
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.sandwich_covariance import cov_hac

from fbeeg import population_models as pm

KEY = ["analysis_role", "latent_model"]
SESSION = ["participant_id", "session_id"]


def session_fits(blocks, ids):
    """Per-session OLS of y = intercept + b_v v + b_p PE: slopes, OLS and HAC SEs, lag-1 residual correlation.

    OLS variance uses RSS / (n - 3); HAC uses Bartlett weights over floor(4 (n/100)^(2/9)) retained-trial
    lags with the n / (n - 3) correction.
    """
    rows = []
    for (pid, sid), block in zip(ids, blocks, strict=True):
        y, v, pe = block.T
        n = len(y)
        x = np.column_stack((np.ones(n), v, pe))
        if n <= 3 or not np.isfinite(block).all() or np.linalg.matrix_rank(x) != 3:
            raise ValueError(f"Invalid session design {pid} {sid}")
        fit = OLS(y, x).fit()
        lag = int(np.floor(4 * (n / 100)**(2/9)))
        hac_se = np.sqrt(cov_hac(fit, nlags=lag, use_correction=True)[2, 2])
        r1 = np.corrcoef(fit.resid[:-1], fit.resid[1:])[0, 1]
        rows.append(dict(participant_id=pid, session_id=sid, n=n, lag=lag, rho1=r1,
                         valence=fit.params[1], pe=fit.params[2], ols=fit.bse[2], hac=hac_se,
                         valence_pe_r=np.corrcoef(v, pe)[0, 1]))
    return pd.DataFrame(rows)


def heterogeneity(slopes, se):
    """Random-effects meta-analysis of slopes: Cochran Q (w = 1/SE²), I² >= 0, DerSimonian-Laird tau².

    The mean weights each slope by 1 / (SE² + tau²).
    """
    if len(slopes) < 2 or not (np.isfinite(slopes).all() and np.isfinite(se).all() and (se > 0).all()):
        raise ValueError("Need at least two finite slopes with positive SEs")
    w = 1 / se**2
    fixed = np.average(slopes, weights=w)
    q = np.sum(w * (slopes - fixed)**2)
    df = len(slopes) - 1
    tau2 = max(0., (q - df) / (w.sum() - (w @ w) / w.sum()))
    weights = 1 / (se**2 + tau2)
    return dict(q=q, df=df, p=chi2.sf(q, df), i2=100 * max(0., 1 - df/q) if q else 0.,
                tau2=tau2, fixed_mean=fixed, mean=np.average(slopes, weights=weights),
                mean_se=1 / np.sqrt(weights.sum()))


def cells(trials, settings, method, folder):
    """Yield chronological session arrays, fits and matched shifts and normals per cohort and PE model."""
    null = settings["cross_validation"]["calibrated_null"]
    ref = pd.read_csv(folder / "heldout_null.csv").set_index(KEY + ["null"]).sort_index()
    reps = pd.read_csv(folder / "heldout_null_replicates.csv")
    folds = pd.read_csv(folder / "heldout_pairwise.csv")
    folds = folds[(folds.model_A == "joint") & (folds.model_B == "valence_only")].set_index(KEY)
    seed = int(null["seed"])
    rng = np.random.default_rng(seed)
    # Normals come from a separate spawned child stream; shifts and normals are reused across all matched variants.
    normals = np.random.default_rng(np.random.SeedSequence(seed).spawn(1)[0])
    for cohort in settings["cohorts"]:
        frame = trials[trials.analysis_role == cohort]
        groups = frame.groupby(SESSION, sort=True)
        ids = list(groups.indices)
        if not ids or len({pid for pid, _ in ids}) != len(ids):
            raise ValueError("Expected one independent session per participant within each cell")
        if (groups.pooled_event_index.diff().dropna() <= 0).any():
            raise ValueError("Retained feedback events must be in increasing order")
        for model, column in settings["pe_columns"].items():
            blocks = pm._session_arrays(frame, [settings["outcome"], settings["valence"], column])
            key = dict(method=method, analysis_role=cohort, latent_model=model)
            pair = (cohort, model)
            observed = folds.at[pair, "total_delta_test_log_likelihood_A_minus_B"]
            sizes = np.array([len(b) for b in blocks])
            shape = (int(null["replicates"]), len(blocks))
            shifts = rng.integers(sizes, size=shape)
            z = normals.standard_normal(shape)
            previous = reps[(reps.analysis_role == cohort) & (reps.latent_model == model)]
            yield key, blocks, session_fits(blocks, ids), observed, shifts, z, ref.loc[pair, :], previous


def summarize_fits(fits):
    """Return the two meta-analyses of the same session PE slopes."""
    return {se: heterogeneity(fits.pe.to_numpy(), fits[se].to_numpy()) for se in ("ols", "hac")}


def heldout_delta(xx, xy, yy, n):
    """Leave-one-session-out joint minus valence-only Gaussian log likelihood, summed per replicate.

    xx: sessions x 2 x 2, xy: draws x sessions x 2, yy: draws x sessions. Training cross-products are the
    totals minus the held-out session's; variance = training RSS / training trials, as in workflow 08.
    """
    def score(k):
        a = xx[:, :k, :k]
        b = xy[:, :, :k]
        a_train = a.sum(axis=0) - a
        b_train = b.sum(axis=1, keepdims=True) - b
        beta = np.linalg.solve(a_train, b_train[..., None])[..., 0]
        rss = yy.sum(axis=1, keepdims=True) - yy - (beta * b_train).sum(axis=2)
        variance = rss / (n.sum() - n)
        if not (variance > 0).all():
            raise ValueError("Invalid training variance")
        test = yy - 2 * (b * beta).sum(axis=2) + np.einsum("bsi,sij,bsj->bs", beta, a, beta)
        return -.5 * (n * np.log(2 * np.pi * variance) + test / variance)
    return (score(2) - score(1)).sum(axis=1)


def null_moments(blocks, shifts, baseline):
    """Per-session cross-products of no-PE null outcomes, before adding random PE slopes.

    Each null outcome is the fitted valence term plus circularly shifted valence residuals (as in
    workflow 08), centred but not rescaled.
    """
    if baseline == "pooled":
        y, v, _ = np.vstack(blocks).T
        pooled = (v @ y) / (v @ v)
    elif baseline != "session_slope":
        raise ValueError(baseline)
    xx = np.empty((len(blocks), 2, 2))
    xy = np.empty((*shifts.shape, 2))
    yy = np.empty(shifts.shape)
    for j, block in enumerate(blocks):
        y, v, _ = block.T
        x = block[:, 1:]
        fit = v * (pooled if baseline == "pooled" else (v @ y) / (v @ v))
        idx = (np.arange(len(y)) - shifts[:, j, None]) % len(y)
        draw = fit + (y - fit)[idx]
        draw -= draw.mean(axis=1, keepdims=True)
        xx[j] = x.T @ x
        xy[:, j, :] = draw @ x
        yy[:, j] = np.einsum("ij,ij->i", draw, draw)
    return xx, xy, yy, np.array([len(b) for b in blocks])


def simulate(moments, slopes):
    """Held-out deltas for y* = y0 + gamma_s PE, updating X'y and y'y exactly before refitting both models."""
    xx, xy, yy, n = moments
    cross = xy + slopes[..., None] * xx[:, :, 1]
    squares = yy + 2 * slopes * xy[:, :, 1] + slopes**2 * xx[:, 1, 1]
    return heldout_delta(xx, cross, squares, n)


def percentile(values, obs):
    """Empirical CDF and exact two-sided binomial interval for conditional Monte Carlo uncertainty."""
    count = int(np.sum(values <= obs))
    n = len(values)
    ci = binomtest(count, n).proportion_ci(confidence_level=.95, method="exact")
    q05, median, q95 = np.quantile(values, [.05, .5, .95])
    return dict(n_rep=n, count_le=count, percentile=100*count/n, mc_low=100*ci.low,
                mc_high=100*ci.high, q05=q05, median=median, q95=q95,
                below=obs < q05, above=obs > q95)


def analyze(cell):
    """Check observed and both no-PE baselines, then apply the four matched calibrations to each."""
    key, blocks, fits, obs, shifts, z, ref, previous = cell
    arrays = [b[:, 0] for b in blocks]
    check = pm._joint_minus_valence(blocks, arrays, np.empty((0, len(blocks))))[0]
    np.testing.assert_allclose(check, obs, atol=1e-8, rtol=0)
    meta = summarize_fits(fits)
    rows, draws = [], []
    for baseline, row in ref.iterrows():
        moments = null_moments(blocks, shifts, baseline)
        baseline_totals = heldout_delta(*moments)
        saved = previous.loc[previous.null == baseline].sort_values("replicate")
        np.testing.assert_array_equal(saved.replicate, np.arange(len(z)))
        np.testing.assert_allclose(baseline_totals, saved.total_delta, atol=1e-8, rtol=0)
        np.testing.assert_allclose(row.observed_total_delta, obs, atol=1e-8, rtol=0)
        pct = percentile(baseline_totals, obs)
        np.testing.assert_allclose(pct["percentile"], 100*row.observed_percentile, atol=1e-10)
        base = dict(**key, baseline=baseline, observed=obs, valence_only_pct=pct["percentile"],
                    baseline_max_error=np.max(abs(saved.total_delta - baseline_totals)),
                    sessions=len(fits), rho1_median=fits.rho1.median())
        for se, stats in meta.items():
            spread = np.sqrt(stats["tau2"]) * z
            for center, mu in (("fitted", stats["mean"]), ("zero", 0.)):
                delta = simulate(moments, mu + spread)
                if not np.isfinite(delta).all():
                    raise ValueError("Nonfinite simulated delta")
                rows.append(dict(**base, se=se, center=center, **stats, **percentile(delta, obs)))
                draws.append(pd.DataFrame(dict(**key, baseline=baseline, se=se, center=center,
                                               replicate=np.arange(len(z)), total_delta=delta)))
    return fits.assign(**key), pd.DataFrame(rows), pd.concat(draws, ignore_index=True)


def calibrate(trials: pd.DataFrame, settings: dict, method: str, folder) -> dict[str, pd.DataFrame]:
    """Session fits, calibration summaries and replicate draws against workflow 08 valence-only results.

    Each call starts independent streams for shifts and Gaussian slopes; matched variants share offsets
    and standard normals within a cohort and model.
    """
    results = [analyze(cell) for cell in cells(trials, settings, method, folder)]
    return {name: pd.concat(parts, ignore_index=True)
            for name, parts in zip(("sessions", "summary", "replicates"), zip(*results), strict=True)}
