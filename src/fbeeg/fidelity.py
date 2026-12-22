"""Residual PE fidelity and coefficient attribution in joint valence + PE models.

Analytical attribution mapping, plus a controlled simulation comparing the oracle
model [1, time, RT, X, Z] with the refit model [1, time, RT, X, Zhat] at the second level.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import stats as sps

from fbeeg import stats
from fbeeg.geometry import residualize

ESTIMATORS = ["oracle_target", "oracle_competing", "refit_target", "refit_competing"]
SUMMARY_KEYS = [
    "recovery", "recovery_mcse", "median_recovery", "detection", "positive_detection",
    "hc3_detection", "hc3_positive_detection", "symptom_slope", "rmse",
    "spearman_recovery", "median_spearman_recovery",
]
RECOVERY_KEYS = ("recovery", "recovery_mcse", "median_recovery", "rmse", "spearman_recovery", "median_spearman_recovery")
GRID_KEYS = ["grid", "r", "g", "rho", "trials_per_valence", "noise_sd", "mechanism"]


def overall_fidelity(r, g, rho):
    """Overall fidelity f = corr(Z, Zhat) from the residual fidelity rho.

    f = r g + sqrt((1 - r^2)(1 - g^2)) rho, with X valence, Z generating PE, Zhat fitted PE,
    r = corr(X, Z), g = corr(X, Zhat), rho = corr(Z_perp, Zhat_perp) after removing X and nuisance columns.
    """
    return r * g + np.sqrt((1 - r * r) * (1 - g * g)) * rho


def attribution_mapping(r, g, f, a=0.0, b=1.0):
    """Population coefficients (a_tilde, b_tilde) of Y = a X + b Z + e regressed on (X, Zhat).

    b_tilde = b (f - r g) / (1 - g^2); a_tilde = a + b (r - f g) / (1 - g^2) (normal equations; |g| < 1).
    """
    denominator = 1 - g * g
    return a + b * (r - f * g) / denominator, b * (f - r * g) / denominator


def residual_attribution_mapping(r, g, rho):
    """Relative coefficients (a_tilde, b_tilde) of a pure-PE generator (a = 0, b = 1) from residual fidelity.

    b_tilde = rho sqrt((1 - r^2) / (1 - g^2)); a_tilde = r - g b_tilde.
    """
    b_tilde = rho * np.sqrt((1 - r * r) / (1 - g * g))
    return r - g * b_tilde, b_tilde


def controlled_design(r: float, g: float, rho: float, trials_per_valence: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """One participant design with given r = corr(X, Z), g = corr(X, Zhat) and residual fidelity rho.

    n trials per valence. Draws, in order: valence permutation, RT, U, eta. With base = [1, time, RT, X]
    (standardized), U is N(0, 1) residualized on base and eta on [base, U];
    Z = z(r X + sqrt(1 - r^2) U), Zhat = z(g X + sqrt(1 - g^2)(rho U + sqrt(1 - rho^2) eta)).
    """
    n = 2 * trials_per_valence
    x = stats.zscore(rng.permutation(np.repeat([-1.0, 1.0], trials_per_valence)))
    time = stats.zscore(np.arange(n))
    rt = stats.zscore(rng.normal(size=n))
    base = np.column_stack([np.ones(n), time, rt, x])
    u = stats.zscore(residualize(rng.normal(size=n), base))
    eta = stats.zscore(residualize(rng.normal(size=n), np.column_stack([base, u])))
    z = stats.zscore(r * x + np.sqrt(1 - r * r) * u)
    zhat = stats.zscore(g * x + np.sqrt(1 - g * g) * (rho * u + np.sqrt(1 - rho * rho) * eta))
    return {"x": x, "base": base, "z": z, "zhat": zhat}


def coefficient_projection(design: Mapping[str, np.ndarray], *, compress: bool = True) -> dict[str, np.ndarray]:
    """Exact coefficient responses of the oracle model A = [base, Z] and refit model H = [base, Zhat].

    W stacks the last two rows of pinv(A) and pinv(H) (oracle valence, oracle PE, refit valence,
    refit PE); mapping = [W X, W Z] is the response to unit valence and PE effects. Fixed trial
    counts use W directly; for unequal lengths, with reduced SVD W = U S V^T, the noise loading
    L = W V^T maps independent N(0, 1) draws to coefficient noise with covariance W W^T.
    """
    a = np.column_stack([design["base"], design["z"]])
    h = np.column_stack([design["base"], design["zhat"]])
    weights = np.vstack([np.linalg.pinv(a)[-2:], np.linalg.pinv(h)[-2:]])
    mapping = np.column_stack([weights @ design["x"], weights @ design["z"]])
    if not compress:
        return {"A": a, "H": h, "weights": weights, "mapping": mapping}
    _, _, v = np.linalg.svd(weights, full_matrices=False)
    return {"A": a, "H": h, "weights": weights, "mapping": mapping, "rotation": v, "noise_loading": weights @ v.T}


def controlled_attribution_designs(
    r: float,
    g: float,
    trials_per_valence: int,
    rho: float,
    participants: int,
    seed: int,
    verification_seed: int,
    verification: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray, float]:
    """Mappings and trial weights for controlled designs, with numerical verification.

    Designs come from one ``default_rng(seed)`` in participant order. Checks per participant i:
    projection vs direct least squares on Y = c_v X + c_pe Z + E, E ~ N(0, 1) from
    ``default_rng(verification_seed + i)``; pseudoinverse rows vs identity; oracle vs refit rows
    when r = g and rho = 1. The analytical error is the largest deviation of corr(Z, Zhat),
    corr(X, Zhat), corr(X, Z), the residual correlation and the refit PE and valence responses
    from their analytical values. Raises ValueError on rank deficiency or any tolerance breach.

    Returns (mapping [participants, 4, 2], trial weights [participants, 4, trials], max analytical error).
    """
    rng = np.random.default_rng(seed)
    tolerance = verification["tolerances"]
    coefficients = np.asarray(verification["coefficients"], dtype=float)
    a_tilde, b_tilde = residual_attribution_mapping(r, g, rho)
    mappings, loadings, errors = [], [], []
    for i in range(participants):
        design = controlled_design(r, g, rho, trials_per_valence, rng)
        p = coefficient_projection(design, compress=False)
        n_columns = p["A"].shape[1]
        if np.linalg.matrix_rank(p["A"]) != n_columns or np.linalg.matrix_rank(p["H"]) != n_columns:
            raise ValueError(f"Rank-deficient controlled design (r={r}, g={g}, rho={rho}, participant {i}).")
        noise = np.random.default_rng(verification_seed + i).normal(size=(len(design["x"]), int(verification["draws"])))
        y = coefficients[0] * design["x"][:, None] + coefficients[1] * design["z"][:, None] + noise
        direct = np.vstack([np.linalg.lstsq(p["A"], y, rcond=None)[0][-2:], np.linalg.lstsq(p["H"], y, rcond=None)[0][-2:]])
        projected = p["mapping"] @ np.repeat(coefficients[:, None], int(verification["draws"]), axis=1) + p["weights"] @ noise
        if np.max(np.abs(direct - projected)) >= tolerance["projection"]:
            raise ValueError("Projected coefficients differ from direct least squares.")
        identity = np.eye(n_columns)[-2:]
        if max(np.linalg.norm((np.linalg.pinv(p["A"]) @ p["A"])[-2:] - identity), np.linalg.norm((np.linalg.pinv(p["H"]) @ p["H"])[-2:] - identity)) >= tolerance["pseudoinverse"]:
            raise ValueError("Pseudoinverse rows do not reproduce the identity.")
        if r == g and rho == 1:
            m, loading = p["mapping"], p["weights"]
            if not (np.max(np.abs(m[:2] - m[2:])) < tolerance["equal_models"] and np.max(np.abs(loading[:2] - loading[2:])) < tolerance["equal_models"]):
                raise ValueError("Oracle and refit models differ although the fitted PE equals the generating PE.")
        x, z, zhat, base = design["x"], design["z"], design["zhat"], design["base"]
        errors.append(
            max(
                abs(np.corrcoef(z, zhat)[0, 1] - overall_fidelity(r, g, rho)),
                abs(np.corrcoef(x, zhat)[0, 1] - g),
                abs(np.corrcoef(x, z)[0, 1] - r),
                abs(np.corrcoef(residualize(z, base), residualize(zhat, base))[0, 1] - rho),
                abs(p["mapping"][3, 1] - b_tilde),
                abs(p["mapping"][2, 1] - a_tilde),
            )
        )
        mappings.append(p["mapping"])
        loadings.append(p["weights"])
    if max(errors) >= tolerance["mapping"]:
        raise ValueError(f"Analytical mapping error {max(errors):.3g} exceeds tolerance.")
    return np.array(mappings), np.array(loadings), max(errors)


def normal_quantile_scores(n: int) -> np.ndarray:
    """Simulated participant covariate: standardized normal quantiles z(Phi^-1((i + 0.5) / n))."""
    return stats.zscore(sps.norm.ppf((np.arange(n) + 0.5) / n))


def second_level_summary(covariate: np.ndarray, coefficients: np.ndarray, latent: np.ndarray, critical_t: float) -> dict[str, float]:
    """Recovery and covariate-detection summaries over replicates (columns).

    Per replicate: centred OLS slope beta, SE sqrt(SSE / (n - 2) / Sxx), HC3 SE
    sqrt(sum((x_c / Sxx * e / (1 - h))^2)) with h = 1/n + x_c^2 / Sxx; detection = |beta / SE| > critical_t
    (strict). Recovery is the Pearson correlation with the latent effects; Spearman recovery uses
    average ranks. Returns replicate means (recovery with Monte Carlo SE SD / sqrt(B), detection,
    positive detection with beta > 0, HC3 counterparts, slope, RMSE vs latent) and medians.
    """
    replicates = coefficients.shape[1]
    yc = coefficients - coefficients.mean(0)
    xc = covariate - covariate.mean()
    lc = latent - latent.mean(0)
    beta = xc @ yc / (xc @ xc)
    error = yc - xc[:, None] * beta
    se = np.sqrt(np.sum(error**2, 0) / (len(covariate) - 2) / (xc @ xc))
    detected = np.abs(beta / se) > critical_t
    recovery = np.sum(lc * yc, 0) / np.sqrt(np.sum(lc**2, 0) * np.sum(yc**2, 0))
    leverage = 1 / len(covariate) + xc**2 / (xc @ xc)
    hc3 = np.sqrt(np.sum((xc[:, None] / (xc @ xc) * error / (1 - leverage[:, None])) ** 2, 0))
    detected_hc3 = np.abs(beta / hc3) > critical_t
    rank_latent = sps.rankdata(latent, axis=0)
    rank_coefficients = sps.rankdata(coefficients, axis=0)
    rank_latent -= rank_latent.mean(0)
    rank_coefficients -= rank_coefficients.mean(0)
    spearman = np.sum(rank_latent * rank_coefficients, 0) / np.sqrt(np.sum(rank_latent**2, 0) * np.sum(rank_coefficients**2, 0))
    return {
        "recovery": recovery.mean(),
        "recovery_mcse": recovery.std(ddof=1) / np.sqrt(replicates),
        "median_recovery": np.median(recovery),
        "detection": detected.mean(),
        "positive_detection": (detected & (beta > 0)).mean(),
        "hc3_detection": detected_hc3.mean(),
        "hc3_positive_detection": (detected_hc3 & (beta > 0)).mean(),
        "symptom_slope": beta.mean(),
        "rmse": np.sqrt(np.mean((coefficients - latent) ** 2)),
        "spearman_recovery": spearman.mean(),
        "median_spearman_recovery": np.median(spearman),
    }


def attribution_draws(noise_loading, covariate, seed, settings):
    """Generate participant slopes and correlated coefficient noise shared across estimators."""
    replicates = int(settings["replicates"])
    rng = np.random.default_rng(seed)
    n = len(covariate)
    latent = settings["base_effect"] + settings["symptom_slope"] * covariate[:, None] + settings["heterogeneity_sd"] * rng.normal(size=(n, replicates))
    noise = np.einsum("nij,njk->nik", noise_loading, rng.normal(size=(n, noise_loading.shape[2], replicates)))
    return latent, noise


def simulate_attribution(
    mapping: np.ndarray,
    noise_loading: np.ndarray,
    covariate: np.ndarray,
    tags: Mapping[str, Any],
    subsets: Mapping[str, np.ndarray],
    seed: int,
    settings: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Simulated participant coefficients and their second-level summaries.

    ``default_rng(seed)`` draws latent effects theta = base + slope * covariate + sd * N(0, 1)
    (participants, B), then trial noise N(0, 1) (participants, k, B) projected by the noise loadings.
    Coefficients = sigma * noise + mapping[:, :, target] * theta (noise only for null). For signed_pe
    the PE coefficients are targets and valence coefficients competitors; the reverse for valence.

    Recovery is NaN for competing estimators and the null generator. Pass flags (non-null only):
    target recovery and detection >= criteria and competing detection <= criterion, using
    conventional ('pass'), positive-direction target ('directional_pass') or HC3 ('hc3_pass') detection.
    """
    criteria = settings["criteria"]
    latent, noise = attribution_draws(noise_loading, covariate, seed, settings)
    rows = []
    for mechanism in settings["mechanisms"]:
        target = 1 if mechanism == "signed_pe" else 0
        for noise_sd in settings["noise_levels"]:
            outcome = noise_sd * noise + (mapping[:, :, target, None] * latent[:, None, :] if mechanism != "null" else 0)
            for subset, keep in subsets.items():
                n_keep = int(keep.sum())
                row = dict(**tags, mechanism=mechanism, noise_sd=noise_sd, subset=subset, n=n_keep)
                critical_t = sps.t.ppf(1 - settings["detection_alpha"] / 2, n_keep - 2)
                for name, column in zip(ESTIMATORS, [target, 1 - target, 2 + target, 3 - target]):
                    summary = second_level_summary(covariate[keep], outcome[keep, column], latent[keep], critical_t)
                    if mechanism == "null" or name.endswith("competing"):
                        for key in RECOVERY_KEYS:
                            summary[key] = np.nan
                    row.update({f"{name}_{key}": value for key, value in summary.items()})
                for estimator in ("oracle", "refit"):
                    recovered = mechanism != "null" and row[f"{estimator}_target_recovery"] >= criteria["recovery"]
                    row[f"{estimator}_pass"] = bool(recovered and row[f"{estimator}_target_detection"] >= criteria["target_detection"]
                                                    and row[f"{estimator}_competing_detection"] <= criteria["competing_detection"])
                    row[f"{estimator}_directional_pass"] = bool(recovered and row[f"{estimator}_target_positive_detection"] >= criteria["target_detection"]
                                                                and row[f"{estimator}_competing_detection"] <= criteria["competing_detection"])
                    row[f"{estimator}_hc3_pass"] = bool(recovered and row[f"{estimator}_target_hc3_detection"] >= criteria["target_detection"]
                                                        and row[f"{estimator}_competing_hc3_detection"] <= criteria["competing_detection"])
                rows.append(row)
    return rows


def controlled_grid(settings: Mapping[str, Any]) -> tuple[pd.DataFrame, list[float]]:
    """Controlled simulation grid; returns (grid table, maximum analytical error per (r, g) pair).

    Pair i and count index j use design seed s = seed + design_offset + 10 i + j (same draws for
    every rho) and verification seeds s + verification offset + participant; every cell uses the
    simulation seed ``seed`` (common random numbers). Rows sorted by GRID_KEYS.
    """
    seed = int(settings["seed"])
    participants = int(settings["participants"])
    covariate = normal_quantile_scores(participants)
    subsets = {"all": np.ones(participants, bool)}
    rows, pair_errors = [], []
    for i, (r, g) in enumerate(settings["pairs"]):
        errors = []
        for j, count in enumerate(settings["trials_per_valence"]):
            for rho in settings["residual_fidelity"]:
                design_seed = seed + settings["design_seed_offset"] + 10 * i + j
                mapping, loading, error = controlled_attribution_designs(
                    r, g, count, rho, participants, design_seed, design_seed + settings["verification"]["seed_offset"], settings["verification"],
                )
                errors.append(error)
                tags = dict(r=r, g=g, rho=rho, f=overall_fidelity(r, g, rho), trials_per_valence=count, grid="equal" if r == g else "unequal")
                rows += simulate_attribution(mapping, loading, covariate, tags, subsets, seed, settings)
        pair_errors.append(max(errors))
    grid = pd.DataFrame(rows).sort_values(GRID_KEYS).reset_index(drop=True)
    return grid, pair_errors


def stable_boundaries(grid: pd.DataFrame, counts: Sequence[int], methods: Sequence[str]) -> pd.DataFrame:
    """Smallest tested count from which a pass criterion holds at every larger tested count.

    Non-null cells grouped by (grid, r, g, rho, noise SD, mechanism); NaN if it fails at the largest count.
    """
    rows = []
    keys = ["grid", "r", "g", "rho", "noise_sd", "mechanism"]
    for key, cells in grid.loc[grid["mechanism"] != "null"].groupby(keys):
        cells = cells.sort_values("trials_per_valence")
        if list(cells["trials_per_valence"]) != list(counts):
            raise ValueError(f"Cell {key} does not contain the tested counts.")
        row = dict(zip(keys, key))
        for method in methods:
            good = cells[method].to_numpy(bool)
            stable = np.logical_and.accumulate(good[::-1])[::-1]
            row[f"{method}_stable_min"] = cells["trials_per_valence"].to_numpy()[stable].min() if stable.any() else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def mapping_comparison(grid: pd.DataFrame) -> pd.DataFrame:
    """Predicted (``residual_attribution_mapping``) vs simulated coefficient ratios for the pure-PE generator.

    obs_pe and obs_valence are the mean refit target and competing slopes over the mean oracle target slope.
    """
    pe = grid.loc[grid["mechanism"] == "signed_pe"].copy()
    pe["pred_pe"] = pe["rho"] * np.sqrt((1 - pe["r"] ** 2) / (1 - pe["g"] ** 2))
    pe["pred_valence"] = pe["r"] - pe["g"] * pe["pred_pe"]
    pe["obs_pe"] = pe["refit_target_symptom_slope"] / pe["oracle_target_symptom_slope"]
    pe["obs_valence"] = pe["refit_competing_symptom_slope"] / pe["oracle_target_symptom_slope"]
    return pe[["grid", "r", "g", "rho", "f", "trials_per_valence", "noise_sd", "pred_pe", "pred_valence", "obs_pe", "obs_valence"]]


def check_grid(grid: pd.DataFrame, criteria: Mapping[str, float], tolerances: Mapping[str, float]) -> None:
    """Check grid consistency; raise ValueError on failure.

    Unique cells; f matches its definition (``tolerances['fidelity_column']``); pass flags match their
    definitions; at r = g, rho = 1, oracle and refit detection are identical and recovery agrees within
    ``tolerances['perfect_fidelity_recovery']``.
    """
    if grid.duplicated(["r", "g", "rho", "trials_per_valence", "noise_sd", "mechanism"]).any():
        raise ValueError("Duplicated grid cells.")
    if np.max(np.abs(grid["f"] - overall_fidelity(grid["r"], grid["g"], grid["rho"]))) >= tolerances["fidelity_column"]:
        raise ValueError("Overall fidelity column inconsistent with r, g and rho.")
    for estimator in ("oracle", "refit"):
        for column, target, competing in [("pass", "detection", "detection"), ("hc3_pass", "hc3_detection", "hc3_detection"), ("directional_pass", "positive_detection", "detection")]:
            expected = ((grid["mechanism"] != "null") & (grid[f"{estimator}_target_recovery"] >= criteria["recovery"])
                        & (grid[f"{estimator}_target_{target}"] >= criteria["target_detection"]) & (grid[f"{estimator}_competing_{competing}"] <= criteria["competing_detection"]))
            if not (expected == grid[f"{estimator}_{column}"]).all():
                raise ValueError(f"{estimator}_{column} inconsistent with its definition.")
    perfect = grid.loc[(grid["r"] == grid["g"]) & (grid["rho"] == 1)]
    if np.max(np.abs(perfect["oracle_target_detection"] - perfect["refit_target_detection"])) != 0:
        raise ValueError("Oracle and refit detection differ at perfect fidelity.")
    if np.nanmax(np.abs(perfect["oracle_target_recovery"] - perfect["refit_target_recovery"])) >= tolerances["perfect_fidelity_recovery"]:
        raise ValueError("Oracle and refit recovery differ at perfect fidelity.")


def statsmodels_agreement(seed: int, n: int, replicates: int, critical_t: float, settings: Mapping[str, Any]) -> dict[str, float]:
    """Absolute differences between ``second_level_summary`` and statsmodels OLS / HC3 detection rates.

    Heteroskedastic case from ``default_rng(seed)``: x ~ N(0, 1), theta = base + slope x + sd N(0, 1),
    y = theta + N(0, 1) exp(x / 2); statsmodels detection is p < alpha from ``OLS(...).fit()`` and
    ``get_robustcov_results(cov_type='HC3', use_t=True)``.
    """
    import statsmodels.api as sm

    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    truth = settings["base_effect"] + settings["symptom_slope"] * x[:, None] + rng.normal(size=(n, replicates)) * settings["heterogeneity_sd"]
    y = truth + rng.normal(size=(n, replicates)) * np.exp(x[:, None] / 2)
    summary = second_level_summary(x, y, truth, critical_t)
    fits = [sm.OLS(y[:, j], sm.add_constant(x)).fit() for j in range(replicates)]
    p = np.array([fit.pvalues[1] for fit in fits])
    p_hc3 = np.array([fit.get_robustcov_results(cov_type="HC3", use_t=True).pvalues[1] for fit in fits])
    alpha = settings["detection_alpha"]
    return {"detection_difference": abs(summary["detection"] - (p < alpha).mean()), "hc3_detection_difference": abs(summary["hc3_detection"] - (p_hc3 < alpha).mean())}


def run_residual_fidelity(settings: Mapping[str, Any]) -> dict[str, Any]:
    """Controlled grid, stable boundaries, mapping comparison and verification (``fidelity`` config section)."""
    grid, pair_errors = controlled_grid(settings)
    return summarize_grid(grid, pair_errors, settings)


def summarize_grid(grid, pair_errors, settings):
    """Validate cells, derive stable boundaries and compare simulated and analytical mappings."""
    check_grid(grid, settings["criteria"], settings["verification"]["tolerances"])
    boundaries = stable_boundaries(grid, settings["trials_per_valence"], ["refit_pass", "refit_hc3_pass", "refit_directional_pass"])
    mapping = mapping_comparison(grid)
    null = grid.loc[grid["mechanism"] == "null"]
    null_columns = [f"{e}_{c}_{d}" for d in ("detection", "hc3_detection") for c in ("target", "competing") for e in ("oracle", "refit")]
    library = settings["library_check"]
    agreement = statsmodels_agreement(int(library["seed"]), int(library["participants"]), int(settings["replicates"]),
                                      sps.t.ppf(1 - settings["detection_alpha"] / 2, int(library["participants"]) - 2), settings)
    verification = {
        "cells": len(grid),
        "controlled_designs": len(settings["pairs"]) * len(settings["trials_per_valence"]) * len(settings["residual_fidelity"]) * int(settings["participants"]),
        "controlled_max_mapping_error": max(pair_errors),
        "null_detection_range": [float(null[null_columns].min().min()), float(null[null_columns].max().max())],
        "statsmodels_max_detection_difference": max(agreement.values()),
        "mapping_rmse_pe": float(np.sqrt(np.mean((mapping["obs_pe"] - mapping["pred_pe"]) ** 2))),
        "mapping_rmse_valence": float(np.sqrt(np.mean((mapping["obs_valence"] - mapping["pred_valence"]) ** 2))),
    }
    return {"grid": grid, "boundaries": boundaries, "mapping": mapping, "verification": verification}
