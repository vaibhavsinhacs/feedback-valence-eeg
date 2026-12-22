"""Coefficient attribution with Q-learning trajectories.

Repeats the ``fbeeg.fidelity`` controlled simulation on the simulated trial sequences of the behavioral
recovery (valence X = z(1 - reward), generating PE Z, refitted PE Zhat), with and without progression.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd

from fbeeg import stats
from fbeeg.fidelity import coefficient_projection, normal_quantile_scores, simulate_attribution
from fbeeg.geometry import residualize

SUMMARY_COLUMNS = [
    "oracle_target_recovery", "refit_target_recovery", "oracle_target_detection", "refit_target_detection",
    "oracle_competing_detection", "refit_competing_detection", "oracle_target_hc3_detection", "refit_target_hc3_detection",
    "oracle_competing_hc3_detection", "refit_competing_hc3_detection",
    "oracle_target_spearman_recovery", "refit_target_spearman_recovery",
]


def sufficient_statistic_projection(fidelity: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Mappings [n, 4, 2] and noise loadings [n, 4, 3] of base [1, X] designs from sufficient statistics.

    With residual fractions u, v, b = rho u / v and k = sqrt(1 - rho^2) (rho clipped to [-1, 1]), the
    mapping rows (oracle valence, oracle PE, refit valence, refit PE) are [1, 0], [0, 1], [1, r - g b],
    [0, b]; the loadings on orthonormal X, U, E directions, scaled by 1/sqrt(n - 1), are
    [1, -r/u, 0], [0, 1/u, 0], [1, -g rho/v, -g k/v], [0, rho/v, k/v].
    """
    r, g, rho, u, v, n = [fidelity[c].to_numpy(float) for c in ["r", "g", "rho", "true_residual_fraction", "fitted_residual_fraction", "n_trials"]]
    rho = np.clip(rho, -1, 1)
    k = np.sqrt(np.maximum(1 - rho * rho, 0))
    scale = np.sqrt(n - 1)
    if min(u.min(), v.min()) <= 0:
        raise ValueError("Residual fractions must be positive.")
    loading = np.zeros((len(fidelity), 4, 3))
    loading[:, 0, 0] = 1
    loading[:, 0, 1] = -r / u
    loading[:, 1, 1] = 1 / u
    loading[:, 2, 0] = 1
    loading[:, 2, 1] = -g * rho / v
    loading[:, 2, 2] = -g * k / v
    loading[:, 3, 1] = rho / v
    loading[:, 3, 2] = k / v
    loading /= scale[:, None, None]
    mapping = np.zeros((len(fidelity), 4, 2))
    mapping[:, 0, 0] = 1
    mapping[:, 2, 0] = 1
    mapping[:, 1, 1] = 1
    mapping[:, 3, 1] = rho * u / v
    mapping[:, 2, 1] = r - g * mapping[:, 3, 1]
    return mapping, loading


def trajectory_design(valence: np.ndarray, true_pe: np.ndarray, refit_pe: np.ndarray, progression: bool) -> dict[str, Any]:
    """Coefficient projection and design diagnostics of one participant (``valence`` = 1 - reward).

    Oracle [base, z(Z)] and refit [base, z(Zhat)] with base [1, X] or [1, z(trial index), X].
    row_space_error is the largest row norm of the last two rows of pinv(D) D minus identity;
    min_raw_residual_sd is the population SD of the raw PEs residualized on base; PE_mapping and
    valence_mapping are the refit responses to a unit PE effect.
    """
    x = stats.zscore(valence)
    n = len(x)
    base = np.column_stack([np.ones(n), stats.zscore(np.arange(n)), x]) if progression else np.column_stack([np.ones(n), x])
    projection = coefficient_projection({"x": x, "base": base, "z": stats.zscore(true_pe), "zhat": stats.zscore(refit_pe)})
    a, h = projection["A"], projection["H"]
    target = np.eye(a.shape[1])[-2:]
    row_space_error = max(np.linalg.norm(target - (np.linalg.pinv(a) @ a)[-2:], axis=1).max(),
                          np.linalg.norm(target - (np.linalg.pinv(h) @ h)[-2:], axis=1).max())
    mapping = projection["mapping"]
    diagnostics = {
        "min_rank": int(min(np.linalg.matrix_rank(a), np.linalg.matrix_rank(h))),
        "n_columns": a.shape[1],
        "row_space_error": row_space_error,
        "max_condition": max(np.linalg.cond(a), np.linalg.cond(h)),
        "min_raw_residual_sd": min(np.std(residualize(true_pe, base)), np.std(residualize(refit_pe, base))),
        "PE_mapping": mapping[3, 1],
        "valence_mapping": mapping[2, 1],
    }
    return {**projection, "x": x, "diagnostics": diagnostics}


def trajectory_recovery(
    fidelity: pd.DataFrame,
    trajectories: Mapping[str, Mapping[str, np.ndarray]],
    settings: Mapping[str, Any],
) -> dict[str, pd.DataFrame]:
    """Design checks ('checks') and simulated recovery ('recovery') for the trajectories of one group.

    Participants are the group's ``fidelity`` rows in table order. Per base and participant i: design
    diagnostics; for [1, X], mapping and relative L L^T differences from the sufficient-statistics form;
    and direct least squares vs projection for Y = c_v X + c_pe z(Z) + E, E from
    ``default_rng(seed + check_seed_offset + i)``. Assignment i permutes the normal quantile covariate with
    ``default_rng(seed + assignment_seed_offset + i)`` and simulates with seed + simulation_seed_offset + i.
    Subsets are defined by residual PE support and condition number. Raises ValueError on rank deficiency
    or any tolerance breach.
    """
    spec = settings["trajectory"]
    check = settings["verification"]
    tolerance = spec["tolerances"]
    coefficients = np.asarray(check["coefficients"], dtype=float)
    draws = int(check["draws"])
    seed = int(settings["seed"])
    group = fidelity.loc[fidelity["group"].eq(spec["group"])].reset_index(drop=True)
    n_participants = len(group)
    reference_mapping, reference_loading = sufficient_statistic_projection(group)
    covariate = normal_quantile_scores(n_participants)
    checks, results = [], []
    for progression in (False, True):
        mappings, loadings, diagnostics = [], [], []
        for i, pid in enumerate(group["participant_id"]):
            t = trajectories[pid]
            design = trajectory_design(np.asarray(t["valence"], dtype=float), np.asarray(t["true_pe"], dtype=float), np.asarray(t["refit_pe"], dtype=float), progression)
            mapping, loading, x = design["mapping"], design["noise_loading"], design["x"]
            row = {"participant_id": pid, "progression": progression, **design["diagnostics"]}
            if not progression:
                row["max_mapping_error_vs_summary"] = np.max(np.abs(mapping - reference_mapping[i]))
                covariance = loading @ loading.T
                reference = reference_loading[i] @ reference_loading[i].T
                row["relative_covariance_error_vs_summary"] = np.linalg.norm(covariance - reference) / np.linalg.norm(covariance)
            noise = np.random.default_rng(seed + int(spec["check_seed_offset"]) + i).normal(size=(len(x), draws))
            y = coefficients[0] * x[:, None] + coefficients[1] * design["A"][:, -1][:, None] + noise
            direct = np.vstack([np.linalg.lstsq(design["A"], y, rcond=None)[0][-2:], np.linalg.lstsq(design["H"], y, rcond=None)[0][-2:]])
            projected = mapping @ np.repeat(coefficients[:, None], draws, axis=1) + loading @ (design["rotation"] @ noise)
            row["relative_direct_ols_error"] = np.max(np.abs(direct - projected)) / max(1.0, np.max(np.abs(direct)))
            if row["relative_direct_ols_error"] >= tolerance["direct_relative"]:
                raise ValueError(f"{pid}: projected coefficients differ from direct least squares.")
            diagnostics.append(row)
            mappings.append(mapping)
            loadings.append(loading)
        table = pd.DataFrame(diagnostics)
        if not (table["min_rank"] == table["n_columns"]).all():
            raise ValueError("Rank-deficient trajectory design.")
        if not (table["row_space_error"] <= tolerance["row_space"]).all():
            raise ValueError("Pseudoinverse rows do not reproduce the identity.")
        checks.extend(diagnostics)
        condition = table["max_condition"].to_numpy()
        subsets = {"all": np.ones(n_participants, bool), f"support_gt_{spec['support_threshold']:g}": table["min_raw_residual_sd"].to_numpy() > spec["support_threshold"]}
        subsets.update({f"condition_le_{c:g}": condition <= c for c in spec["condition_thresholds"]})
        for i in range(int(spec["assignments"])):
            assigned = np.random.default_rng(seed + int(spec["assignment_seed_offset"]) + i).permutation(covariate)
            results += simulate_attribution(np.array(mappings), np.array(loadings), assigned, {"assignment": i, "progression": progression},
                                            subsets, seed + int(spec["simulation_seed_offset"]) + i, settings)
    return {"checks": pd.DataFrame(checks), "recovery": pd.DataFrame(results)}


def recovery_summary(recovery: pd.DataFrame) -> pd.DataFrame:
    """Mean, minimum and maximum over assignments of recovery and detection rates per cell."""
    summary = recovery.groupby(["progression", "subset", "n", "mechanism", "noise_sd"])[SUMMARY_COLUMNS].agg(["mean", "min", "max"])
    summary.columns = ["_".join(c) for c in summary.columns]
    return summary.reset_index()


def design_recovery(fidelity, trials, settings, noise_sd):
    """Per-design correlation of generating and estimated PE slopes across draws, for each assignment.

    Uses the progression-adjusted designs and the same draws as workflow 07; also returns
    cross-participant mean recovery for verification.
    """
    from fbeeg.fidelity import attribution_draws

    spec = settings["trajectory"]
    seed = settings["seed"]
    group = fidelity.loc[fidelity.group == spec["group"], ["participant_id", "f", "rho"]].reset_index(drop=True)
    parts = {pid: part.sort_values("trial") for pid, part in trials.groupby("participant_id")}
    designs = [trajectory_design(*(parts[pid][name].to_numpy() for name in ("valence", "true_pe", "refit_pe")),
                                 progression=True) for pid in group.participant_id]
    mapping = np.stack([d["mapping"] for d in designs])
    loading = np.stack([d["noise_loading"] for d in designs])
    rows, checks = [], []
    for j in range(spec["assignments"]):
        assigned = np.random.default_rng(seed + spec["assignment_seed_offset"] + j).permutation(normal_quantile_scores(len(group)))
        latent, noise = attribution_draws(loading, assigned, seed + spec["simulation_seed_offset"] + j, settings)
        frame = group.assign(assignment=j)
        record = dict(assignment=j)
        for label, col in [("oracle", 1), ("refit", 3)]:
            slopes = mapping[:, col, 1, None] * latent + noise_sd * noise[:, col]
            frame[label] = stats.pearson_columns(latent.T, slopes.T)
            record[label + "_target_recovery"] = stats.pearson_columns(latent, slopes).mean()
        rows.append(frame.assign(difference=frame.refit - frame.oracle))
        checks.append(record)
    return pd.concat(rows, ignore_index=True), pd.DataFrame(checks)


def fidelity_associations(designs, spec):
    """Spearman associations with the within-design recovery difference, resampling whole participants."""
    from scipy.stats import rankdata

    frame = designs.sort_values(["participant_id", "method"])
    groups = frame.groupby("participant_id").method.apply(list)
    if any(methods != sorted(spec["procedures"]) for methods in groups):
        raise ValueError("Missing or duplicate trajectory designs")
    data = frame[["f", "rho", "difference"]].to_numpy()
    n, m = len(groups), len(spec["procedures"])
    rng = np.random.default_rng(spec["seed"])
    indices = rng.integers(0, n, (spec["replicates"], n))
    indices = np.vstack([np.arange(n), indices])
    results = []
    for start in range(0, len(indices), spec["batch"]):
        batch = data.reshape(n, m, 3)[indices[start:start + spec["batch"]]].reshape(-1, n*m, 3)
        ranks = rankdata(batch, axis=1)
        ranks -= ranks.mean(axis=1, keepdims=True)
        ranks /= np.linalg.norm(ranks, axis=1, keepdims=True)
        results.append((ranks[:, :, :2] * ranks[:, :, 2:]).sum(axis=1))
    values = np.vstack(results)
    if not np.isfinite(values).all():
        raise ValueError("Undefined fidelity association")
    lo, hi = np.quantile(values[1:], spec["interval"], axis=0)
    names = ["overall", "residual"]
    return (pd.DataFrame(dict(measure=names, spearman=values[0], lower=lo, upper=hi)),
            pd.DataFrame(values[1:], columns=names))
