"""Exact-design recovery of participant neural coefficients (ds003474).

Simulates EEG outcomes on the observed trial designs, with participant effects whose mean depends on
the STAI score, and records recovery, test-retest reliability, covariate detection and BIC model selection.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats
from scipy.stats import rankdata

from fbeeg import geometry, stats

MECHANISM_COLUMNS = {
    "valence": "valence_z",
    "signed_pe": "signed_pe_z",
    "unsigned_surprise": "unsigned_surprise_z",
    "within_loss_magnitude": "within_loss_magnitude_z",
}


def fixed_count_designs(
    trials: pd.DataFrame,
    rng: np.random.Generator,
    valence_column: str,
    order_column: str,
    cohorts: Mapping[str, Mapping[str, Any]],
    draws: int,
) -> list[tuple[pd.DataFrame, dict[str, Any]]]:
    """The exact design (all trials) followed by designs with a fixed number of trials per valence.

    For each cohort (participants with >= ``minimum_per_valence`` trials of each valence), count n and
    draw, ``rng`` advances in this order: per sorted participant and sorted valence,
    ``rng.choice(row labels, n, replace=False)``; rows are then sorted by participant and ``order_column``.
    Returns (trials, metadata) pairs with design_family, count_per_valence, cohort and design_draw.
    """
    designs = [(trials.copy(), {"design_family": "exact", "count_per_valence": "all", "cohort": "all", "design_draw": 0})]
    counts = trials.groupby(["participant_id", valence_column]).size().unstack(fill_value=0)
    counts["minimum_valence_count"] = counts.min(axis=1)
    for cohort, rule in cohorts.items():
        participants = sorted(counts.index[counts["minimum_valence_count"] >= rule["minimum_per_valence"]].tolist())
        cohort_trials = trials.loc[trials["participant_id"].isin(participants)].copy()
        for count in rule["counts"]:
            for draw in range(int(draws)):
                sampled = []
                for _, part in cohort_trials.groupby("participant_id", sort=True):
                    for _, valence_part in part.groupby(valence_column, sort=True):
                        selected = rng.choice(valence_part.index.to_numpy(), size=count, replace=False)
                        sampled.append(valence_part.loc[selected])
                frame = pd.concat(sampled, ignore_index=True).sort_values(["participant_id", order_column])
                designs.append(
                    (frame.reset_index(drop=True), {"design_family": "fixed_count", "count_per_valence": count, "cohort": cohort, "design_draw": draw})
                )
    return designs


def build_exact_design(
    trials: pd.DataFrame,
    models: Sequence[str],
    estimators: Mapping[str, Sequence[str]],
    estimability_tolerance: float,
    vif_floor: float,
    minimum_participants: int,
) -> dict[str, Any]:
    """Participant estimator weights and pooled model matrices for one trial design.

    Estimator (model, coefficient) has the minimum-norm least-squares weight w of that coefficient in
    ``geometry.design_matrix(part, model)``, so the estimate is w'y. Pooled BIC models use
    X = [1, participant indicators (first dropped), rt_z, progression_z, model predictors].
    """
    parts, slices, participants, symptom = [], [], [], []
    weights: dict[str, list[np.ndarray]] = {e: [] for e in estimators}
    diagnostics: dict[str, list[dict[str, Any]]] = {e: [] for e in estimators}
    start = 0
    for participant, part in trials.groupby("participant_id", sort=True):
        part = part.reset_index(drop=True)
        stop = start + len(part)
        slices.append(slice(start, stop))
        participants.append(str(participant))
        symptom.append(float(part["symptom_z"].iloc[0]))
        parts.append(part)
        matrices = {}
        for estimator, (model, coefficient) in estimators.items():
            if model not in matrices:
                matrices[model] = geometry.design_matrix(part, model)
            x, names = matrices[model]
            weight, diagnostic = geometry.coefficient_weight(x, names.index(coefficient), estimability_tolerance)
            weights[estimator].append(weight)
            diagnostics[estimator].append({"participant_id": str(participant), **diagnostic})
        start = stop
    ordered = pd.concat(parts, ignore_index=True)
    if len(participants) < minimum_participants:
        raise ValueError("Too few participants for the design.")

    codes = pd.Categorical(ordered["participant_id"], categories=participants, ordered=True).codes
    indicators = pd.get_dummies(codes, drop_first=True, dtype=float).to_numpy(dtype=float)
    base = np.column_stack([np.ones(len(ordered)), indicators, ordered["rt_z"].to_numpy(dtype=float), ordered["progression_z"].to_numpy(dtype=float)])
    pooled_models: dict[str, tuple[np.ndarray, np.ndarray, int]] = {}
    pooled_diagnostics: dict[str, dict[str, Any]] = {}
    for model in models:
        columns = geometry.MODEL_COLUMNS[model]
        x = base if not columns else np.column_stack([base, *[ordered[c].to_numpy(dtype=float) for c in columns]])
        rank = int(np.linalg.matrix_rank(x))
        pooled_models[model] = (x, np.linalg.pinv(x), rank)
        pooled_diagnostics[model] = {
            "rank": rank,
            "n_columns": int(x.shape[1]),
            "rank_deficient": bool(rank < x.shape[1]),
            "condition_number": float(np.linalg.cond(x)),
        }

    estimability = {}
    for estimator, rows in diagnostics.items():
        estimable = np.asarray([bool(r["target_estimable"]) for r in rows], dtype=bool)
        deficient = np.asarray([bool(r["rank_deficient"]) for r in rows], dtype=bool)
        estimability[estimator] = {
            "participant_estimable_fraction": float(estimable.mean()),
            "participant_rank_deficient_fraction": float(deficient.mean()),
            "maximum_estimability_residual": float(np.asarray([r["estimability_residual"] for r in rows], dtype=float).max()),
            "rank_deficient_participant_count": int(deficient.sum()),
            "nonestimable_participant_count": int((~estimable).sum()),
        }
    pooled = geometry.pooled_predictor_geometry(ordered["valence_z"].to_numpy(dtype=float), ordered["signed_pe_z"].to_numpy(dtype=float), vif_floor)
    return {
        "trials": ordered,
        "participants": participants,
        "participant_slices": slices,
        "symptom": np.asarray(symptom, dtype=float),
        "estimator_weights": weights,
        "estimator_diagnostics": diagnostics,
        "estimability": estimability,
        "pooled_models": pooled_models,
        "pooled_model_diagnostics": pooled_diagnostics,
        **pooled,
        "n_participants": len(participants),
        "n_trials": len(ordered),
    }


def mechanism_signal(trials: pd.DataFrame, latent: np.ndarray, mechanism: str, mixed_weights: Sequence[float]) -> np.ndarray:
    """Noise-free outcome b_i * m_it for every trial and replicate.

    ``latent`` is (participants, replicates) in sorted participant order. m_it is the mechanism's
    regressor (``MECHANISM_COLUMNS``), w_v * valence_z + w_pe * signed_pe_z for the mixture, zero for null.
    """
    codes = pd.Categorical(trials["participant_id"], categories=sorted(trials["participant_id"].unique()), ordered=True).codes
    rows = latent[codes, :]
    if mechanism == "null":
        return np.zeros((len(trials), latent.shape[1]), dtype=float)
    if mechanism in MECHANISM_COLUMNS:
        return rows * trials[MECHANISM_COLUMNS[mechanism]].to_numpy(dtype=float)[:, None]
    if mechanism == "mixed_valence_signed_pe":
        valence = trials["valence_z"].to_numpy(dtype=float)[:, None]
        pe = trials["signed_pe_z"].to_numpy(dtype=float)[:, None]
        return rows * (mixed_weights[0] * valence + mixed_weights[1] * pe)
    raise ValueError(f"Unknown mechanism: {mechanism}")


def standardize_within_participant(values: np.ndarray, slices: Sequence[slice]) -> np.ndarray:
    """Standardize each column within each participant's rows (``stats.zscore_columns``)."""
    result = np.asarray(values, dtype=float).copy()
    for part in slices:
        result[part, :] = stats.zscore_columns(result[part, :])
    return result


def participant_coefficients(design: Mapping[str, Any], outcomes: np.ndarray) -> dict[str, np.ndarray]:
    """Estimates w_e,i' y_i, as (participants, replicates) arrays keyed by estimator e."""
    return {
        estimator: np.vstack([w @ outcomes[part, :] for w, part in zip(weights, design["participant_slices"])])
        for estimator, weights in design["estimator_weights"].items()
    }


def select_model_bic(design: Mapping[str, Any], outcomes: np.ndarray, models: Sequence[str], bic_floor: float) -> np.ndarray:
    """Index into ``models`` of the lowest-BIC pooled model per outcome column (ties to the earlier model).

    BIC = n log(max(SSE / n, ``bic_floor``)) + k log(n); n trials, k = rank of the pooled design.
    """
    n = outcomes.shape[0]
    rows = []
    for model in models:
        x, pseudoinverse, k = design["pooled_models"][model]
        residual = outcomes - x @ (pseudoinverse @ outcomes)
        sse = np.sum(residual**2, axis=0)
        rows.append(n * np.log(np.maximum(sse / n, bic_floor)) + k * np.log(n))
    return np.argmin(np.vstack(rows), axis=0)


def symptom_slope_tests(covariate: np.ndarray, estimates: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """OLS slope of each estimate column on the covariate, with SE and two-sided p.

    SE = sqrt(SSE / (n - 2) [(X'X)^-1]_11) for X = [1, covariate]; t = b / SE (0 where SE = 0).
    """
    x = np.asarray(covariate, dtype=float)
    y = np.asarray(estimates, dtype=float)
    if y.ndim == 1:
        y = y[:, None]
    design = np.column_stack([np.ones(len(x)), x])
    bread = np.linalg.inv(design.T @ design)
    beta = bread @ (design.T @ y)
    residual = y - design @ beta
    df = len(x) - design.shape[1]
    sigma2 = np.sum(residual**2, axis=0) / df
    se = np.sqrt(np.maximum(sigma2 * bread[1, 1], 0.0))
    slopes = beta[1, :]
    t_stat = np.divide(slopes, se, out=np.zeros_like(slopes), where=se > 0)
    return slopes, se, 2.0 * scipy_stats.t.sf(np.abs(t_stat), df=df)


def simulate_exact_design(
    design: Mapping[str, Any],
    mechanism: str,
    noise_sd: float,
    replicates: int,
    rng: np.random.Generator,
    settings: Mapping[str, Any],
    *, return_outcome: bool = False,
) -> dict[str, Any]:
    """Simulate one mechanism at one noise level on a design and summarize every estimator.

    b_ir = b0 + s S_i + h u_ir (null: h u_ir); y_itr = z_i(b_ir m_it + noise_sd e_itr), z_i standardizing
    within participant. Draws, in order: latent effects (twice for null, first unused), then two noise
    arrays; the first gives estimates, BIC selection and covariate tests (recovery is Pearson, with
    Spearman columns), the second Spearman-Brown test-retest reliability.

    Returns 'rows' (per estimator), 'selection', 'latent', first-draw 'estimates', 'selected' and
    'signal_rms' per draw, 'outcome' with return_outcome, and for signed PE the first-draw
    'response_sd' per participant and replicate.
    """
    symptom = design["symptom"]
    n_participants = len(symptom)
    heterogeneity = settings["heterogeneity_sd"]
    latent = settings["base_effect"] + settings["symptom_slope"] * symptom[:, None] + heterogeneity * rng.normal(size=(n_participants, replicates))
    if mechanism == "null":
        latent = heterogeneity * rng.normal(size=(n_participants, replicates))
    signal = mechanism_signal(design["trials"], latent, mechanism, settings["mixed_weights"])
    noise_1 = noise_sd * rng.normal(size=signal.shape)
    noise_2 = noise_sd * rng.normal(size=signal.shape)
    response = signal + noise_1
    y1 = standardize_within_participant(response, design["participant_slices"])
    y2 = standardize_within_participant(signal + noise_2, design["participant_slices"])
    estimates_1 = participant_coefficients(design, y1)
    estimates_2 = participant_coefficients(design, y2)

    models = list(settings["models"])
    selected = select_model_bic(design, y1, models, settings["bic_floor"])
    selection_counts = Counter(models[int(i)] for i in selected)
    true_model = settings["true_model"][mechanism]
    correct_rate = selection_counts.get(true_model, 0) / replicates

    rows = []
    for estimator in design["estimator_weights"]:
        estimate_1 = estimates_1[estimator]
        recovery = stats.pearson_columns(latent, estimate_1)
        rank_recovery = stats.pearson_columns(rankdata(latent, axis=0), rankdata(estimate_1, axis=0))
        reliability = stats.spearman_brown(stats.pearson_columns(estimate_1, estimates_2[estimator]), settings["spearman_brown_tolerance"])
        slope, _, p_value = symptom_slope_tests(symptom, estimate_1)
        detection = p_value < settings["detection_alpha"]
        expected_positive = mechanism != "null" and estimator != "null"
        # For the null cases every finite slope counts.
        sign_correct = slope > 0 if expected_positive else np.abs(slope) < np.inf
        estimability = design["estimability"][estimator]
        true_diagnostics = design["pooled_model_diagnostics"][true_model]
        rows.append(
            {
                "mechanism": mechanism,
                "estimator_id": estimator,
                "noise_sd": noise_sd,
                "true_model": true_model,
                "is_primary_estimator": estimator == settings["primary_estimator"][mechanism],
                "recovery_mean": float(np.nanmean(recovery)),
                "recovery_median": float(np.nanmedian(recovery)),
                "recovery_q025": float(np.nanquantile(recovery, 0.025)),
                "recovery_q975": float(np.nanquantile(recovery, 0.975)),
                "reliability_median": float(np.nanmedian(reliability)),
                "reliability_q025": float(np.nanquantile(reliability, 0.025)),
                "reliability_q975": float(np.nanquantile(reliability, 0.975)),
                "symptom_slope_mean": float(np.mean(slope)),
                "symptom_detection_rate": float(np.mean(detection)),
                "positive_slope_rate": float(np.mean(sign_correct)),
                "correct_model_selection_rate": float(correct_rate),
                "participant_estimable_fraction": estimability["participant_estimable_fraction"],
                "participant_rank_deficient_fraction": estimability["participant_rank_deficient_fraction"],
                "nonestimable_participant_count": estimability["nonestimable_participant_count"],
                "global_true_model_rank": int(true_diagnostics["rank"]),
                "global_true_model_columns": int(true_diagnostics["n_columns"]),
                "global_true_model_rank_deficient": bool(true_diagnostics["rank_deficient"]),
            }
        )
        rows[-1].update({"spearman_recovery_mean": float(np.nanmean(rank_recovery)), "spearman_recovery_median": float(np.nanmedian(rank_recovery)),
                         "spearman_recovery_q025": float(np.nanquantile(rank_recovery, 0.025)),
                         "spearman_recovery_q975": float(np.nanquantile(rank_recovery, 0.975))})
    selection = {
        "mechanism": mechanism,
        "noise_sd": noise_sd,
        "true_model": true_model,
        "correct_model_selection_rate": float(correct_rate),
        **{f"selection_rate__{model}": selection_counts.get(model, 0) / replicates for model in models},
    }
    result = {"rows": rows, "selection": selection, "latent": latent, "estimates": estimates_1}
    if return_outcome:
        result["outcome"] = y1
    result["selected"] = selected
    result["signal_rms"] = np.sqrt(np.mean(signal**2, axis=0))
    if mechanism == "signed_pe":
        result["response_sd"] = np.stack([response[part].std(axis=0, ddof=1) for part in design["participant_slices"]])
    return result


def recovery_sensitivity(
    latent: np.ndarray,
    adjusted: np.ndarray,
    marginal: np.ndarray,
    condition_numbers: np.ndarray,
    drops: Sequence[int],
) -> list[dict[str, Any]]:
    """Median recovery after removing the d worst-conditioned participant designs, for each d in ``drops``.

    Medians over replicates of the Pearson and Spearman correlations of the generating effect with the
    adjusted estimate, and of the Pearson correlation with the marginal estimate.
    """
    order = np.argsort(np.asarray(condition_numbers, dtype=float))
    n = len(order)
    rows = []
    for drop in drops:
        keep = order[: n - drop]
        a, b = latent[keep], adjusted[keep]
        rows.append(
            {
                "drop": int(drop),
                "n": len(keep),
                "median_pearson": float(np.median(stats.pearson_columns(a, b))),
                "median_spearman": float(np.median(stats.pearson_columns(rankdata(a, axis=0), rankdata(b, axis=0)))),
                "median_marginal": float(np.median(stats.pearson_columns(a, marginal[keep]))),
            }
        )
    return rows


def run_exact_design_recovery(
    trials: pd.DataFrame,
    sample: Mapping[str, Any],
    geometry_settings: Mapping[str, Any],
    settings: Mapping[str, Any],
) -> dict[str, pd.DataFrame]:
    """Exact-design simulation of all mechanisms and noise levels, with recovery sensitivity.

    ``default_rng(settings['seed'])`` first draws the fixed-count designs, then the exact-design
    simulations in noise-level x mechanism order. Returns recovery, model_selection, design_summary
    and recovery_sensitivity tables.
    """
    design, conditions, rng = prepare_exact_design(trials, sample, geometry_settings, settings)
    sensitivity_rule = settings["recovery_sensitivity"]

    recovery_rows, selection_rows, sensitivity_rows = [], [], []
    for noise_id, noise_sd in settings["noise_levels"].items():
        for mechanism in settings["mechanisms"]:
            batch = simulate_exact_design(design, mechanism, noise_sd, settings["replicates"], rng, settings)
            recovery_rows.extend({"noise_id": noise_id, **row} for row in batch["rows"])
            selection_rows.append({"noise_id": noise_id, **batch["selection"]})
            if mechanism in sensitivity_rule["estimators"]:
                adjusted, marginal = sensitivity_rule["estimators"][mechanism]
                for row in recovery_sensitivity(
                    batch["latent"], batch["estimates"][adjusted], batch["estimates"][marginal],
                    conditions["condition_number"].to_numpy(), sensitivity_rule["drops"],
                ):
                    sensitivity_rows.append({"noise_id": noise_id, "mechanism": mechanism, **row})

    geometry_columns = {k: design[k] for k in ("predictor_correlation", "joint_vif", "joint_condition_number", "n_participants", "n_trials")}
    summary = {
        **geometry_columns,
        "joint_participant_estimable_fraction_valence": design["estimability"]["valence_adjusted_for_pe"]["participant_estimable_fraction"],
        "joint_participant_estimable_fraction_signed_pe": design["estimability"]["signed_pe_adjusted_for_valence"]["participant_estimable_fraction"],
        "joint_rank_deficient_participant_count": max(
            design["estimability"]["valence_adjusted_for_pe"]["rank_deficient_participant_count"],
            design["estimability"]["signed_pe_adjusted_for_valence"]["rank_deficient_participant_count"],
        ),
    }
    return {
        "recovery": pd.DataFrame(recovery_rows).assign(**geometry_columns),
        "model_selection": pd.DataFrame(selection_rows).assign(**geometry_columns),
        "design_summary": pd.DataFrame([summary]),
        "recovery_sensitivity": pd.DataFrame(sensitivity_rows),
    }


def prepare_exact_design(trials, sample, geometry_settings, settings):
    """Build the exact design and geometry, advancing the stream past fixed-count designs."""
    trials = geometry.design_trials(trials, sample, geometry_settings["columns"])
    rng = np.random.default_rng(settings["seed"])
    fixed = settings["fixed_count_designs"]
    columns = geometry_settings["columns"]
    designs = fixed_count_designs(trials, rng, columns["valence"], columns["trial_order"], fixed["cohorts"], fixed["draws"])
    exact_trials, _ = designs[0]
    design = build_exact_design(
        exact_trials,
        settings["models"],
        settings["estimators"],
        geometry_settings["estimability_tolerance"],
        geometry_settings["vif_floor"],
        settings["minimum_participants"],
    )
    conditions = geometry.participant_geometry(exact_trials, geometry_settings["pe_noise_sd"], geometry_settings["estimability_tolerance"])
    if conditions["participant_id"].tolist() != design["participants"]:
        raise ValueError("Participant order differs between geometry and design.")
    return design, conditions, rng
