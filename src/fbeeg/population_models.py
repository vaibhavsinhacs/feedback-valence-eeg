"""Valence-only, signed-PE-only and joint models of within-session FCz theta in ds004532.

Fixed-effects fits per cohort and PE model (one-rate, dual-rate), compared by partial R^2,
BIC/AIC and leave-one-session-out held-out Gaussian log likelihood.
"""

from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np
import pandas as pd

from fbeeg import regression, stats

SESSION = ["participant_id", "session_id"]


def model_predictors(model: str, settings: Mapping[str, Any], latent_model: str) -> list[str]:
    """Predictor columns of an EEG model: 'valence' and 'pe' placeholders of ``settings['models']`` resolved."""
    names = {"valence": settings["valence"], "pe": settings["pe_columns"][latent_model]}
    return [names[term] for term in settings["models"][model]]


def fit_population_models(trials: pd.DataFrame, settings: Mapping[str, Any]) -> dict[str, pd.DataFrame]:
    """Participant-session fixed-effects fits of every cohort x PE model x EEG model.

    Uses ``regression.absorbed_fixed_effects_cr1`` (CR1 clustered by session); ``settings`` is the
    ``models`` section. Tables: 'models' (BIC/AIC differences from the best model of the same cohort
    and PE model, BIC winner), 'coefficients' (Holm over the two joint slopes of the configured cohort
    and PE model only), 'comparison' and 'pe_model_sensitivity'.
    """
    level = float(settings["confidence_level"])
    model_rows, coefficient_rows = [], []
    for cohort in settings["cohorts"]:
        frame = trials.loc[trials["analysis_role"].eq(cohort)].copy()
        codes, _ = regression.group_codes(frame["participant_id"], frame["session_id"])
        y = pd.to_numeric(frame[settings["outcome"]], errors="raise").to_numpy(dtype=float)
        for latent_model in settings["pe_columns"]:
            for model in settings["models"]:
                columns = model_predictors(model, settings, latent_model)
                x = frame[columns].apply(pd.to_numeric, errors="raise").to_numpy(dtype=float)
                fit = regression.absorbed_fixed_effects_cr1(y, x, codes, level)
                model_rows.append({
                    "analysis_role": cohort, "latent_model": latent_model, "EEG_model": model, "predictor_columns": ";".join(columns),
                    "n_sessions": fit["n_groups"], "n_trials": fit["n"], "n_predictors": fit["n_predictors"],
                    "full_parameter_count": fit["n_parameters"], "predictor_rank": fit["rank"], "CR1_factor": fit["cr1_factor"],
                    "degrees_of_freedom": fit["df"], "RSS_within": fit["rss"], "TSS_within": fit["tss"], "within_R2": fit["within_r2"],
                    "residual_RMSE_within": fit["rmse"], "Gaussian_log_likelihood_ML": fit["log_likelihood"], "AIC": fit["aic"], "BIC": fit["bic"],
                    "standardized_design_condition_number": fit["condition_number"],
                    "joint_predictor_correlation": fit["predictor_correlation"], "joint_VIF": fit["vif"],
                })
                for j, column in enumerate(columns):
                    coefficient_rows.append({
                        "analysis_role": cohort, "latent_model": latent_model, "EEG_model": model,
                        "predictor": "valence" if column == settings["valence"] else "signed_PE", "predictor_column": column,
                        "n_sessions": fit["n_groups"], "n_trials": fit["n"], "estimate": float(fit["beta"][j]),
                        "CR1_standard_error": float(fit["se"][j]), "t_statistic": float(fit["t"][j]), "degrees_of_freedom": fit["df"],
                        "two_sided_p_value": float(fit["p"][j]), "CI_level": level,
                        "CI_lower": float(fit["ci_lower"][j]), "CI_upper": float(fit["ci_upper"][j]),
                        "predictor_within_role_SD": float(fit["x_sd"][j]), "outcome_within_role_SD": fit["y_sd"],
                        "standardized_estimate": float(fit["standardized_beta"][j]), "Holm_adjusted_p": math.nan,
                    })
    models = pd.DataFrame(model_rows)
    coefficients = pd.DataFrame(coefficient_rows)
    for _, index in models.groupby(["analysis_role", "latent_model"], sort=True).groups.items():
        index = list(index)
        bic, aic = pd.to_numeric(models.loc[index, "BIC"]), pd.to_numeric(models.loc[index, "AIC"])
        models.loc[index, "delta_BIC_within_family"] = bic - bic.min()
        models.loc[index, "delta_AIC_within_family"] = aic - aic.min()
        models.loc[index, "BIC_winner_within_family"] = str(models.loc[bic.idxmin(), "EEG_model"])

    family = settings["holm_family"]
    mask = coefficients["analysis_role"].eq(family["cohort"]) & coefficients["latent_model"].eq(family["latent_model"]) & coefficients["EEG_model"].eq("joint")
    coefficients.loc[mask, "Holm_adjusted_p"] = stats.holm_adjust(coefficients.loc[mask, "two_sided_p_value"].to_numpy(float))

    comparison = joint_model_comparison(models, coefficients, family)
    return {"models": models, "coefficients": coefficients, "comparison": comparison,
            "pe_model_sensitivity": pe_model_sensitivity(trials, comparison, settings)}


def joint_model_comparison(models: pd.DataFrame, coefficients: pd.DataFrame, holm_family: Mapping[str, str]) -> pd.DataFrame:
    """BIC differences, partial R^2 and joint-model slopes per cohort and PE model.

    Partial R^2 of each predictor given the other: (RSS_reduced - RSS_joint) / RSS_reduced.
    """
    rows = []
    for (cohort, latent_model), frame in models.groupby(["analysis_role", "latent_model"], sort=True):
        m = frame.set_index("EEG_model")
        joint = coefficients.loc[coefficients["analysis_role"].eq(cohort) & coefficients["latent_model"].eq(latent_model)
                                 & coefficients["EEG_model"].eq("joint")].set_index("predictor")
        in_family = cohort == holm_family["cohort"] and latent_model == holm_family["latent_model"]
        row = {
            "analysis_role": cohort, "latent_model": latent_model,
            "n_sessions": int(m.loc["joint", "n_sessions"]), "n_trials": int(m.loc["joint", "n_trials"]),
            "BIC_valence_only": float(m.loc["valence_only", "BIC"]), "BIC_signed_PE_only": float(m.loc["signed_PE_only", "BIC"]),
            "BIC_joint": float(m.loc["joint", "BIC"]), "BIC_winner": str(m["BIC"].astype(float).idxmin()),
            "delta_BIC_PE_minus_valence": float(m.loc["signed_PE_only", "BIC"] - m.loc["valence_only", "BIC"]),
            "delta_BIC_joint_minus_valence": float(m.loc["joint", "BIC"] - m.loc["valence_only", "BIC"]),
            "delta_BIC_joint_minus_PE": float(m.loc["joint", "BIC"] - m.loc["signed_PE_only", "BIC"]),
            "partial_R2_signed_PE_given_valence": float(regression.partial_r2(float(m.loc["valence_only", "RSS_within"]), float(m.loc["joint", "RSS_within"]))),
            "partial_R2_valence_given_signed_PE": float(regression.partial_r2(float(m.loc["signed_PE_only", "RSS_within"]), float(m.loc["joint", "RSS_within"]))),
            "joint_predictor_correlation": float(m.loc["joint", "joint_predictor_correlation"]), "joint_VIF": float(m.loc["joint", "joint_VIF"]),
        }
        for predictor in ("valence", "signed_PE"):
            row[f"joint_{predictor}_estimate"] = float(joint.loc[predictor, "estimate"])
            row[f"joint_{predictor}_CR1_SE"] = float(joint.loc[predictor, "CR1_standard_error"])
            row[f"joint_{predictor}_p"] = float(joint.loc[predictor, "two_sided_p_value"])
            row[f"joint_{predictor}_Holm_p"] = float(joint.loc[predictor, "Holm_adjusted_p"]) if in_family else math.nan
        rows.append(row)
    return pd.DataFrame(rows)


def pe_model_sensitivity(trials: pd.DataFrame, comparison: pd.DataFrame, settings: Mapping[str, Any]) -> pd.DataFrame:
    """Per cohort: within-session correlation of one- and dual-rate PE, and their BIC and slope differences."""
    rows = []
    for cohort in settings["cohorts"]:
        c = comparison.loc[comparison["analysis_role"].eq(cohort)].set_index("latent_model")
        frame = trials.loc[trials["analysis_role"].eq(cohort)]
        codes, _ = regression.group_codes(frame["participant_id"], frame["session_id"])
        one, dual = (regression.demean_by_group(pd.to_numeric(frame[settings["pe_columns"][m]]).to_numpy(float), codes) for m in ("one_rate", "dual_rate"))
        rows.append({
            "analysis_role": cohort,
            "one_rate_dual_rate_PE_correlation_within_session": float(np.corrcoef(one, dual)[0, 1]),
            "dual_minus_one_BIC_signed_PE_only": float(c.loc["dual_rate", "BIC_signed_PE_only"] - c.loc["one_rate", "BIC_signed_PE_only"]),
            "dual_minus_one_BIC_joint": float(c.loc["dual_rate", "BIC_joint"] - c.loc["one_rate", "BIC_joint"]),
            "one_rate_BIC_winner": str(c.loc["one_rate", "BIC_winner"]), "dual_rate_BIC_winner": str(c.loc["dual_rate", "BIC_winner"]),
            "one_rate_joint_signed_PE_estimate": float(c.loc["one_rate", "joint_signed_PE_estimate"]),
            "dual_rate_joint_signed_PE_estimate": float(c.loc["dual_rate", "joint_signed_PE_estimate"]),
            "one_rate_joint_valence_estimate": float(c.loc["one_rate", "joint_valence_estimate"]),
            "dual_rate_joint_valence_estimate": float(c.loc["dual_rate", "joint_valence_estimate"]),
        })
    return pd.DataFrame(rows)


def _demean_sessions(frame: pd.DataFrame, columns: list[str]) -> np.ndarray:
    """Columns of ``frame`` demeaned within participant-session (pandas group means)."""
    groups = (frame["participant_id"].astype(str) + "|" + frame["session_id"].astype(str)).to_numpy()
    return regression.demean_by_group(frame[columns].astype(float).to_numpy(), groups, method="pandas")


def session_structure(trials: pd.DataFrame, cohorts: list[str]) -> pd.DataFrame:
    """Trials, sessions and participants per cohort.

    Raises if a participant has more than one session: leave-one-session-out must equal
    leave-one-participant-out.
    """
    rows = []
    for cohort in cohorts:
        frame = trials.loc[trials["analysis_role"].eq(cohort)]
        sessions = frame[SESSION].drop_duplicates().sort_values(SESSION)
        repeated = int(sessions.groupby("participant_id")["session_id"].nunique().gt(1).sum())
        n_participants = sessions["participant_id"].nunique()
        row = {"analysis_role": cohort, "n_trials": len(frame), "n_sessions": len(sessions), "n_unique_participants": n_participants,
               "participants_with_multiple_analyzed_sessions": repeated,
               "one_session_per_participant": bool(len(sessions) == n_participants and repeated == 0)}
        if not row["one_session_per_participant"]:
            raise RuntimeError(f"{cohort}: participants with more than one session.")
        rows.append(row)
    return pd.DataFrame(rows)


def full_sample_agreement(trials: pd.DataFrame, models: pd.DataFrame, coefficients: pd.DataFrame, settings: Mapping[str, Any]) -> pd.DataFrame:
    """Check the least-squares path used for prediction against the fixed-effects fits on the full sample.

    Raises if the RSS or a slope differs by more than ``cross_validation.full_sample_tolerances``.
    """
    tolerance = settings["cross_validation"]["full_sample_tolerances"]
    rows = []
    for cohort in settings["cohorts"]:
        frame = trials.loc[trials["analysis_role"].eq(cohort)].copy()
        for latent_model in settings["pe_columns"]:
            for model in settings["models"]:
                columns = model_predictors(model, settings, latent_model)
                beta, rss = regression.within_group_least_squares(_demean_sessions(frame, [settings["outcome"]])[:, 0], _demean_sessions(frame, columns))
                key = models["analysis_role"].eq(cohort) & models["latent_model"].eq(latent_model) & models["EEG_model"].eq(model)
                reference_rss = float(models.loc[key, "RSS_within"].iloc[0])
                reference = coefficients.loc[coefficients["analysis_role"].eq(cohort) & coefficients["latent_model"].eq(latent_model)
                                             & coefficients["EEG_model"].eq(model), "estimate"].to_numpy(float)
                row = {"analysis_role": cohort, "latent_model": latent_model, "EEG_model": model, "n_trials": len(frame), "n_predictors": len(columns),
                       "least_squares_RSS_within": rss, "fixed_effects_RSS_within": reference_rss,
                       "absolute_RSS_difference": abs(rss - reference_rss), "max_absolute_coefficient_difference": float(np.max(np.abs(beta - reference)))}
                if row["absolute_RSS_difference"] > tolerance["rss"] or row["max_absolute_coefficient_difference"] > tolerance["coefficient"]:
                    raise RuntimeError(f"Least-squares and fixed-effects fits differ for {cohort}/{latent_model}/{model}.")
                rows.append(row)
    return pd.DataFrame(rows)


def session_cross_validation(trials: pd.DataFrame, settings: Mapping[str, Any]) -> pd.DataFrame:
    """Leave-one-session-out held-out Gaussian log likelihood of every cohort x PE model x EEG model.

    One fold per session (sorted by participant and session). Slopes are fitted on the other sessions,
    each demeaned by its own means; the held-out session, demeaned by its own means, is scored with the
    training ML variance SSE_train / N_train. Per fold and model: that variance, held-out SSE, RMSE,
    log likelihood (total and per trial) and the training slopes.
    """
    frames = []
    for cohort in settings["cohorts"]:
        cohort_trials = trials.loc[trials["analysis_role"].eq(cohort)].copy()
        for latent_model in settings["pe_columns"]:
            sessions = cohort_trials[SESSION].drop_duplicates().sort_values(SESSION).reset_index(drop=True)
            rows = []
            for fold, held in sessions.iterrows():
                pid, sid = str(held["participant_id"]), str(held["session_id"])
                test_mask = cohort_trials["participant_id"].astype(str).eq(pid) & cohort_trials["session_id"].astype(str).eq(sid)
                test, train = cohort_trials.loc[test_mask].copy(), cohort_trials.loc[~test_mask].copy()
                if len(test) == 0 or len(train) == 0:
                    raise RuntimeError(f"Invalid fold for {pid}/{sid}.")
                for model in settings["models"]:
                    columns = model_predictors(model, settings, latent_model)
                    y_train = _demean_sessions(train, [settings["outcome"]])[:, 0]
                    beta, train_sse = regression.within_group_least_squares(y_train, _demean_sessions(train, columns))
                    variance = train_sse / len(y_train)
                    if not np.isfinite(variance) or variance <= 0:
                        raise RuntimeError(f"Invalid training variance in fold {pid}/{sid}.")
                    test_residual = _demean_sessions(test, [settings["outcome"]])[:, 0] - _demean_sessions(test, columns) @ beta
                    test_sse = float(test_residual @ test_residual)
                    n_test = len(test_residual)
                    log_likelihood = float(-0.5 * n_test * math.log(2.0 * math.pi * variance) - 0.5 * test_sse / variance)
                    row = {"analysis_role": cohort, "latent_model": latent_model, "EEG_model": model, "fold_index": int(fold),
                           "heldout_participant_id": pid, "heldout_session_id": sid, "n_train_trials": len(train), "n_test_trials": n_test,
                           "n_predictors": len(columns), "train_sigma2_ML": float(variance), "test_SSE": test_sse,
                           "test_RMSE": float(math.sqrt(test_sse / n_test)), "test_Gaussian_log_likelihood": log_likelihood,
                           "test_log_likelihood_per_trial": float(log_likelihood / n_test)}
                    row.update({f"train_beta__{c}": float(b) for c, b in zip(columns, beta)})
                    rows.append(row)
            frames.append(pd.DataFrame(rows))
    return pd.concat(frames, ignore_index=True)


def summarize_cross_validation(folds: pd.DataFrame) -> pd.DataFrame:
    """Held-out totals, session means and medians, and pooled scores per cohort, PE model and EEG model.

    Also the winning EEG model by total held-out log likelihood and by total SSE.
    """
    grouped = folds.groupby(["analysis_role", "latent_model", "EEG_model"], as_index=False).agg(
        n_heldout_sessions=("fold_index", "nunique"), total_heldout_trials=("n_test_trials", "sum"), total_test_SSE=("test_SSE", "sum"),
        total_test_log_likelihood=("test_Gaussian_log_likelihood", "sum"),
        mean_session_log_likelihood_per_trial=("test_log_likelihood_per_trial", "mean"),
        median_session_log_likelihood_per_trial=("test_log_likelihood_per_trial", "median"),
        mean_session_RMSE=("test_RMSE", "mean"), median_session_RMSE=("test_RMSE", "median"))
    grouped["pooled_test_RMSE"] = np.sqrt(grouped["total_test_SSE"] / grouped["total_heldout_trials"])
    grouped["pooled_test_log_likelihood_per_trial"] = grouped["total_test_log_likelihood"] / grouped["total_heldout_trials"]
    winners = [{"analysis_role": cohort, "latent_model": latent_model,
                "CV_winner_total_log_likelihood": part.loc[part["total_test_log_likelihood"].idxmax(), "EEG_model"],
                "CV_winner_total_SSE": part.loc[part["total_test_SSE"].idxmin(), "EEG_model"]}
               for (cohort, latent_model), part in grouped.groupby(["analysis_role", "latent_model"], sort=False)]
    return grouped.merge(pd.DataFrame(winners), on=["analysis_role", "latent_model"], how="left", validate="many_to_one")


def pairwise_heldout_comparison(folds: pd.DataFrame, settings: Mapping[str, Any]) -> pd.DataFrame:
    """Paired held-out comparisons of two EEG models per cohort and PE model.

    d_s = held-out log likelihood per trial of model A minus model B in session s. Mean of d_s with a
    session percentile bootstrap interval (seed ``bootstrap_seed + k``) and a two-sided sign-flip p
    (seed ``bootstrap_seed + signflip_seed_offset + k``), k the comparison index in cohort, PE model,
    comparison order.
    """
    cv = settings["cross_validation"]
    keys = ["heldout_participant_id", "heldout_session_id"]
    keep = keys + ["n_test_trials", "test_SSE", "test_Gaussian_log_likelihood", "test_log_likelihood_per_trial"]
    rows, k = [], 0
    for cohort in settings["cohorts"]:
        for latent_model in settings["pe_columns"]:
            family = folds.loc[folds["analysis_role"].eq(cohort) & folds["latent_model"].eq(latent_model)]
            for model_a, model_b in cv["comparisons"]:
                merged = family.loc[family["EEG_model"].eq(model_a), keep].merge(
                    family.loc[family["EEG_model"].eq(model_b), keep], on=keys, suffixes=("_a", "_b"), validate="one_to_one")
                if not np.array_equal(merged["n_test_trials_a"].to_numpy(), merged["n_test_trials_b"].to_numpy()):
                    raise RuntimeError("Fold trial counts differ across models.")
                delta = (merged["test_Gaussian_log_likelihood_a"] - merged["test_Gaussian_log_likelihood_b"]).to_numpy(float)
                per_trial = (merged["test_log_likelihood_per_trial_a"] - merged["test_log_likelihood_per_trial_b"]).to_numpy(float)
                delta_sse = (merged["test_SSE_a"] - merged["test_SSE_b"]).to_numpy(float)
                indices = stats.bootstrap_indices(len(per_trial), int(cv["replicates"]), int(cv["bootstrap_seed"]) + k)
                interval = stats.percentile_interval(per_trial[indices].mean(axis=1), probabilities=cv["interval_probabilities"])
                signflip, _ = stats.sign_flip_test(per_trial, int(cv["bootstrap_seed"]) + int(cv["signflip_seed_offset"]) + k, int(cv["replicates"]))
                k += 1
                rows.append({
                    "analysis_role": cohort, "latent_model": latent_model, "model_A": model_a, "model_B": model_b, "n_sessions": len(merged),
                    "total_delta_test_log_likelihood_A_minus_B": float(delta.sum()),
                    "mean_session_delta_log_likelihood_per_trial_A_minus_B": float(per_trial.mean()),
                    "median_session_delta_log_likelihood_per_trial_A_minus_B": float(np.median(per_trial)),
                    "bootstrap_95_CI_mean_session_delta_loglik_per_trial_lower": interval["lower"],
                    "bootstrap_95_CI_mean_session_delta_loglik_per_trial_upper": interval["upper"],
                    "session_signflip_p_two_sided": signflip["signflip_p"],
                    "sessions_favoring_A_by_loglik": int(np.sum(per_trial > 0)), "sessions_favoring_B_by_loglik": int(np.sum(per_trial < 0)),
                    "sessions_tied_by_loglik": int(np.sum(per_trial == 0)),
                    "total_delta_test_SSE_A_minus_B": float(delta_sse.sum()), "mean_session_delta_test_SSE_A_minus_B": float(delta_sse.mean()),
                })
    return pd.DataFrame(rows)


def partial_r2_table(models: pd.DataFrame, settings: Mapping[str, Any]) -> pd.DataFrame:
    """Partial R^2 of PE given valence and of valence given PE, and joint-model RSS gains, per cohort and PE model."""
    rows = []
    for cohort in settings["cohorts"]:
        for latent_model in settings["pe_columns"]:
            m = models.loc[models["analysis_role"].eq(cohort) & models["latent_model"].eq(latent_model)].set_index("EEG_model")
            valence, pe, joint = (float(m.loc[name, "RSS_within"]) for name in ("valence_only", "signed_PE_only", "joint"))
            rows.append({"analysis_role": cohort, "latent_model": latent_model,
                         "partial_R2_signed_PE_given_valence": regression.partial_r2(valence, joint),
                         "partial_R2_valence_given_signed_PE": regression.partial_r2(pe, joint),
                         "joint_minus_valence_RSS_improvement": valence - joint, "joint_minus_signed_PE_RSS_improvement": pe - joint})
    return pd.DataFrame(rows)


def bic_and_cross_validation_winners(models: pd.DataFrame, cv_summary: pd.DataFrame) -> pd.DataFrame:
    """BIC winner next to the held-out winners (total log likelihood, total SSE) per cohort and PE model."""
    bic = models.loc[models["EEG_model"].eq("valence_only"), ["analysis_role", "latent_model", "BIC_winner_within_family"]].drop_duplicates()
    cv = cv_summary[["analysis_role", "latent_model", "CV_winner_total_log_likelihood", "CV_winner_total_SSE"]].drop_duplicates()
    return bic.merge(cv, on=["analysis_role", "latent_model"], how="left", validate="one_to_one").reset_index(drop=True)


def run_population_models(trials: pd.DataFrame, settings: Mapping[str, Any]) -> dict[str, pd.DataFrame]:
    """All population-model tables, keyed by name."""
    out = fit_population_models(trials, settings)
    out["session_structure"] = session_structure(trials, list(settings["cohorts"]))
    out["full_sample_agreement"] = full_sample_agreement(trials, out["models"], out["coefficients"], settings)
    out["folds"] = session_cross_validation(trials, settings)
    out["cv_summary"] = summarize_cross_validation(out["folds"])
    out["pairwise"] = pairwise_heldout_comparison(out["folds"], settings)
    out["partial_r2"] = partial_r2_table(out["models"], settings)
    out["winners"] = bic_and_cross_validation_winners(out["models"], out["cv_summary"])
    return out


def heldout_total_intervals(folds: pd.DataFrame, settings: Mapping[str, Any], model_a: str = "joint", model_b: str = "valence_only") -> pd.DataFrame:
    """Session-bootstrap percentile interval of the total held-out log-likelihood difference of two models.

    Statistic sum_s d_s, d_s the session log likelihood of ``model_a`` minus ``model_b``. Seed
    ``bootstrap_seed + k`` with k as in ``pairwise_heldout_comparison``, so the resampled sessions match
    those of the mean-difference interval.
    """
    cv = settings["cross_validation"]
    comparisons = [tuple(c) for c in cv["comparisons"]]
    keys = ["heldout_participant_id", "heldout_session_id"]
    rows = []
    for ci, cohort in enumerate(settings["cohorts"]):
        for li, latent_model in enumerate(settings["pe_columns"]):
            k = (ci * len(settings["pe_columns"]) + li) * len(comparisons) + comparisons.index((model_a, model_b))
            family = folds.loc[folds["analysis_role"].eq(cohort) & folds["latent_model"].eq(latent_model)]
            merged = family.loc[family["EEG_model"].eq(model_a), keys + ["test_Gaussian_log_likelihood"]].merge(
                family.loc[family["EEG_model"].eq(model_b), keys + ["test_Gaussian_log_likelihood"]], on=keys, suffixes=("_a", "_b"), validate="one_to_one")
            delta = (merged["test_Gaussian_log_likelihood_a"] - merged["test_Gaussian_log_likelihood_b"]).to_numpy(float)
            indices = stats.bootstrap_indices(len(delta), int(cv["replicates"]), int(cv["bootstrap_seed"]) + k)
            interval = stats.percentile_interval(delta[indices].sum(axis=1), probabilities=cv["interval_probabilities"])
            rows.append({"analysis_role": cohort, "latent_model": latent_model, "model_A": model_a, "model_B": model_b, "n_sessions": len(delta),
                         "total_delta_test_log_likelihood": float(delta.sum()), "bootstrap_CI_lower": interval["lower"], "bootstrap_CI_upper": interval["upper"]})
    return pd.DataFrame(rows)


def joint_model_table(coefficients: pd.DataFrame, partial_r2: pd.DataFrame, totals: pd.DataFrame) -> pd.DataFrame:
    """Joint-model summary per cohort and PE model: slopes, partial R^2 and held-out difference with interval.

    The held-out difference is the total joint minus valence-only log likelihood.
    """
    joint = coefficients.loc[coefficients["EEG_model"].eq("joint")]
    rows = []
    for _, t in totals.iterrows():
        part = joint.loc[joint["analysis_role"].eq(t["analysis_role"]) & joint["latent_model"].eq(t["latent_model"])].set_index("predictor")
        r2 = partial_r2.loc[partial_r2["analysis_role"].eq(t["analysis_role"]) & partial_r2["latent_model"].eq(t["latent_model"])].iloc[0]
        pe = part.loc["signed_PE"]
        rows.append({"analysis_role": t["analysis_role"], "latent_model": t["latent_model"],
                     "valence_beta": part.at["valence", "estimate"], "valence_se": part.at["valence", "CR1_standard_error"],
                     "pe_beta": pe["estimate"], "pe_se": pe["CR1_standard_error"], "pe_p": pe["two_sided_p_value"],
                     "partial_r2_pe_given_valence": r2["partial_R2_signed_PE_given_valence"],
                     "partial_r2_valence_given_pe": r2["partial_R2_valence_given_signed_PE"],
                     "heldout_total_delta": t["total_delta_test_log_likelihood"],
                     "heldout_ci_lower": t["bootstrap_CI_lower"], "heldout_ci_upper": t["bootstrap_CI_upper"]})
    return pd.DataFrame(rows)


def _session_arrays(frame: pd.DataFrame, columns: list[str]) -> list[np.ndarray]:
    """Per participant-session (sorted): the columns demeaned within the session (pandas means)."""
    blocks = []
    for _, session in frame.groupby(SESSION, sort=True):
        values = session[columns].astype(float)
        blocks.append((values - values.mean()).to_numpy())
    return blocks


def _leave_one_session_out(y: list[np.ndarray], x: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Held-out Gaussian log likelihood per session of y = x b + e, and trials per session.

    Training cross-products are the totals minus the held-out session (equivalent to refitting on the
    other sessions); the variance is the training ML variance.
    """
    xx = np.array([a.T @ a for a in x])
    xy = np.array([a.T @ b for a, b in zip(x, y)])
    yy = np.array([b @ b for b in y])
    n = np.array([len(b) for b in y])
    log_likelihood = np.empty(len(y))
    for s in range(len(y)):
        a, b = xx.sum(0) - xx[s], xy.sum(0) - xy[s]
        beta = np.linalg.solve(a, b)
        variance = (yy.sum() - yy[s] - beta @ b) / (n.sum() - n[s])
        sse = yy[s] - 2 * beta @ xy[s] + beta @ xx[s] @ beta
        log_likelihood[s] = -0.5 * n[s] * math.log(2 * math.pi * variance) - 0.5 * sse / variance
    return log_likelihood, n


def _joint_minus_valence(blocks: list[np.ndarray], y: list[np.ndarray], signs: np.ndarray) -> tuple[float, float, float]:
    """Total held-out joint minus valence-only difference, its session sign-flip p and the mean per-trial difference."""
    valence, _ = _leave_one_session_out(y, [b[:, [1]] for b in blocks])
    joint, n = _leave_one_session_out(y, [b[:, [1, 2]] for b in blocks])
    per_trial = (joint - valence) / n
    mean = float(per_trial.mean())
    p = (1 + np.sum(np.abs(signs @ per_trial / len(per_trial)) >= abs(mean))) / (len(signs) + 1)
    return float((joint - valence).sum()), float(p), mean


def heldout_null(trials: pd.DataFrame, settings: Mapping[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Calibrated no-PE null of the held-out joint minus valence-only comparison; returns (summary, replicates).

    Null fit: 'pooled' (one valence-only within-session slope) or 'session_slope' (one per session).
    Each replicate shifts that fit's residuals circularly within every session by a uniform offset in
    0..n_s - 1, keeping autocorrelation and design, and repeats the ``pairwise_heldout_comparison``
    comparison with its sign-flip seed. Offsets come from ``default_rng(calibrated_null.seed)``, one per
    null type, drawn in cohort, PE model, replicate, session order. Summary: observed total and p, null
    median and 5/95th percentiles, observed percentile (share of null totals <= observed), and the share
    of replicates with sign-flip p < 0.05 (overall and with a negative mean difference).
    """
    cv = settings["cross_validation"]
    null = cv["calibrated_null"]
    comparisons = [tuple(c) for c in cv["comparisons"]]
    summary, replicates = [], []
    for fitted in null["fitted"]:
        rng = np.random.default_rng(int(null["seed"]))
        for ci, cohort in enumerate(settings["cohorts"]):
            frame = trials.loc[trials["analysis_role"].eq(cohort)]
            for li, (latent_model, pe_column) in enumerate(settings["pe_columns"].items()):
                k = (ci * len(settings["pe_columns"]) + li) * len(comparisons) + comparisons.index(("joint", "valence_only"))
                blocks = _session_arrays(frame, [settings["outcome"], settings["valence"], pe_column])
                sign_rng = np.random.default_rng(int(cv["bootstrap_seed"]) + int(cv["signflip_seed_offset"]) + k)
                signs = stats.sign_weights(sign_rng, (int(cv["replicates"]), len(blocks)))
                y = [b[:, 0] for b in blocks]
                observed, observed_p, _ = _joint_minus_valence(blocks, y, signs)
                if fitted == "pooled":
                    v = np.concatenate([b[:, 1] for b in blocks])
                    slope = float(v @ np.concatenate(y) / (v @ v))
                    fit = [slope * b[:, 1] for b in blocks]
                elif fitted == "session_slope":
                    fit = [float(b[:, 1] @ yy / (b[:, 1] @ b[:, 1])) * b[:, 1] for b, yy in zip(blocks, y)]
                else:
                    raise ValueError(f"Unknown null type {fitted!r}.")
                residuals = [yy - f for yy, f in zip(y, fit)]
                n_rep = int(null["replicates"])
                totals, ps, means = np.empty(n_rep), np.empty(n_rep), np.empty(n_rep)
                for r in range(n_rep):
                    y_null = [f + np.roll(e, int(rng.integers(len(e)))) for f, e in zip(fit, residuals)]
                    y_null = [yy - yy.mean() for yy in y_null]
                    totals[r], ps[r], means[r] = _joint_minus_valence(blocks, y_null, signs)
                q05, q95 = np.quantile(totals, [0.05, 0.95])
                summary.append({"null": fitted, "analysis_role": cohort, "latent_model": latent_model, "n_replicates": n_rep,
                                "observed_total_delta": observed, "observed_signflip_p": observed_p, "null_median": float(np.median(totals)),
                                "null_q05": float(q05), "null_q95": float(q95), "observed_percentile": float(np.mean(totals <= observed)),
                                "null_share_signflip_p_lt_0_05": float(np.mean(ps < 0.05)),
                                "null_share_signflip_p_lt_0_05_negative": float(np.mean((ps < 0.05) & (means < 0))),
                                "observed_outside_5_95": bool(observed < q05 or observed > q95)})
                replicates.append(pd.DataFrame({"null": fitted, "analysis_role": cohort, "latent_model": latent_model,
                                                "replicate": np.arange(n_rep), "total_delta": totals, "signflip_p": ps}))
    return pd.DataFrame(summary), pd.concat(replicates, ignore_index=True)
