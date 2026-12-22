"""Q-learning fits, valence-PE predictor geometry and exact-design recovery in ds004532.

Bounded one- and dual-rate Q-learning per participant-session gives trialwise signed PE on the retained EEG
trials; these feed the valence-PE collinearity (VIF) tables and simulations on the observed designs.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import stats as sps

from fbeeg.parallel import ordered_map
from fbeeg import choice_fit, stats
from fbeeg.qlearning import ChoiceSequence
from fbeeg.regression import demean_by_group

SESSION = ["participant_id", "session_id"]
TINY = np.finfo(float).tiny
PARAMETERS = {"one_rate": ["alpha"], "dual_rate": ["alpha_positive", "alpha_negative"]}


def parameter_names(model: str) -> list[str]:
    """Learning-rate names of a model followed by 'beta'."""
    if model not in PARAMETERS:
        raise ValueError(model)
    return PARAMETERS[model] + ["beta"]


FIT_MODEL = {"one_rate": "one_rate", "dual_rate": "separate_rate"}


def choice_sequence(trials: pd.DataFrame, symbols: Sequence[str]) -> ChoiceSequence:
    """Chosen and unchosen symbol indices (from left/right symbols and response side) and outcomes."""
    index = {symbol: i for i, symbol in enumerate(symbols)}
    left = np.array([index[str(s)] for s in trials["left_symbol"]], dtype=int)
    right = np.array([index[str(s)] for s in trials["right_symbol"]], dtype=int)
    chose_left = np.array([str(s) == "left" for s in trials["response_side"]], dtype=bool)
    outcome = np.array([float(o) for o in trials["outcome"]], dtype=float)
    return ChoiceSequence(np.where(chose_left, left, right), np.where(chose_left, right, left), outcome, len(symbols))


def unit_number(participant_id: str, session_id: str) -> int:
    """Random-start seed integer of a recording: 100 x participant number + session number."""
    digits = lambda label: int("".join(ch for ch in str(label) if ch.isdigit()))  # noqa: E731
    return 100 * digits(participant_id) + digits(session_id)


def choice_arrays(trials: pd.DataFrame, symbols: Sequence[str]) -> dict[str, list]:
    """Per-trial left and right symbol indices, left-choice flags and outcomes, in row order."""
    index = {symbol: i for i, symbol in enumerate(symbols)}
    return {
        "left": [index[str(s)] for s in trials["left_symbol"]],
        "right": [index[str(s)] for s in trials["right_symbol"]],
        "chose_left": [str(s) == "left" for s in trials["response_side"]],
        "outcome": [float(o) for o in trials["outcome"]],
        "n_symbols": len(symbols),
    }


def negative_log_likelihood(parameters: np.ndarray, data: Mapping[str, list], model: str, initial_value: float) -> float:
    """Negative log likelihood -sum_t log P(choice_t) of the bounded one- or dual-rate Q-learning model.

    Q starts at ``initial_value`` for every symbol; P(left) = logistic(l) with l = beta (Q_left - Q_right),
    log P evaluated with ``numpy.logaddexp``. After outcome o (1 positive, 0 negative feedback) the chosen
    value is updated by Q_c <- Q_c + a delta, delta = o - Q_c; the dual-rate model uses a+ when delta >= 0
    and a- otherwise.
    """
    if model == "one_rate":
        alpha, beta = map(float, parameters)
        alpha_positive = alpha_negative = alpha
    else:
        alpha_positive, alpha_negative, beta = map(float, parameters)
    q = np.full(data["n_symbols"], initial_value, dtype=float)
    total = 0.0
    for left, right, chose_left, outcome in zip(data["left"], data["right"], data["chose_left"], data["outcome"]):
        logit_left = beta * (q[left] - q[right])
        if chose_left:
            total += float(np.logaddexp(0.0, -logit_left))
            chosen = left
        else:
            total += float(np.logaddexp(0.0, logit_left))
            chosen = right
        delta = outcome - q[chosen]
        if model == "one_rate":
            q[chosen] += alpha * delta
        else:
            q[chosen] += (alpha_positive if delta >= 0.0 else alpha_negative) * delta
    return float(total)


def fitted_trajectory(trials: pd.DataFrame, model: str, parameters: Sequence[float], settings: Mapping[str, Any]) -> pd.DataFrame:
    """Trialwise pre-choice values, chosen-option probability, signed PE and updated value."""
    symbols = {s: i for i, s in enumerate(settings["symbols"])}
    q = np.full(len(symbols), float(settings["initial_value"]), dtype=float)
    if model == "one_rate":
        alpha, beta = parameters
    elif model == "dual_rate":
        alpha_positive, alpha_negative, beta = parameters
    else:
        raise ValueError(model)
    rows = []
    for row in trials.itertuples(index=False):
        left, right = symbols[str(row.left_symbol)], symbols[str(row.right_symbol)]
        chose_left = str(row.response_side) == "left"
        chosen = left if chose_left else right
        unchosen = right if chose_left else left
        q_left, q_right = float(q[left]), float(q[right])
        q_chosen, q_unchosen = float(q[chosen]), float(q[unchosen])
        p_left = float(sps.logistic.cdf(float(beta * (q_left - q_right))))
        outcome = float(row.outcome)
        delta = outcome - q_chosen
        rate = float(alpha) if model == "one_rate" else float(alpha_positive if delta >= 0.0 else alpha_negative)
        q[chosen] += rate * delta
        rows.append(
            {
                "analysis_role": row.analysis_role,
                "participant_id": row.participant_id,
                "session_id": row.session_id,
                "training_trial_index": int(row.training_trial_index),
                "completed_trial_index": int(row.completed_trial_index),
                "feedback_onset_s": float(row.feedback_onset_s),
                "feedback_marker": int(row.feedback_marker),
                "feedback_valence": row.feedback_valence,
                "outcome": outcome,
                "stimulus_pair": row.stimulus_pair,
                "response_side": row.response_side,
                "chosen_symbol": row.chosen_symbol,
                "model": model,
                "Q_left_pre": q_left,
                "Q_right_pre": q_right,
                "Q_chosen_pre": q_chosen,
                "Q_unchosen_pre": q_unchosen,
                "chosen_probability": p_left if chose_left else 1.0 - p_left,
                "signed_PE": delta,
                "absolute_PE": abs(delta),
                "learning_rate_used": rate,
                "Q_chosen_post": float(q[chosen]),
            }
        )
    return pd.DataFrame(rows)


def fit_session(trials: pd.DataFrame, model: str, settings: Mapping[str, Any], fit_settings: Mapping[str, Any],
                seed: Any = None) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Multistart fit of one session's choices with the procedure ``fit_settings`` (``choice_fit.procedure_settings``).

    By default L-BFGS-B within box bounds from a fixed grid of starts, keeping the start with the lowest NLL
    (ties: first start). AIC = 2k + 2 NLL, BIC = k log n + 2 NLL; random-choice null NLL0 = n log 2 (k = 0);
    McFadden pseudo-R^2 = 1 - NLL/NLL0; near-bound flags mark estimates within ``near_bound_fraction`` of the
    bound width. Returns the fit row, :func:`fitted_trajectory` at the estimates, and one row per start
    (start_index from 1).
    """
    names = parameter_names(model)
    keys = {"analysis_role": str(trials["analysis_role"].iloc[0]), "participant_id": str(trials["participant_id"].iloc[0]),
            "session_id": str(trials["session_id"].iloc[0])}
    result = choice_fit.fit_choices(choice_sequence(trials, settings["symbols"]), FIT_MODEL[model], fit_settings, seed=seed)
    table = result["starts"]
    fit_names = choice_fit.parameter_names(FIT_MODEL[model])
    start_rows = []
    for row in table.itertuples(index=False):
        start = {**keys, "model": model, "start_index": int(row.start_index) + 1, "optimizer_success": bool(row.optimizer_success),
                 "finite_solution": bool(row.finite_result),
                 "negative_log_likelihood": float(row.final_negative_log_likelihood) if row.finite_result else math.nan,
                 "iterations": int(row.optimizer_iterations), "function_evaluations": int(row.optimizer_function_evaluations),
                 "message": str(row.optimizer_message)}
        start.update({name: float(getattr(row, f"final_{fit_name}")) for name, fit_name in zip(names, fit_names)})
        start["objective"] = float(row.final_objective)
        start_rows.append(start)
    parameters = tuple(float(result["parameters"][fit_name]) for fit_name in fit_names)
    best_nll = float(result["negative_log_likelihood"])
    n, k = int(len(trials)), len(names)
    null_nll = float(n * math.log(2.0))
    aic, bic = float(2.0 * k + 2.0 * best_nll), float(k * math.log(n) + 2.0 * best_nll)
    fit = {**keys, "model": model, "n_trials": n, "n_parameters": k, "negative_log_likelihood": best_nll, "log_likelihood": -best_nll,
           "AIC": aic, "BIC": bic, "null_negative_log_likelihood": null_nll, "null_AIC": float(2.0 * null_nll), "null_BIC": float(2.0 * null_nll),
           "McFadden_pseudo_R2_vs_random_choice": float(1.0 - best_nll / null_nll),
           "AIC_improvement_vs_random_choice": float(2.0 * null_nll - aic), "BIC_improvement_vs_random_choice": float(2.0 * null_nll - bic),
           "best_start_index": int(result["best_start_index"]) + 1, "optimizer_success": bool(result["best_optimizer_success"]),
           "optimizer_message": str(result["optimizer_message"]),
           "iterations": int(table["optimizer_iterations"].iloc[result["best_start_index"]]),
           "function_evaluations": int(table["optimizer_function_evaluations"].iloc[result["best_start_index"]]),
           "starts_requested": int(result["n_starts"]), "finite_starts": int(result["n_finite_starts"])}
    bounds = [tuple(float(v) for v in fit_settings["bounds"]["alpha"])] * (k - 1) + [tuple(float(v) for v in fit_settings["bounds"]["beta"])] \
        if "bounds" in fit_settings else [(0.0, 1.0)] * (k - 1) + [(0.0, math.inf)]
    fraction = float(settings["fit"]["near_bound_fraction"])
    for name, value, bound in zip(names, parameters, bounds):
        fit[name] = value
        margin = fraction * (bound[1] - bound[0])
        fit[f"{name}_near_lower_bound"] = bool(value <= bound[0] + margin)
        fit[f"{name}_near_upper_bound"] = bool(value >= bound[1] - margin)
    fit.update({"procedure": result["procedure"], "objective": float(result["objective"]), "n_near_optimal_starts": int(result["n_near_optimal_starts"]),
                "single_start_optimum": bool(result["single_start_optimum"]), "any_practical_boundary": bool(result["any_practical_boundary"])})
    return fit, fitted_trajectory(trials, model, parameters, settings), pd.DataFrame(start_rows)


def _fit_session_task(task: tuple) -> tuple:
    return fit_session(*task)


def fit_sessions(model_trials: pd.DataFrame, settings: Mapping[str, Any], fit_settings: Mapping[str, Any], seed: int | None = None,
                 model_codes: Mapping[str, int] | None = None, workers: int = 1) -> dict[str, pd.DataFrame]:
    """Fit both models to every session (sorted by participant and session; trials by training index).

    Random starts per session and model come from
    ``default_rng(SeedSequence([seed, unit_number, model_codes[model]]))`` (codes keyed by
    one_rate / separate_rate), so results do not depend on ``workers``. Method 'hierarchical'
    is handled by :func:`fit_sessions_hierarchical`. Returns fits_long (one row per session and
    model), latents_long (trajectory rows) and starts (one row per start).
    """
    if fit_settings.get("method") == "hierarchical":
        return fit_sessions_hierarchical(model_trials, settings, fit_settings, seed, model_codes, workers)
    tasks = []
    for (pid, sid), session in model_trials.groupby(SESSION, sort=True):
        session = session.sort_values("training_trial_index").reset_index(drop=True)
        for model in ("one_rate", "dual_rate"):
            unit_seed = None if seed is None else np.random.SeedSequence([int(seed), unit_number(pid, sid), int(model_codes[FIT_MODEL[model]])])
            tasks.append((session, model, settings, fit_settings, unit_seed))
    results = ordered_map(_fit_session_task, tasks, workers)
    fits, latents, starts = zip(*results)
    return {"fits_long": pd.DataFrame(list(fits)), "latents_long": pd.concat(latents, ignore_index=True), "starts": pd.concat(starts, ignore_index=True)}


def fit_sessions_hierarchical(model_trials: pd.DataFrame, settings: Mapping[str, Any], fit_settings: Mapping[str, Any], seed: int,
                              model_codes: Mapping[str, int], workers: int = 1) -> dict[str, pd.DataFrame]:
    """Hierarchical fits of both models with one population prior per analysis role (cohort).

    Sessions are first fitted with ``fit_settings['initial_settings']`` (bounded maximum likelihood), then
    refitted under the prior initialised from those fits (``fbeeg.hierarchical_fit``). fits_long has the
    columns of the other procedures (EM iterations as ``iterations``, final E-step starts as ``starts_requested``
    and ``finite_starts``, near-bound flags from the initialising bounds); starts holds the initialising fits'
    starts; the population estimates and EM trace are added.
    """
    from fbeeg import hierarchical_fit

    initial = fit_sessions(model_trials, settings, fit_settings["initial_settings"], seed, model_codes, workers)
    sessions = {key: s.sort_values("training_trial_index").reset_index(drop=True) for key, s in model_trials.groupby(SESSION, sort=True)}
    groups: dict[str, list] = {}
    for (pid, sid), session in sessions.items():
        role = str(session["analysis_role"].iloc[0])
        groups.setdefault(role, []).append({"ids": {"participant_id": str(pid), "session_id": str(sid)}, "number": unit_number(pid, sid),
                                            "sequence": choice_sequence(session, settings["symbols"])})
    estimates = {}
    fits_long = initial["fits_long"]
    for role, units in groups.items():
        for model in ("one_rate", "dual_rate"):
            rows = fits_long.loc[fits_long["model"].eq(model)].set_index(["participant_id", "session_id"])
            keys = [(u["ids"]["participant_id"], u["ids"]["session_id"]) for u in units]
            estimates[(role, FIT_MODEL[model])] = rows.loc[keys, parameter_names(model)].to_numpy(float)
    choice_section = {**{k: v for k, v in fit_settings.items() if k not in ("procedure", "initial_settings")},
                      "procedures": {fit_settings["procedure"]: {k: v for k, v in fit_settings.items() if k != "initial_settings"}}}
    result = hierarchical_fit.fit_groups(groups, estimates, choice_section, int(seed), procedure=fit_settings["procedure"], workers=workers)
    fits = result["fits"]
    bounds = fit_settings["initial_bounds"]
    fraction = float(settings["fit"]["near_bound_fraction"])
    population = result["population"]
    out, latents = [], []
    for (pid, sid), session in sessions.items():
        for model in ("one_rate", "dual_rate"):
            names = parameter_names(model)
            row = fits.loc[fits["participant_id"].eq(str(pid)) & fits["session_id"].eq(str(sid)) & fits["model"].eq(FIT_MODEL[model])].iloc[0]
            role = str(session["analysis_role"].iloc[0])
            em = population.loc[population["prior_group"].eq(role) & population["model"].eq(FIT_MODEL[model])].iloc[0]
            parameters = tuple(float(row[c]) for c in choice_fit.parameter_names(FIT_MODEL[model]))
            nll, n, k = float(row["negative_log_likelihood"]), int(len(session)), len(names)
            null_nll = float(n * math.log(2.0))
            aic, bic = float(2.0 * k + 2.0 * nll), float(k * math.log(n) + 2.0 * nll)
            fit = {"analysis_role": role, "participant_id": str(pid), "session_id": str(sid), "model": model, "n_trials": n, "n_parameters": k,
                   "negative_log_likelihood": nll, "log_likelihood": -nll, "AIC": aic, "BIC": bic, "null_negative_log_likelihood": null_nll,
                   "null_AIC": float(2.0 * null_nll), "null_BIC": float(2.0 * null_nll), "McFadden_pseudo_R2_vs_random_choice": float(1.0 - nll / null_nll),
                   "AIC_improvement_vs_random_choice": float(2.0 * null_nll - aic), "BIC_improvement_vs_random_choice": float(2.0 * null_nll - bic),
                   "best_start_index": -1, "optimizer_success": bool(row["best_optimizer_success"]), "optimizer_message": "empirical-Bayes EM",
                   "iterations": int(em["iterations"]), "function_evaluations": -1, "starts_requested": int(row["n_starts"]), "finite_starts": int(row["n_starts"])}
            for name, value, bound in zip(names, parameters, [tuple(bounds["alpha"])] * (k - 1) + [tuple(bounds["beta"])]):
                fit[name] = value
                margin = fraction * (float(bound[1]) - float(bound[0]))
                fit[f"{name}_near_lower_bound"] = bool(value <= float(bound[0]) + margin)
                fit[f"{name}_near_upper_bound"] = bool(value >= float(bound[1]) - margin)
            fit.update({"procedure": fit_settings["procedure"], "objective": float(row["objective"]), "n_near_optimal_starts": int(row["n_near_optimal_starts"]),
                        "single_start_optimum": bool(row["single_start_optimum"]), "any_practical_boundary": bool(row["any_practical_boundary"]),
                        "em_converged": bool(em["converged"])})
            out.append(fit)
            latents.append(fitted_trajectory(session, model, parameters, settings))
    return {"fits_long": pd.DataFrame(out), "latents_long": pd.concat(latents, ignore_index=True), "starts": initial["starts"],
            "hierarchical_population": population, "hierarchical_trace": result["trace"]}


FIT_KEYS = ["analysis_role", "participant_id", "session_id", "n_trials"]
FIT_COLUMNS = ["negative_log_likelihood", "log_likelihood", "AIC", "BIC", "null_negative_log_likelihood", "null_AIC", "null_BIC",
               "McFadden_pseudo_R2_vs_random_choice", "AIC_improvement_vs_random_choice", "BIC_improvement_vs_random_choice",
               "best_start_index", "optimizer_success", "optimizer_message", "iterations", "function_evaluations", "starts_requested",
               "finite_starts"]


def session_fit_table(fits_long: pd.DataFrame) -> pd.DataFrame:
    """One row per session with both models' fits side by side (suffixes _one_rate, _dual_rate).

    Adds dual-minus-one AIC and BIC and the model each criterion prefers (dual rate when negative).
    """
    wide = []
    for model in ("one_rate", "dual_rate"):
        names = parameter_names(model)
        flags = [f"{name}_near_{side}_bound" for name in names for side in ("lower", "upper")]
        columns = FIT_KEYS + FIT_COLUMNS + names + flags
        frame = fits_long.loc[fits_long["model"].eq(model), columns]
        wide.append(frame.rename(columns={c: f"{c}_{model}" for c in columns if c not in FIT_KEYS}))
    table = wide[0].merge(wide[1], on=FIT_KEYS, validate="one_to_one")
    table["dual_minus_one_AIC"] = pd.to_numeric(table["AIC_dual_rate"]) - pd.to_numeric(table["AIC_one_rate"])
    table["dual_minus_one_BIC"] = pd.to_numeric(table["BIC_dual_rate"]) - pd.to_numeric(table["BIC_one_rate"])
    table["AIC_preferred_model"] = np.where(table["dual_minus_one_AIC"] < 0.0, "dual_rate", "one_rate")
    table["BIC_preferred_model"] = np.where(table["dual_minus_one_BIC"] < 0.0, "dual_rate", "one_rate")
    return table


def model_selection_summary(fit_table: pd.DataFrame, cohorts: Sequence[str]) -> pd.DataFrame:
    """Per cohort: median parameters and pseudo-R^2, BIC-preferred session counts, median dual-minus-one BIC."""
    rows = []
    for cohort in cohorts:
        f = fit_table.loc[fit_table["analysis_role"].eq(cohort)]
        median = lambda column: float(pd.to_numeric(f[column]).median())  # noqa: E731
        rows.append({"analysis_role": cohort, "n_sessions": len(f), "one_rate_median_alpha": median("alpha_one_rate"),
                     "one_rate_median_beta": median("beta_one_rate"),
                     "one_rate_median_pseudo_R2": median("McFadden_pseudo_R2_vs_random_choice_one_rate"),
                     "dual_rate_median_alpha_positive": median("alpha_positive_dual_rate"),
                     "dual_rate_median_alpha_negative": median("alpha_negative_dual_rate"), "dual_rate_median_beta": median("beta_dual_rate"),
                     "dual_rate_BIC_preferred_sessions": int(f["BIC_preferred_model"].eq("dual_rate").sum()),
                     "one_rate_BIC_preferred_sessions": int(f["BIC_preferred_model"].eq("one_rate").sum()),
                     "median_dual_minus_one_BIC": median("dual_minus_one_BIC")})
    return pd.DataFrame(rows)


LATENT_KEYS = ["analysis_role", "participant_id", "session_id", "training_trial_index", "completed_trial_index", "feedback_onset_s",
               "feedback_marker", "feedback_valence", "outcome", "stimulus_pair", "response_side", "chosen_symbol"]


def trialwise_latents(latents_long: pd.DataFrame) -> pd.DataFrame:
    """One row per model trial with both models' trajectory columns (suffixes _one_rate, _dual_rate)."""
    one = latents_long.loc[latents_long["model"].eq("one_rate")].copy()
    dual = latents_long.loc[latents_long["model"].eq("dual_rate")].copy()
    return one.merge(dual, on=LATENT_KEYS, how="inner", validate="one_to_one", suffixes=("_one_rate", "_dual_rate"))


def within_session_z(frame: pd.DataFrame, column: str) -> np.ndarray:
    """(x - session mean) / session SD (ddof 1) for each participant-session; raises if an SD is not positive."""
    out = np.full(len(frame), np.nan, dtype=float)
    for _, index in frame.groupby(SESSION, sort=True).groups.items():
        rows = np.asarray(list(index), dtype=int)
        values = pd.to_numeric(frame.loc[rows, column], errors="raise").to_numpy(float)
        sd = float(np.std(values, ddof=1))
        if not np.isfinite(sd) or sd <= TINY:
            raise RuntimeError(f"Cannot standardize {column} within a session.")
        out[rows] = (values - np.mean(values)) / sd
    return out


def align_retained_trials(labels: pd.DataFrame, latents: pd.DataFrame, settings: Mapping[str, Any]) -> pd.DataFrame:
    """Attach the trialwise latents to the retained EEG trials (left join in label order).

    Matched on participant, session and feedback onset rounded to ``onset_decimals``; raises unless every
    retained trial matches with agreeing marker, valence and cohort. Adds negative_indicator and the
    within-session z-scores of both signed PEs; overlapping columns get suffixes _label and _model, and
    analysis_role, feedback_marker and feedback_valence are taken from the labels.
    """
    decimals = int(settings["onset_decimals"])
    labels = labels.copy()
    latents = latents.copy()
    labels["onset_key"] = pd.to_numeric(labels["feedback_onset_s"], errors="raise").round(decimals)
    latents["onset_key"] = pd.to_numeric(latents["feedback_onset_s"], errors="raise").round(decimals)
    keys = SESSION + ["onset_key"]
    if labels.duplicated(keys).any() or latents.duplicated(keys).any():
        raise RuntimeError("Retained-trial or latent onset keys are not unique.")
    retained = labels.merge(latents, on=keys, how="left", validate="one_to_one", suffixes=("_label", "_model"), indicator=True)
    if not retained["_merge"].eq("both").all():
        raise RuntimeError(f"Unmatched retained trials: {retained['_merge'].value_counts().to_dict()}")
    agree = {
        "feedback_marker": np.array_equal(pd.to_numeric(retained["feedback_marker_label"]).to_numpy(int),
                                          pd.to_numeric(retained["feedback_marker_model"]).to_numpy(int)),
        "feedback_valence": np.array_equal(retained["feedback_valence_label"].astype(str).to_numpy(),
                                           retained["feedback_valence_model"].astype(str).to_numpy()),
        "analysis_role": np.array_equal(retained["analysis_role_label"].astype(str).to_numpy(), retained["analysis_role_model"].astype(str).to_numpy()),
    }
    if not all(agree.values()):
        raise RuntimeError(f"Retained trials and reconstructed trials disagree: {agree}")
    retained["analysis_role"] = retained["analysis_role_label"]
    retained["feedback_marker"] = pd.to_numeric(retained["feedback_marker_label"]).astype(int)
    retained["feedback_valence"] = retained["feedback_valence_label"]
    retained["negative_indicator"] = retained["feedback_valence"].eq("negative").astype(int)
    for column in settings["pe_columns"].values():
        retained[column] = pd.to_numeric(retained[column])
    for column in settings["pe_columns"].values():
        retained[f"{column}_within_session_z"] = within_session_z(retained, column)
    return retained.drop(columns=["_merge"])


def correlation(x: np.ndarray, y: np.ndarray) -> float:
    """Pearson r over pairs finite in both x and y.

    NaN with fewer than 3 pairs or when an SD (ddof 0) is at most the smallest normal float.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    valid = np.isfinite(x) & np.isfinite(y)
    if valid.sum() < 3:
        return math.nan
    x, y = x[valid], y[valid]
    if np.std(x) <= TINY or np.std(y) <= TINY:
        return math.nan
    return float(np.corrcoef(x, y)[0, 1])


def vif(r: float) -> float:
    """Two-predictor variance inflation factor 1 / (1 - r^2).

    Infinite when 1 - r^2 is at most the smallest normal float.
    """
    if not np.isfinite(r):
        return math.nan
    denominator = 1.0 - r ** 2
    return math.inf if denominator <= TINY else float(1.0 / denominator)


def vif_class(value: float, classes: Mapping[str, float]) -> str:
    """'severe', 'high', 'moderate' or 'low' by the thresholds in ``classes``."""
    if not np.isfinite(value):
        return "nonfinite_or_perfect_collinearity"
    for name in ("severe", "high", "moderate"):
        if value >= float(classes[name]):
            return name
    return "low"


def session_codes(frame: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Integer code of each row's participant-session, in sorted order of 'participant::session' labels."""
    labels = frame["participant_id"].astype(str) + "::" + frame["session_id"].astype(str)
    levels = sorted(labels.unique())
    mapping = {level: i for i, level in enumerate(levels)}
    return labels.map(mapping).to_numpy(int), levels


def predictor_geometry(retained: pd.DataFrame, cohorts: Sequence[str], settings: Mapping[str, Any]) -> dict[str, pd.DataFrame]:
    """Valence-PE predictor geometry per cohort and PE model.

    Returns ``sessions`` (per session: negative-feedback fraction, r(valence, PE), VIF, PE summary),
    ``summary`` (pooled r and VIF; r and VIF after removing session means, the variation used by session
    fixed effects; condition number of Z'Z for the two within-session predictors scaled to unit SD, ddof 0)
    and ``distributions`` (PE quantiles by feedback valence).
    """
    classes = settings["vif_classes"]
    session_rows, summary_rows, distribution_rows = [], [], []
    for cohort in cohorts:
        frame = retained.loc[retained["analysis_role"].eq(cohort)].copy()
        for model, pe_column in settings["pe_columns"].items():
            for (participant, session), s in frame.groupby(SESSION, sort=True):
                valence = pd.to_numeric(s["negative_indicator"]).to_numpy(float)
                pe = pd.to_numeric(s[pe_column]).to_numpy(float)
                r = correlation(valence, pe)
                session_rows.append({"analysis_role": cohort, "participant_id": participant, "session_id": session, "model": model,
                                     "n_retained_trials": len(s), "negative_feedback_fraction": float(np.mean(valence)),
                                     "valence_signed_PE_correlation": r, "VIF": vif(r), "VIF_classification": vif_class(vif(r), classes),
                                     "signed_PE_mean": float(np.mean(pe)), "signed_PE_SD": float(np.std(pe, ddof=1)),
                                     "signed_PE_min": float(np.min(pe)), "signed_PE_max": float(np.max(pe))})
            codes, levels = session_codes(frame)
            valence = pd.to_numeric(frame["negative_indicator"]).to_numpy(float)
            pe = pd.to_numeric(frame[pe_column]).to_numpy(float)
            r_pooled = correlation(valence, pe)
            valence_within = demean_by_group(valence, codes)
            pe_within = demean_by_group(pe, codes)
            r_within = correlation(valence_within, pe_within)
            z = np.column_stack([valence_within / np.std(valence_within, ddof=0), pe_within / np.std(pe_within, ddof=0)])
            summary_rows.append({"analysis_role": cohort, "model": model, "n_sessions": len(levels), "n_retained_trials": len(frame),
                                 "raw_pooled_valence_signed_PE_correlation": r_pooled, "raw_pooled_VIF": vif(r_pooled),
                                 "fixed_effects_relevant_within_session_correlation": r_within, "fixed_effects_relevant_VIF": vif(r_within),
                                 "VIF_classification": vif_class(vif(r_within), classes),
                                 "standardized_within_session_design_condition_number": float(np.linalg.cond(z.T @ z))})
            for valence_name, v in frame.groupby("feedback_valence", sort=True):
                values = pd.to_numeric(v[pe_column]).to_numpy(float)
                distribution_rows.append({"analysis_role": cohort, "model": model, "feedback_valence": valence_name, "n_trials": len(values),
                                          "mean_signed_PE": float(np.mean(values)), "SD_signed_PE": float(np.std(values, ddof=1)),
                                          "minimum": float(np.min(values)), "q025": float(np.quantile(values, 0.025)),
                                          "q25": float(np.quantile(values, 0.25)), "median": float(np.median(values)),
                                          "q75": float(np.quantile(values, 0.75)), "q975": float(np.quantile(values, 0.975)),
                                          "maximum": float(np.max(values))})
    return {"sessions": pd.DataFrame(session_rows), "summary": pd.DataFrame(summary_rows), "distributions": pd.DataFrame(distribution_rows)}


def scaled_design(frame: pd.DataFrame, pe_column: str) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Within-session-centred [valence indicator, signed PE], each divided by its SD (ddof 0) over the cohort.

    Returns the n x 2 design, the session code of each row and the session labels.
    """
    codes, levels = session_codes(frame)
    valence = demean_by_group(pd.to_numeric(frame["negative_indicator"]).to_numpy(float), codes)
    pe = demean_by_group(pd.to_numeric(frame[pe_column]).to_numpy(float), codes)
    valence_scale, pe_scale = float(np.std(valence, ddof=0)), float(np.std(pe, ddof=0))
    if valence_scale <= 0.0 or pe_scale <= 0.0:
        raise RuntimeError("Design predictors have zero within-session variance.")
    return np.column_stack([valence / valence_scale, pe / pe_scale]), codes, levels


def within_session_cr1(x: np.ndarray, y: np.ndarray, codes: np.ndarray, level: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Least squares of the session-centred outcome on within-session predictors with CR1 errors.

    b = (X'X)^-1 X' y_w; V = c (X'X)^-1 [sum_g s_g s_g'] (X'X)^-1 with scores
    s_g = X_g' e_g and c = G/(G-1) (n-1)/(n-k), k = number of predictors;
    interval b +/- t_{G-1} SE. Returns b, SE, lower and upper bounds.
    """
    y_within = demean_by_group(y, codes)
    xtx_inverse = np.linalg.inv(x.T @ x)
    beta = xtx_inverse @ (x.T @ y_within)
    residual = y_within - x @ beta
    clusters = np.unique(codes)
    k = x.shape[1]
    meat = np.zeros((k, k), dtype=float)
    for cluster in clusters:
        mask = codes == cluster
        score = x[mask].T @ residual[mask]
        meat += np.outer(score, score)
    n, g = len(y_within), len(clusters)
    covariance = (g / (g - 1.0)) * ((n - 1.0) / (n - k)) * xtx_inverse @ meat @ xtx_inverse
    se = np.sqrt(np.clip(np.diag(covariance), 0.0, None))
    critical = float(sps.t.ppf(stats.central_probabilities(level)[1], df=g - 1))
    return beta, se, beta - critical * se, beta + critical * se


def least_squares_bic(y: np.ndarray, design: np.ndarray) -> float:
    """BIC = n log(RSS/n) + k log n of a least-squares fit; RSS floored at the smallest normal float."""
    beta = np.linalg.lstsq(design, y, rcond=None)[0]
    residual = y - design @ beta
    rss = max(float(np.dot(residual, residual)), TINY)
    n, k = len(y), design.shape[1]
    return float(n * math.log(rss / n) + k * math.log(n))


def population_recovery(retained: pd.DataFrame, cohorts: Sequence[str], settings: Mapping[str, Any]) -> pd.DataFrame:
    """Population simulations on each cohort's observed design.

    One generator (``population.seed``) is used for all cohorts, scenarios and
    replicates in that order; each replicate draws session intercepts ~ N(0, 1)
    and then trial noise ~ N(0, 1). Each replicate reports the CR1 fit of the
    joint model, interval coverage, sign agreement and the BIC of the
    valence-only, PE-only and joint models (winner = lowest BIC).
    """
    recovery = settings["recovery"]
    population = recovery["population"]
    pe_column = settings["pe_columns"][recovery["pe_model"]]
    level = float(recovery["confidence_level"])
    rng = np.random.default_rng(int(population["seed"]))
    rows = []
    for cohort in cohorts:
        x, codes, levels = scaled_design(retained.loc[retained["analysis_role"].eq(cohort)].copy(), pe_column)
        for scenario, coefficients in population["scenarios"].items():
            truth = np.asarray(coefficients, dtype=float)
            for replicate in range(1, int(population["replicates"]) + 1):
                intercepts = rng.normal(0.0, 1.0, size=len(levels))
                noise = rng.normal(0.0, 1.0, size=len(x))
                y = x @ truth + intercepts[codes] + noise
                y_within = demean_by_group(y, codes)
                beta, se, lower, upper = within_session_cr1(x, y, codes, level)
                bics = {"valence_only": least_squares_bic(y_within, x[:, [0]]), "signed_PE_only": least_squares_bic(y_within, x[:, [1]]),
                        "joint": least_squares_bic(y_within, x)}
                rows.append({"analysis_role": cohort, "scenario": scenario, "replicate": replicate, "n_sessions": len(levels), "n_trials": len(x),
                             "true_valence_coefficient": float(truth[0]), "true_signed_PE_coefficient": float(truth[1]),
                             "estimated_valence_coefficient": float(beta[0]), "estimated_signed_PE_coefficient": float(beta[1]),
                             "valence_CR1_SE": float(se[0]), "signed_PE_CR1_SE": float(se[1]),
                             "valence_CI_lower": float(lower[0]), "valence_CI_upper": float(upper[0]),
                             "signed_PE_CI_lower": float(lower[1]), "signed_PE_CI_upper": float(upper[1]),
                             "valence_CI_covers_truth": bool(lower[0] <= truth[0] <= upper[0]),
                             "signed_PE_CI_covers_truth": bool(lower[1] <= truth[1] <= upper[1]),
                             "valence_sign_correct": bool(truth[0] == 0.0 or np.sign(beta[0]) == np.sign(truth[0])),
                             "signed_PE_sign_correct": bool(truth[1] == 0.0 or np.sign(beta[1]) == np.sign(truth[1])),
                             "BIC_valence_only": bics["valence_only"], "BIC_signed_PE_only": bics["signed_PE_only"], "BIC_joint": bics["joint"],
                             "BIC_winner": min(bics, key=bics.get)})
    return pd.DataFrame(rows)


def summarize_population_recovery(replicates: pd.DataFrame, settings: Mapping[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Coefficient recovery and BIC model-selection rates per cohort and scenario.

    Recovery: mean, bias, RMSE, mean CR1 SE, interval coverage, sign accuracy and estimate quantiles.
    """
    correct = settings["recovery"]["population"]["correct_model"]
    coefficient_rows, selection_rows = [], []
    for (cohort, scenario), frame in replicates.groupby(["analysis_role", "scenario"], sort=True):
        for predictor, prefix in (("valence", "valence"), ("signed_PE", "signed_PE")):
            truth = float(frame[f"true_{prefix}_coefficient"].iloc[0])
            estimates = pd.to_numeric(frame[f"estimated_{prefix}_coefficient"]).to_numpy(float)
            coefficient_rows.append({"analysis_role": cohort, "scenario": scenario, "predictor": predictor, "true_coefficient": truth,
                                     "mean_estimate": float(np.mean(estimates)), "bias": float(np.mean(estimates) - truth),
                                     "RMSE": float(np.sqrt(np.mean((estimates - truth) ** 2))),
                                     "mean_CR1_SE": float(pd.to_numeric(frame[f"{prefix}_CR1_SE"]).mean()),
                                     "CI_coverage": float(frame[f"{prefix}_CI_covers_truth"].astype(bool).mean()),
                                     "sign_accuracy": float(frame[f"{prefix}_sign_correct"].astype(bool).mean()),
                                     "estimate_q025": float(np.quantile(estimates, 0.025)), "estimate_median": float(np.median(estimates)),
                                     "estimate_q975": float(np.quantile(estimates, 0.975))})
        winner = correct[scenario]
        shares = frame["BIC_winner"].value_counts(normalize=True)
        selection_rows.append({"analysis_role": cohort, "scenario": scenario, "correct_population_model": winner,
                               "correct_model_selection_rate": float(frame["BIC_winner"].eq(winner).mean()),
                               "valence_only_selection_rate": float(shares.get("valence_only", 0.0)),
                               "signed_PE_only_selection_rate": float(shares.get("signed_PE_only", 0.0)),
                               "joint_selection_rate": float(shares.get("joint", 0.0))})
    return pd.DataFrame(coefficient_rows), pd.DataFrame(selection_rows)


def participant_recovery(retained: pd.DataFrame, cohorts: Sequence[str], settings: Mapping[str, Any]) -> pd.DataFrame:
    """Participant-level simulations on each cohort's observed design.

    For each cohort, source predictor (valence, then PE) and replicate, session
    slopes are drawn ~ N(0, slope_sd) and centred; each session's outcome is
    slope x source predictor + N(0, 1) noise (drawn session by session) and is
    regressed on both within-session predictors by the pseudo-inverse (no
    intercept). Reports r(true, estimated source slope), r(true slope,
    estimated other slope), RMSE of the source slope and RMS of the other slope.
    One generator (``participant.seed``) is used throughout.
    """
    recovery = settings["recovery"]
    sd = float(recovery["participant"]["slope_sd"])
    pe_column = settings["pe_columns"][recovery["pe_model"]]
    rng = np.random.default_rng(int(recovery["participant"]["seed"]))
    rows = []
    for cohort in cohorts:
        x, codes, levels = scaled_design(retained.loc[retained["analysis_role"].eq(cohort)].copy(), pe_column)
        designs = [(x[codes == c], np.linalg.pinv(x[codes == c])) for c in range(len(levels))]
        for source, source_index in (("valence", 0), ("signed_PE", 1)):
            other_index = 1 - source_index
            for replicate in range(1, int(recovery["participant"]["replicates"]) + 1):
                slopes = rng.normal(0.0, sd, size=len(levels))
                slopes -= np.mean(slopes)
                estimated_source = np.empty(len(levels), dtype=float)
                estimated_other = np.empty(len(levels), dtype=float)
                for c, (x_session, estimator) in enumerate(designs):
                    noise = rng.normal(0.0, 1.0, size=len(x_session))
                    b = estimator @ (slopes[c] * x_session[:, source_index] + noise)
                    estimated_source[c], estimated_other[c] = b[source_index], b[other_index]
                rows.append({"analysis_role": cohort, "true_individual_difference_source": source, "replicate": replicate,
                             "n_sessions": len(levels), "true_slope_SD": sd,
                             "true_estimated_source_slope_correlation": correlation(slopes, estimated_source),
                             "true_other_predictor_slope_leakage_correlation": correlation(slopes, estimated_other),
                             "source_slope_RMSE": float(np.sqrt(np.mean((estimated_source - slopes) ** 2))),
                             "other_slope_RMS": float(np.sqrt(np.mean(estimated_other ** 2)))})
    return pd.DataFrame(rows)


def summarize_participant_recovery(replicates: pd.DataFrame, settings: Mapping[str, Any]) -> pd.DataFrame:
    """Participant-level recovery summary per cohort and source predictor.

    Mean, median and 2.5/97.5% quantiles of the recovery correlation, fraction above the recovery
    threshold, leakage mean and median, mean source RMSE and mean other-slope RMS.
    """
    threshold = float(settings["recovery"]["participant"]["recovery_threshold"])
    rows = []
    for (cohort, source), frame in replicates.groupby(["analysis_role", "true_individual_difference_source"], sort=True):
        r = pd.to_numeric(frame["true_estimated_source_slope_correlation"]).to_numpy(float)
        leakage = pd.to_numeric(frame["true_other_predictor_slope_leakage_correlation"]).to_numpy(float)
        rows.append({"analysis_role": cohort, "true_individual_difference_source": source, "replicates": len(frame),
                     "recovery_correlation_mean": float(np.mean(r)), "recovery_correlation_median": float(np.median(r)),
                     "recovery_correlation_q025": float(np.quantile(r, 0.025)), "recovery_correlation_q975": float(np.quantile(r, 0.975)),
                     "recovery_threshold": threshold, "fraction_recovery_correlation_above_threshold": float(np.mean(r > threshold)),
                     "leakage_correlation_mean": float(np.mean(leakage)), "leakage_correlation_median": float(np.median(leakage)),
                     "source_slope_RMSE_mean": float(pd.to_numeric(frame["source_slope_RMSE"]).mean()),
                     "other_slope_RMS_mean": float(pd.to_numeric(frame["other_slope_RMS"]).mean())})
    return pd.DataFrame(rows)


def event_sessions(sessions: pd.DataFrame, cohorts: Sequence[str]) -> pd.DataFrame:
    """Recordings to reconstruct, in cohort order then by participant and session; raises on duplicates."""
    out = []
    for cohort in cohorts:
        frame = sessions.loc[sessions["analysis_role"].eq(cohort), ["analysis_role", "participant_id", "session_id"]].copy()
        if frame.duplicated(SESSION).any():
            raise RuntimeError(f"Duplicate participant-session rows in {cohort}.")
        out.append(frame.sort_values(SESSION).reset_index(drop=True))
    return pd.concat(out, ignore_index=True)


def run_external_behavior(
    training: pd.DataFrame,
    labels: pd.DataFrame,
    cohorts: Sequence[str],
    settings: Mapping[str, Any],
    fit_settings: Mapping[str, Any],
    seed: int | None = None,
    model_codes: Mapping[str, int] | None = None,
    workers: int = 1,
) -> dict[str, pd.DataFrame]:
    """All behavioral result tables from reconstructed training trials and retained EEG trial labels.

    ``training`` comes from :mod:`fbeeg.task_events`; ``labels`` holds the retained EEG trials
    (analysis_role, participant_id, session_id, pooled_event_index, feedback_onset_s, feedback_marker,
    feedback_valence) read as text, in file order; ``settings`` is the ``external_behavior`` section of
    analysis.yaml; ``cohorts`` are in reporting order. See :func:`fit_sessions` for the fitting arguments.
    """
    model_trials = training.loc[training["model_included"].eq(True)].copy()
    model_trials["outcome"] = pd.to_numeric(model_trials["outcome"], errors="raise")
    if not model_trials["response_label_matches_reconstruction"].astype(bool).all():
        raise RuntimeError("Recorded and reconstructed response correctness disagree.")
    fitted = fit_sessions(model_trials, settings, fit_settings, seed, model_codes, workers)
    fit_table = session_fit_table(fitted["fits_long"])
    latents = trialwise_latents(fitted["latents_long"])
    if len(latents) != len(model_trials):
        raise RuntimeError("One- and dual-rate trajectories do not align.")
    labels = labels.copy()
    labels["feedback_onset_s"] = pd.to_numeric(labels["feedback_onset_s"], errors="raise")
    labels["feedback_marker"] = pd.to_numeric(labels["feedback_marker"], errors="raise").astype(int)
    retained = align_retained_trials(labels, latents, settings)
    geometry = predictor_geometry(retained, cohorts, settings)
    population = population_recovery(retained, cohorts, settings)
    population_coefficients, population_selection = summarize_population_recovery(population, settings)
    participant = participant_recovery(retained, cohorts, settings)
    return {
        "fits_long": fitted["fits_long"], "fits": fit_table, "optimizer_starts": fitted["starts"],
        "model_selection": model_selection_summary(fit_table, cohorts), "latents": latents,
        "retained_trials": retained, "session_geometry": geometry["sessions"], "geometry": geometry["summary"],
        "pe_distributions": geometry["distributions"], "population_replicates": population,
        "population_coefficients": population_coefficients, "population_selection": population_selection,
        "participant_replicates": participant, "participant_recovery": summarize_participant_recovery(participant, settings),
        **{name: fitted[name] for name in ("hierarchical_population", "hierarchical_trace") if name in fitted},
    }
