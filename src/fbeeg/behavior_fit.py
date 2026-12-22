"""Training-phase choice sequences and multistart Nelder-Mead maximum-likelihood fits of the Q-learning model.

Fits use the unconstrained coordinates of ``fbeeg.qlearning``.
"""

from __future__ import annotations

from typing import Any, Iterator, Mapping

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from fbeeg import qlearning
from fbeeg.qlearning import ChoiceSequence, QLearningParameters

STIMULI = ("A", "B", "C", "D", "E", "F")
STIMULUS_INDEX = {stimulus: index for index, stimulus in enumerate(STIMULI)}
TRIAL_COLUMNS = ["trial_id", "participant_id", "participant_number", "trial_number_phase", "phase", "option_1", "option_2",
                 "chosen_option", "unchosen_option", "reward", "usable_for_rl", "temporal_order_valid"]


def sort_training_trials(trials: pd.DataFrame) -> pd.DataFrame:
    """Checked training trials, stably sorted by participant number, participant, trial number and trial id.

    Raises ValueError unless: ``TRIAL_COLUMNS`` present; trial ids unique; phase 'training'; every row usable and
    temporally valid; stimuli A-F; chosen and unchosen options are the offered pair; rewards 0/1; trial numbers
    unique within participant.
    """
    missing = sorted(set(TRIAL_COLUMNS).difference(trials.columns))
    if missing:
        raise ValueError(f"Missing trial columns: {missing}")
    if trials["trial_id"].isna().any() or trials["trial_id"].duplicated().any():
        raise ValueError("trial_id must be present and unique.")
    if not trials["phase"].astype("string").eq("training").all():
        raise ValueError("Only training-phase trials are allowed.")
    for column in ("usable_for_rl", "temporal_order_valid"):
        flags = trials[column].astype("boolean")
        if flags.isna().any() or not flags.all():
            raise ValueError(f"Every row must have {column} = True.")
    options = {c: trials[c].astype("string") for c in ("option_1", "option_2", "chosen_option", "unchosen_option")}
    if any((~values.isin(STIMULI)).any() or values.isna().any() for values in options.values()):
        raise ValueError("Options must be stimuli A-F.")
    offered = ((options["chosen_option"].eq(options["option_1"]) & options["unchosen_option"].eq(options["option_2"]))
               | (options["chosen_option"].eq(options["option_2"]) & options["unchosen_option"].eq(options["option_1"])))
    if not offered.all() or options["option_1"].eq(options["option_2"]).any():
        raise ValueError("Chosen and unchosen options must be the two offered options.")
    reward = pd.to_numeric(trials["reward"], errors="coerce")
    if reward.isna().any() or not reward.isin([0, 1]).all():
        raise ValueError("Rewards must be 0 or 1.")
    number = pd.to_numeric(trials["participant_number"], errors="raise")
    order = pd.to_numeric(trials["trial_number_phase"], errors="raise")
    if trials.assign(_order=order).duplicated(["participant_id", "_order"]).any():
        raise ValueError("Trial numbers repeat within a participant.")
    ordered = trials.assign(_number=number, _order=order).sort_values(["_number", "participant_id", "_order", "trial_id"], kind="stable")
    return ordered.drop(columns=["_number", "_order"]).reset_index(drop=True)


def participant_sequences(trials: pd.DataFrame) -> Iterator[dict[str, Any]]:
    """Per participant, in participant-number order: id, number, ordered trials, offered pairs and the choice sequence."""
    ordered = sort_training_trials(trials)
    for _, part in ordered.groupby("participant_id", sort=False, observed=True):
        part = sort_training_trials(part.copy())
        ids = part["participant_id"].astype("string").unique().tolist()
        numbers = pd.to_numeric(part["participant_number"], errors="raise").astype(int).unique().tolist()
        if len(ids) != 1 or len(numbers) != 1:
            raise ValueError("A participant must have one id and one number.")
        code = lambda column: part[column].astype("string").map(STIMULUS_INDEX).to_numpy(dtype=np.int64)  # noqa: E731
        yield {
            "participant_id": str(ids[0]),
            "participant_number": int(numbers[0]),
            "trials": part,
            "offered_pairs": np.column_stack([code("option_1").astype(int), code("option_2").astype(int)]),
            "sequence": ChoiceSequence(code("chosen_option"), code("unchosen_option"), pd.to_numeric(part["reward"], errors="raise").to_numpy(dtype=float), len(STIMULI)),
        }


def start_parameters(model: str, n_starts: int, seed: int, starts: Mapping[str, Any]) -> list[QLearningParameters]:
    """Start 0 at ``starts['central']``; the rest drawn from ``default_rng(seed)``.

    Draw order per start: alpha_+ ~ U(alpha_range), alpha_- ~ U(alpha_range), beta = exp(U(log beta_range))
    (separate-rate); alpha, beta (one-rate).
    """
    rng = np.random.default_rng(seed)
    central = starts["central"]
    low, high = starts["alpha_range"]
    beta_low, beta_high = starts["beta_range"]

    def beta() -> float:
        return float(np.exp(rng.uniform(np.log(beta_low), np.log(beta_high))))

    if model == "one_rate":
        result = [QLearningParameters(central["alpha"], central["alpha"], central["beta"])]
        while len(result) < n_starts:
            alpha = float(rng.uniform(low, high))
            result.append(QLearningParameters(alpha, alpha, beta()))
        return result
    if model == "separate_rate":
        result = [QLearningParameters(central["alpha"], central["alpha"], central["beta"])]
        while len(result) < n_starts:
            alpha_positive = float(rng.uniform(low, high))
            alpha_negative = float(rng.uniform(low, high))
            result.append(QLearningParameters(alpha_positive, alpha_negative, beta()))
        return result
    raise ValueError(f"Unknown model: {model}")


def select_best_start(nll: np.ndarray, success: np.ndarray, finite: np.ndarray, successful_tolerance: float) -> int:
    """Index of the reported start.

    The lowest-NLL successful start within ``successful_tolerance`` of the lowest finite NLL, else that lowest
    finite start (ties: lower start index).
    """
    candidates = np.flatnonzero(finite)
    if len(candidates) == 0:
        raise RuntimeError("No finite optimization result.")
    best = min(candidates, key=lambda i: (float(nll[i]), i))
    eligible = [i for i in candidates if success[i] and float(nll[i]) <= float(nll[best]) + successful_tolerance]
    return min(eligible, key=lambda i: (float(nll[i]), i)) if eligible else best


def fit_q_learning(sequence: ChoiceSequence, model: str, seed: int, settings: Mapping[str, Any]) -> dict[str, Any]:
    """Multistart Nelder-Mead fit (``settings``: the ``behavior`` section; starts from :func:`start_parameters`).

    Returns parameters, log_likelihood and negative_log_likelihood (re-evaluated at the reported parameters),
    aic = 2k - 2 logL, best_start, converged, message and per-start ``diagnostics``.
    """
    fit = settings["fit"]
    n_starts = int(fit["n_starts"])
    starts = [qlearning.to_unconstrained(p, model, settings) for p in start_parameters(model, n_starts, seed, fit["starts"])]
    options = dict(fit["nelder_mead"])
    rows, results = [], []
    for index, theta0 in enumerate(starts):
        initial = qlearning.from_unconstrained(theta0, model, settings)
        initial_nll = qlearning.negative_log_likelihood(theta0, sequence, model, settings)
        result = minimize(qlearning.negative_log_likelihood, x0=theta0, args=(sequence, model, settings), method="Nelder-Mead", options=options)
        theta = np.asarray(result.x, dtype=float)
        final = qlearning.from_unconstrained(theta, model, settings)
        final_nll = qlearning.negative_log_likelihood(theta, sequence, model, settings)
        finite = bool(np.isfinite(final_nll) and np.isfinite(theta).all())
        rows.append({
            "start_index": index, "initial_negative_log_likelihood": float(initial_nll), "final_negative_log_likelihood": float(final_nll),
            "optimizer_success": bool(result.success), "finite_result": finite, "optimizer_status": int(result.status),
            "optimizer_message": str(result.message), "optimizer_iterations": int(result.nit), "optimizer_function_evaluations": int(result.nfev),
            "initial_alpha_positive": initial.alpha_positive, "initial_alpha_negative": initial.alpha_negative, "initial_beta": initial.beta,
            "final_alpha_positive": final.alpha_positive, "final_alpha_negative": final.alpha_negative, "final_beta": final.beta,
        })
        results.append((result, final))
    diagnostics = pd.DataFrame(rows)
    best = select_best_start(diagnostics["final_negative_log_likelihood"].to_numpy(), diagnostics["optimizer_success"].to_numpy(),
                             diagnostics["finite_result"].to_numpy(), float(fit["successful_tolerance"]))
    result, parameters = results[best]
    evaluated = qlearning.trajectory(sequence, parameters, settings)
    k = 2 if model == "one_rate" else 3
    return {
        "parameters": parameters,
        "log_likelihood": evaluated["log_likelihood"],
        "negative_log_likelihood": evaluated["negative_log_likelihood"],
        "aic": float(2.0 * k - 2.0 * evaluated["log_likelihood"]),
        "best_start": best,
        "converged": bool(result.success),
        "message": str(result.message),
        "diagnostics": diagnostics,
    }
