"""Unconstrained maximum-likelihood fits in successive Nelder-Mead stages, and the grid fit that supplies the
extra dual-rate start of the final stage.

Each stage fits each participant and model from ``n_starts`` starts with :func:`fbeeg.choice_fit.fit_units`
(no generated starts of its own; the stage supplies them). The initial stage uses the central start and
seeded starts; every later stage starts from the preceding stage's solution, then the central start and new
seeded starts. In later stages the dual-rate model also starts from the same stage's one-rate solution
(alpha_positive = alpha_negative = alpha), and in a stage with ``grid_start`` from the grid fit. Seeded starts
of participant n and model m in a stage come from ``default_rng(seed_base + 10 n + model_index[m])``.
Starts carried over from an earlier stage or from the grid fit are written to and read from CSV
(``pandas.read_csv`` with its default parser).
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit

from fbeeg.choice_fit import fit_units, generated_starts, parameter_names
from fbeeg.parallel import ordered_map
from fbeeg.qlearning import ChoiceSequence

GRID_NAMES = ["alpha_positive", "alpha_negative", "beta"]


def _softplus(x: float) -> float:
    return float(np.logaddexp(0.0, x))


def _inverse_softplus(y: float, floor: float, linear_threshold: float) -> float:
    y = max(float(y), floor)
    if y > linear_threshold:
        return y
    return float(np.log(np.expm1(y)))


def grid_parameters(theta: np.ndarray, beta_offset: float) -> dict[str, float]:
    """alpha = expit(theta), beta = softplus(theta_beta) + beta_offset."""
    return {"alpha_positive": float(expit(theta[0])), "alpha_negative": float(expit(theta[1])),
            "beta": float(_softplus(theta[2]) + beta_offset)}


def grid_log_likelihood(sequence: ChoiceSequence, parameters: Mapping[str, float], initial_value: float, epsilon: float) -> float:
    """Dual-rate Q-learning log likelihood, P(choice) = clip(expit(beta (Q_c - Q_u)), eps, 1 - eps), updated after the choice."""
    q = np.full(sequence.n_options, initial_value, dtype=float)
    beta = float(parameters["beta"])
    log_likelihood = 0.0
    for t in range(sequence.n_trials):
        chosen, unchosen, reward = int(sequence.chosen[t]), int(sequence.unchosen[t]), float(sequence.reward[t])
        q_chosen, q_unchosen = float(q[chosen]), float(q[unchosen])
        probability = float(np.clip(float(expit(beta * (q_chosen - q_unchosen))), epsilon, 1.0 - epsilon))
        log_likelihood += np.log(probability)
        error = reward - q_chosen
        rate = float(parameters["alpha_positive"]) if error >= 0 else float(parameters["alpha_negative"])
        q[chosen] = q_chosen + rate * error
    return float(log_likelihood)


def grid_starts(settings: Mapping[str, Any]) -> list[np.ndarray]:
    """Grid starts in optimizer order (first parameter slowest), rates clipped to [c, 1 - c], beta >= c."""
    clip = float(settings["start_clip"])
    floor, threshold = float(settings["inverse_softplus_floor"]), float(settings["softplus_linear_threshold"])
    starts = []
    for a_pos in settings["grid"]["alpha_positive"]:
        for a_neg in settings["grid"]["alpha_negative"]:
            for beta in settings["grid"]["beta"]:
                rates = [float(np.clip(float(a), clip, 1 - clip)) for a in (a_pos, a_neg)]
                starts.append(np.array([logit(rates[0]), logit(rates[1]),
                                        _inverse_softplus(max(float(beta), clip), floor, threshold)], dtype=float))
    return starts


def grid_fit(sequence: ChoiceSequence, settings: Mapping[str, Any]) -> dict[str, Any]:
    """Dual-rate maximum likelihood by L-BFGS-B (numerical gradient) on (logit alphas, inverse softplus beta) from every
    grid start; the start with the lowest final objective is kept (ties: earlier start)."""
    initial_value, epsilon = float(settings["initial_value"]), float(settings["probability_epsilon"])
    offset, invalid = float(settings["beta_offset"]), float(settings["invalid_objective"])

    def objective(theta: np.ndarray) -> float:
        value = grid_log_likelihood(sequence, grid_parameters(theta, offset), initial_value, epsilon)
        return invalid if not np.isfinite(value) else -value

    starts = grid_starts(settings)
    best = None
    for start in starts:
        result = minimize(objective, x0=start, method="L-BFGS-B", options=dict(settings["lbfgsb"]))
        if best is None or result.fun < best.fun:
            best = result
    parameters = grid_parameters(best.x, offset)
    return {**parameters, "log_likelihood": grid_log_likelihood(sequence, parameters, initial_value, epsilon),
            "n_starts": len(starts), "converged": bool(best.success)}


def _grid_task(task: tuple) -> dict[str, Any]:
    ids, sequence, settings = task
    return {**ids, **grid_fit(sequence, settings)}


def grid_fits(units: Sequence[Mapping[str, Any]], settings: Mapping[str, Any], workers: int = 1) -> pd.DataFrame:
    """:func:`grid_fit` for every unit (one row per unit, in input order)."""
    return pd.DataFrame(ordered_map(_grid_task, [(dict(u["ids"]), u["sequence"], settings) for u in units], workers))


def _values(table: pd.DataFrame, pid: str, model: str) -> list[float]:
    row = table.loc[pid]
    return [float(row[name]) for name in parameter_names(model)]


def staged_fits(units: Sequence[Mapping[str, Any]], choice_fit: Mapping[str, Any], procedure: str, out: Path,
                workers: int = 1) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fits of the last stage of ``choice_fit.procedures[procedure].stages`` and the starts of every stage.

    Writes <out>/behavior_fits_<procedure>_<stage>.csv for each stage and, when a stage uses it,
    <out>/behavior_fit_grid_start.csv (grid fit of the dual-rate model).
    """
    staged = copy.deepcopy(dict(choice_fit))
    spec = staged["procedures"][procedure]
    stages, index = spec["stages"], spec["stages"]["model_index"]
    spec["n_generated_starts"] = 0
    ranges, n_starts = staged["starts"], int(stages["n_starts"])
    first = lambda unit: next(iter(unit["ids"].values()))  # noqa: E731

    def seeded(model: str, n: int, base: int, number: int) -> list[list[float]]:
        return [list(map(float, s)) for s in generated_starts(model, n, int(base) + 10 * number + int(index[model]), "central_then_uniform", ranges)]

    def fit(model: str, supplied: dict, stage: str) -> pd.DataFrame:
        fits, starts = fit_units(units, [procedure], staged, 0, supplied, workers, models=(model,))
        starts.insert(0, "stage", stage)
        start_tables.append(starts)
        return fits

    grid = None
    if any(stage.get("grid_start", False) for stage in stages["order"]):
        path = out / "behavior_fit_grid_start.csv"
        grid_fits(units, stages["grid_fit"], workers).to_csv(path, index=False)
        grid = pd.read_csv(path).set_index("participant_id")

    start_tables: list[pd.DataFrame] = []
    previous = None
    for stage in stages["order"]:
        name, base = stage["name"], int(stage["seed_base"])
        if previous is None:
            supplied = {(procedure, first(u), m): seeded(m, n_starts, base, int(u["number"])) for u in units for m in ("one_rate", "separate_rate")}
            one = fit("one_rate", supplied, name)
            separate = fit("separate_rate", supplied, name)
        else:
            supplied = {(procedure, first(u), "one_rate"): [_values(previous, (first(u), "one_rate"), "one_rate")]
                        + seeded("one_rate", n_starts - 1, base, int(u["number"])) for u in units}
            one = fit("one_rate", supplied, name)
            nested = one.set_index("participant_id")
            supplied = {}
            for u in units:
                alpha, beta = _values(nested, first(u), "one_rate")
                carried = [[alpha, alpha, beta], _values(previous, (first(u), "separate_rate"), "separate_rate")]
                if stage.get("grid_start", False):
                    carried.append([float(grid.loc[first(u), name_]) for name_ in GRID_NAMES])
                supplied[(procedure, first(u), "separate_rate")] = carried + seeded("separate_rate", n_starts - len(carried), base, int(u["number"]))
            separate = fit("separate_rate", supplied, name)
        fits = pd.concat([one, separate], ignore_index=True)
        order = {first(u): i for i, u in enumerate(units)}
        fits = fits.sort_values(by="participant_id", key=lambda s: s.map(order), kind="stable").reset_index(drop=True)
        path = out / f"behavior_fits_{procedure}_{name}.csv"
        fits.to_csv(path, index=False)
        previous = pd.read_csv(path).set_index(["participant_id", "model"])
    return fits, pd.concat(start_tables, ignore_index=True)
