"""Multistart fitting of the Q-learning choice model (``fbeeg.qlearning``), shared by both datasets.

Unconstrained maximum likelihood (Nelder-Mead), box-bounded maximum likelihood and MAP (L-BFGS-B); Daw (2011).
"""

from __future__ import annotations

import itertools
import math
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import optimize
from scipy import stats as sps
from scipy.special import expit

from fbeeg.parallel import ordered_map
from fbeeg import qlearning
from fbeeg.qlearning import ChoiceSequence, QLearningParameters

METHODS = ("unconstrained_ml", "bounded_ml", "map")
MODEL_PARAMETERS = {"one_rate": ["alpha", "beta"], "separate_rate": ["alpha_positive", "alpha_negative", "beta"]}


def parameter_names(model: str) -> list[str]:
    """Free parameters of a model in optimizer order (learning rates, then beta)."""
    if model not in MODEL_PARAMETERS:
        raise ValueError(f"Unknown model: {model}")
    return list(MODEL_PARAMETERS[model])


def as_parameters(values: Sequence[float], model: str) -> QLearningParameters:
    """(alpha, beta) or (alpha_+, alpha_-, beta) -> QLearningParameters."""
    values = [float(v) for v in values]
    if model == "one_rate" and len(values) == 2:
        return QLearningParameters(values[0], values[0], values[1])
    if model == "separate_rate" and len(values) == 3:
        return QLearningParameters(*values)
    raise ValueError(f"{len(values)} values do not match model {model}.")


def as_vector(parameters: QLearningParameters, model: str) -> np.ndarray:
    """QLearningParameters -> optimizer-order vector of the model's free parameters."""
    if model == "one_rate":
        return np.array([parameters.alpha_positive, parameters.beta], dtype=float)
    return np.array([parameters.alpha_positive, parameters.alpha_negative, parameters.beta], dtype=float)


def negative_log_likelihood(sequence: ChoiceSequence, parameters: QLearningParameters, initial_value: float,
                            likelihood: str, epsilon: float) -> float:
    """-log L of the choice sequence under the likelihood form ``likelihood``.

    'logistic': -log P = logaddexp(0, -beta (Q(a) - Q(u))); 'clipped_logistic': -log clip(logistic(beta (Q(a) - Q(u))),
    eps, 1 - eps). The two agree whenever |beta (Q(a) - Q(u))| < -log(eps) (about 27.6 for eps = 1e-12).
    """
    q = np.full(sequence.n_options, float(initial_value), dtype=float)
    beta = float(parameters.beta)
    alpha_positive, alpha_negative = float(parameters.alpha_positive), float(parameters.alpha_negative)
    clipped = likelihood == "clipped_logistic"
    if not clipped and likelihood != "logistic":
        raise ValueError(f"Unknown likelihood form: {likelihood}")
    total = 0.0
    for chosen, unchosen, reward in zip(sequence.chosen, sequence.unchosen, sequence.reward):
        q_chosen = float(q[chosen])
        if clipped:
            probability = float(np.clip(float(expit(beta * (q_chosen - float(q[unchosen])))), epsilon, 1.0 - epsilon))
            total -= float(np.log(probability))
        else:
            total += float(np.logaddexp(0.0, -(beta * (q_chosen - float(q[unchosen])))))
        delta = float(reward) - q_chosen
        q[chosen] = q_chosen + (alpha_positive if delta >= 0.0 else alpha_negative) * delta
    return float(total)


def log_prior(parameters: QLearningParameters, model: str, prior: Mapping[str, Any]) -> float:
    """sum over learning rates of log Beta(alpha; a, b) + log Gamma(beta; shape k, scale s)."""
    a, b = (float(v) for v in prior["alpha_beta"])
    shape, scale = float(prior["beta_gamma"]["shape"]), float(prior["beta_gamma"]["scale"])
    rates = [parameters.alpha_positive] if model == "one_rate" else [parameters.alpha_positive, parameters.alpha_negative]
    value = sum(float(sps.beta.logpdf(r, a, b)) for r in rates)
    return float(value + sps.gamma.logpdf(parameters.beta, shape, scale=scale))


def generated_starts(model: str, n: int, seed: Any, scheme: str, ranges: Mapping[str, Any]) -> list[np.ndarray]:
    """Generated start vectors in optimizer order.

    'uniform': ``n`` starts from ``default_rng(seed)``, each drawing every rate in turn from U(alpha_range), then
    beta = exp(U(log beta_range)); 'central_then_uniform': the central point first, the rest as 'uniform';
    'grid': every combination of ``ranges['grid'][model]`` (first parameter slowest; ``n`` ignored, no random draws).
    """
    if scheme == "grid":
        grid = ranges["grid"][model]
        return [np.array(v, dtype=float) for v in itertools.product(*([float(x) for x in grid[name]] for name in parameter_names(model)))]
    if n <= 0:
        return []
    rng = np.random.default_rng(seed)
    low, high = (float(v) for v in ranges["alpha_range"])
    beta_low, beta_high = (float(v) for v in ranges["beta_range"])
    n_rates = len(parameter_names(model)) - 1
    starts: list[np.ndarray] = []
    if scheme == "central_then_uniform":
        central = ranges["central"]
        starts.append(np.array([float(central["alpha"])] * n_rates + [float(central["beta"])]))
    elif scheme != "uniform":
        raise ValueError(f"Unknown start scheme: {scheme}")
    while len(starts) < n:
        rates = [float(rng.uniform(low, high)) for _ in range(n_rates)]
        beta = float(np.exp(rng.uniform(np.log(beta_low), np.log(beta_high))))
        starts.append(np.array(rates + [beta]))
    return starts


def boundary_flags(values: np.ndarray, model: str, thresholds: Mapping[str, float]) -> dict[str, bool]:
    """practical_alpha_low (any rate <= alpha_low), practical_alpha_high (any rate >= alpha_high),
    practical_beta_high (beta >= beta_high) and their union any_practical_boundary."""
    rates, beta = values[:-1], float(values[-1])
    low = bool(np.any(rates <= float(thresholds["alpha_low"])))
    high = bool(np.any(rates >= float(thresholds["alpha_high"])))
    beta_high = bool(beta >= float(thresholds["beta_high"]))
    return {"practical_alpha_low": low, "practical_alpha_high": high, "practical_beta_high": beta_high,
            "any_practical_boundary": low or high or beta_high}


def fit_choices(sequence: ChoiceSequence, model: str, settings: Mapping[str, Any], seed: Any = None,
                supplied_starts: Sequence[Sequence[float]] = ()) -> dict[str, Any]:
    """Fit one model to one choice sequence from several starts (``settings`` from :func:`procedure_settings`).

    'unconstrained_ml': Nelder-Mead on theta = (logit alpha..., softplus^-1(beta - beta_floor)), objective -log L
    (Daw 2011); ``rate_coordinates`` 'open_logit' keeps rounded rates strictly inside (0, 1), 'direct' optimizes the
    rates themselves within simplex bounds [0, 1]. 'bounded_ml': L-BFGS-B on (alpha..., beta) within box bounds,
    objective -log L. 'map': L-BFGS-B within box bounds on -log L - sum_alpha log Beta(alpha; a, b)
    - log Gamma(beta; k, scale) (fixed priors; Daw 2011, Trial-by-trial data analysis using computational models,
    in Decision Making, Affect, and Learning, OUP).
    Starts: ``supplied_starts`` (optimizer order) as given, then :func:`generated_starts`; for 'unconstrained_ml'
    each is moved into the open domain (alpha clipped to [e, 1 - e], beta >= beta_floor + e, e = start_epsilon).
    A start's final objective is re-evaluated at the Nelder-Mead endpoint, or as reported by L-BFGS-B (can differ
    from a re-evaluation in the last bit); under 'map' the NLL is re-evaluated at the endpoint.
    Selection: lowest finite objective (ties: lower start index); with ``successful_tolerance`` set, the
    lowest-objective successful start within that distance of it, if any. Starts within ``near_optimal_tolerance``
    of the selected objective are counted and a fit reached by one start only is flagged (Wilson and Collins 2019,
    eLife 8:e49547).

    Returns parameters (by name), negative_log_likelihood, log_likelihood, objective, aic = 2k + 2 NLL,
    bic = k log n + 2 NLL, best-start and start-count summaries, boundary flags and ``starts`` (one row per start).
    """
    method = settings["method"]
    if method not in METHODS:
        raise ValueError(f"Unknown method: {method}")
    names = parameter_names(model)
    initial_value, epsilon, likelihood = float(settings["initial_value"]), float(settings["probability_epsilon"]), settings["likelihood"]
    starts = [np.asarray(s, dtype=float) for s in supplied_starts]
    roles = ["supplied"] * len(starts)
    generated = generated_starts(model, int(settings["n_generated_starts"]), seed, settings["start_scheme"], settings["starts"])
    starts += generated
    roles += ["generated"] * len(generated)
    if not starts:
        raise ValueError("No starts.")
    for start in starts:
        if len(start) != len(names):
            raise ValueError(f"A start has {len(start)} values; model {model} has {len(names)} parameters.")

    def nll(values: np.ndarray) -> float:
        return negative_log_likelihood(sequence, as_parameters(values, model), initial_value, likelihood, epsilon)

    if method == "unconstrained_ml":
        transform = {"beta_floor": float(settings["beta_floor"]), "softplus_linear_threshold": float(settings["softplus_linear_threshold"])}
        e = float(settings["start_epsilon"])

        # Optional rate coordinates for comparing endpoint handling with identical natural starts.
        coordinates = settings.get("rate_coordinates", "logit")
        if coordinates not in ("logit", "open_logit", "direct"):
            raise ValueError("Invalid learning-rate coordinates")

        def objective(theta: np.ndarray) -> float:
            value = nll(to_values(theta))
            return value if np.isfinite(value) else 1e12

        def to_x(values: np.ndarray) -> np.ndarray:
            projected = np.concatenate([np.clip(values[:-1], e, 1.0 - e), [max(float(values[-1]), transform["beta_floor"] + e)]])
            x = qlearning.to_unconstrained(as_parameters(projected, model), model, transform)
            if coordinates == "direct":
                x[:-1] = values[:-1]
            return x

        def to_values(x: np.ndarray) -> np.ndarray:
            values = as_vector(qlearning.from_unconstrained(x, model, transform), model)
            if coordinates == "open_logit":
                # A sigmoid can round to either endpoint in floating point.
                values[:-1] = np.clip(values[:-1], np.nextafter(0., 1.), np.nextafter(1., 0.))
            elif coordinates == "direct":
                values[:-1] = x[:-1]
            return values

        def run(x0: np.ndarray):
            bounds = [(0., 1.)] * (len(names) - 1) + [(None, None)] if coordinates == "direct" else None
            return optimize.minimize(objective, x0=x0, method="Nelder-Mead", bounds=bounds,
                                     options=dict(settings["nelder_mead"]))
    else:
        bounds = [tuple(float(v) for v in settings["bounds"]["alpha"])] * (len(names) - 1) + [tuple(float(v) for v in settings["bounds"]["beta"])]
        prior = settings.get("prior") if method == "map" else None

        def objective(values: np.ndarray) -> float:
            value = nll(values)
            if prior is not None:
                value -= log_prior(as_parameters(values, model), model, prior)
            return float(value)

        def to_x(values: np.ndarray) -> np.ndarray:
            return np.array([min(max(float(v), lo), hi) for v, (lo, hi) in zip(values, bounds)])

        def to_values(x: np.ndarray) -> np.ndarray:
            return np.asarray(x, dtype=float)

        def run(x0: np.ndarray):
            return optimize.minimize(objective, x0=x0, method="L-BFGS-B", bounds=bounds, options=dict(settings["lbfgsb"]))

    rows, endpoints = [], []
    for index, (start, role) in enumerate(zip(starts, roles)):
        x0 = to_x(start)
        result = run(x0)
        x = np.asarray(result.x, dtype=float)
        final_objective = float(objective(x)) if method == "unconstrained_ml" else float(result.fun)
        values = to_values(x)
        finite = bool(np.isfinite(final_objective) and np.isfinite(x).all())
        initial = to_values(x0)
        final_nll = nll(values) if method == "map" and finite else final_objective
        row = {"start_index": index, "start_role": role, "initial_objective": float(objective(x0)), "final_objective": final_objective,
               "final_negative_log_likelihood": float(final_nll),
               "optimizer_success": bool(result.success), "finite_result": finite, "optimizer_status": int(result.status),
               "optimizer_message": str(result.message), "optimizer_iterations": int(getattr(result, "nit", 0)),
               "optimizer_function_evaluations": int(getattr(result, "nfev", 0))}
        row.update({f"initial_{n}": float(v) for n, v in zip(names, initial)})
        row.update({f"final_{n}": float(v) for n, v in zip(names, values)})
        rows.append(row)
        endpoints.append((result, values))
    table = pd.DataFrame(rows)
    objective_values = table["final_objective"].to_numpy(dtype=float)
    finite = table["finite_result"].to_numpy(dtype=bool)
    success = table["optimizer_success"].to_numpy(dtype=bool)
    candidates = np.flatnonzero(finite)
    if len(candidates) == 0:
        raise RuntimeError("No finite optimization result.")
    best = int(min(candidates, key=lambda i: (float(objective_values[i]), i)))
    tolerance = settings.get("successful_tolerance")
    if tolerance is not None:
        eligible = [i for i in candidates if success[i] and objective_values[i] <= objective_values[best] + float(tolerance)]
        if eligible:
            best = int(min(eligible, key=lambda i: (float(objective_values[i]), i)))
    result, values = endpoints[best]
    near = int(np.sum(finite & (np.abs(objective_values - objective_values[best]) <= float(settings["near_optimal_tolerance"]))))
    best_nll = float(table["final_negative_log_likelihood"].iloc[best])
    n, k = sequence.n_trials, len(names)
    fit = {"procedure": settings.get("procedure", method), "method": method, "model": model, "n_trials": n, "n_parameters": k,
           "parameters": {name: float(v) for name, v in zip(names, values)},
           "negative_log_likelihood": best_nll, "log_likelihood": -best_nll, "objective": float(objective_values[best]),
           "aic": float(2.0 * k + 2.0 * best_nll), "bic": float(k * math.log(n) + 2.0 * best_nll),
           "best_start_index": best, "best_start_role": roles[best], "best_optimizer_success": bool(result.success),
           "optimizer_message": str(result.message), "n_starts": len(starts), "n_finite_starts": int(finite.sum()),
           "n_successful_starts": int((finite & success).sum()), "n_near_optimal_starts": near, "single_start_optimum": near <= 1,
           "starts": table}
    fit.update(boundary_flags(values, model, settings["boundary_flags"]))
    return fit


def procedure_settings(choice_fit: Mapping[str, Any], procedure: str) -> dict[str, Any]:
    """Settings of one fitting procedure: the shared keys of the ``choice_fit`` config section overlaid with
    ``procedures[procedure]`` (which names its ``method``)."""
    if procedure not in choice_fit["procedures"]:
        raise ValueError(f"Unknown fitting procedure: {procedure}")
    shared = {k: v for k, v in choice_fit.items() if k != "procedures"}
    return {**shared, **choice_fit["procedures"][procedure], "procedure": procedure}


def fit_record(unit: Mapping[str, Any], fit: Mapping[str, Any]) -> dict[str, Any]:
    """One output row: unit identifiers, the fit summary and every parameter (alpha also as alpha_positive and
    alpha_negative for the one-rate model, so both models share the parameter columns)."""
    parameters = dict(fit["parameters"])
    if fit["model"] == "one_rate":
        parameters = {"alpha": parameters["alpha"], "alpha_positive": parameters["alpha"], "alpha_negative": parameters["alpha"], "beta": parameters["beta"]}
    else:
        parameters = {"alpha": math.nan, **parameters}
    skip = {"parameters", "starts"}
    return {**unit, **{k: v for k, v in fit.items() if k not in skip}, **parameters}


def _fit_task(task: tuple) -> tuple[dict[str, Any], pd.DataFrame]:
    unit, sequence, model, settings, seed, supplied = task
    fit = fit_choices(sequence, model, settings, seed=seed, supplied_starts=supplied)
    starts = fit["starts"].copy()
    for position, (key, value) in enumerate({**unit, "procedure": fit["procedure"], "model": model}.items()):
        starts.insert(position, key, value)
    return fit_record(unit, fit), starts


def fit_units(units: Sequence[Mapping[str, Any]], procedures: Sequence[str], choice_fit: Mapping[str, Any], seed: int,
              supplied: Mapping[tuple, Sequence[Sequence[float]]] | None = None, workers: int = 1,
              models: Sequence[str] = ("one_rate", "separate_rate")) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit every model with every procedure to every unit (participant or session), in ``workers`` processes.

    ``units``: dicts with ``ids`` (identifier columns), ``number`` (integer, for the seed) and ``sequence``.
    Random starts of unit n and model m come from ``default_rng(SeedSequence([seed, n, model_codes[m]]))``,
    the same for every procedure. ``supplied``: optional starts keyed by (procedure, first identifier value, model).
    Returns the fit table (one row per unit, model and procedure, in input order) and the start table.
    """
    supplied = supplied or {}
    codes = choice_fit["model_codes"]
    tasks = []
    for procedure in procedures:
        settings = procedure_settings(choice_fit, procedure)
        for unit in units:
            first = next(iter(unit["ids"].values()))
            for model in models:
                tasks.append((dict(unit["ids"]), unit["sequence"], model, settings,
                              np.random.SeedSequence([int(seed), int(unit["number"]), int(codes[model])]),
                              supplied.get((procedure, first, model), ())))
    results = ordered_map(_fit_task, tasks, workers)
    return pd.DataFrame([r[0] for r in results]), pd.concat([r[1] for r in results], ignore_index=True)
