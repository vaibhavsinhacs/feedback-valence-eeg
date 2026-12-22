"""Hierarchical (empirical-Bayes) fitting of the Q-learning choice model on phi = (logit alpha..., log beta).

Each group of units has a prior phi ~ N(mu, diag(sigma^2)) estimated by EM with a Laplace E-step (Huys et al. 2011,
PLoS Comput Biol 7:e1002028, Methods "Model fitting procedure").
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import optimize
from scipy.special import expit, logit

from fbeeg.choice_fit import as_parameters, boundary_flags, generated_starts, negative_log_likelihood, parameter_names
from fbeeg.qlearning import ChoiceSequence


def to_phi(values: np.ndarray) -> np.ndarray:
    """(alpha..., beta) -> (logit alpha..., log beta)."""
    values = np.asarray(values, dtype=float)
    return np.concatenate([logit(values[:-1]), [math.log(float(values[-1]))]])


def from_phi(phi: np.ndarray) -> np.ndarray:
    """(logit alpha..., log beta) -> (alpha..., beta)."""
    phi = np.asarray(phi, dtype=float)
    return np.concatenate([expit(phi[:-1]), [math.exp(float(phi[-1]))]])


@dataclass(frozen=True)
class ChoiceUnit:
    """Negative log-likelihood of one unit's choices as a function of phi."""

    sequence: ChoiceSequence
    model: str
    initial_value: float
    likelihood: str
    epsilon: float

    def nll(self, phi: np.ndarray) -> float:
        return negative_log_likelihood(self.sequence, as_parameters(from_phi(phi), self.model), self.initial_value, self.likelihood, self.epsilon)


@dataclass(frozen=True)
class GaussianUnit:
    """Gaussian unit -log N(y; phi, diag s^2) = sum_k 0.5 ((phi_k - y_k) / s_k)^2 + 0.5 log(2 pi s_k^2).

    Conjugate case in which the Laplace step is exact.
    """

    y: tuple
    s: tuple

    def nll(self, phi: np.ndarray) -> float:
        s = np.asarray(self.s, dtype=float)
        return float(np.sum(0.5 * ((np.asarray(phi) - np.asarray(self.y)) / s) ** 2 + 0.5 * np.log(2.0 * np.pi * s ** 2)))


def hessian(function, x: np.ndarray, step: float) -> np.ndarray:
    """Central-difference Hessian of a scalar function (symmetrised)."""
    x = np.asarray(x, dtype=float)
    k = len(x)
    f0 = function(x)
    h = np.zeros((k, k))
    unit = np.eye(k) * step
    for i in range(k):
        h[i, i] = (function(x + unit[i]) - 2.0 * f0 + function(x - unit[i])) / step ** 2
        for j in range(i + 1, k):
            value = (function(x + unit[i] + unit[j]) - function(x + unit[i] - unit[j]) - function(x - unit[i] + unit[j])
                     + function(x - unit[i] - unit[j])) / (4.0 * step ** 2)
            h[i, j] = h[j, i] = value
    return h


def unit_e_step(task: tuple) -> dict[str, Any]:
    """E-step for one unit: MAP under the prior (mu, sigma2) from the given phi starts, with its Laplace covariance.

    m_i = argmin_phi NLL_i(phi) + 0.5 sum_k (phi_k - mu_k)^2 / sigma_k^2 by L-BFGS-B within the box ``phi_bounds``
    (a numerical guard far outside the populated range; a mode on it is flagged); H_i = central-difference Hessian
    at m_i, Sigma_i = H_i^-1. A unit whose best objective is reached by one start only (within
    ``near_optimal_tolerance``) is flagged (Wilson and Collins 2019, eLife 8:e49547).
    """
    unit, mu, sigma2, starts, settings = task
    mu, sigma2 = np.asarray(mu, dtype=float), np.asarray(sigma2, dtype=float)
    guard = tuple(float(v) for v in settings["phi_bounds"])

    def objective(phi: np.ndarray) -> float:
        value = unit.nll(phi)
        if not np.isfinite(value):
            return 1e12
        return float(value + 0.5 * np.sum((phi - mu) ** 2 / sigma2))

    results = []
    for start in starts:
        x0 = np.clip(np.asarray(start, dtype=float), *guard)
        r = optimize.minimize(objective, x0=x0, method="L-BFGS-B", bounds=[guard] * len(x0), options=dict(settings["lbfgsb"]))
        results.append((float(r.fun), np.asarray(r.x, dtype=float), bool(r.success)))
    values = np.array([r[0] for r in results])
    best = int(np.argmin(values))
    mode = results[best][1]
    h = hessian(objective, mode, float(settings["hessian_step"]))
    eigen = np.linalg.eigvalsh(h)
    positive_definite = bool(np.all(eigen > 0))
    if not positive_definite:  # floor the eigenvalues so the covariance exists; reported
        w, v = np.linalg.eigh(h)
        h = (v * np.maximum(w, 1e-8)) @ v.T
    near = int(np.sum(np.abs(values - values[best]) <= float(settings["near_optimal_tolerance"])))
    at_guard = bool(np.any(np.abs(mode - np.array(guard)[:, None]).min(axis=0) <= 1e-6))
    return {"at_phi_guard": at_guard, "mode": mode, "objective": float(values[best]), "nll": float(unit.nll(mode)), "hessian": h, "covariance": np.linalg.inv(h),
            "positive_definite": positive_definite, "n_starts": len(starts), "n_near_optimal_starts": near,
            "single_start_optimum": near <= 1, "optimizer_success": results[best][2]}


def m_step(e: Sequence[Mapping[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    """M-step for a Gaussian prior with Gaussian approximate posteriors.

    mu = mean_i m_i; sigma^2 = mean_i (m_i^2 + diag Sigma_i) - mu^2.
    """
    modes = np.array([r["mode"] for r in e])
    variances = np.array([np.diag(r["covariance"]) for r in e])
    mu = modes.mean(axis=0)
    sigma2 = (modes ** 2 + variances).mean(axis=0) - mu ** 2
    return mu, sigma2


def log_marginal_likelihood(e: Sequence[Mapping[str, Any]], mu: np.ndarray, sigma2: np.ndarray) -> float:
    """Laplace log marginal likelihood of the group under (mu, sigma^2).

    sum_i [-NLL_i(m_i) + log N(m_i; mu, sigma^2) + (K/2) log 2 pi - 0.5 log det H_i].
    """
    total = 0.0
    for r in e:
        k = len(r["mode"])
        log_prior = -0.5 * float(np.sum((r["mode"] - mu) ** 2 / sigma2 + np.log(2.0 * np.pi * sigma2)))
        _, logdet = np.linalg.slogdet(r["hessian"])
        total += -r["nll"] + log_prior + 0.5 * k * math.log(2.0 * math.pi) - 0.5 * logdet
    return float(total)


def random_phi_starts(model: str, n: int, seed: Any, settings: Mapping[str, Any]) -> list[np.ndarray]:
    """``n`` random starts of ``choice_fit.generated_starts`` (scheme ``start_scheme``) mapped to phi."""
    return [to_phi(s) for s in generated_starts(model, n, seed, settings["start_scheme"], settings["starts"])]


def empirical_bayes(units: Sequence[Any], mu0: np.ndarray, sigma2_0: np.ndarray, start_sets: Any,
                    settings: Mapping[str, Any], pool: Any = None) -> dict[str, Any]:
    """EM for one group; returns mu, sigma2, the final E-step results, the per-iteration trace, iterations, converged.

    ``start_sets(stage, previous_modes)`` gives one list of phi starts per unit for E-step ``stage`` (0 = first,
    1, 2, ... intermediate, -1 = final). sigma^2 is floored at ``sigma2_floor``. Iterations stop when max |d mu|,
    max |d log sigma| and the change of the log marginal likelihood all fall below their tolerances (at most
    ``max_iterations``; non-convergence is reported); a final E-step then runs under the last prior.
    """
    rules = settings["em"]

    def e_step(mu: np.ndarray, sigma2: np.ndarray, stage: int, previous: list | None) -> list[dict[str, Any]]:
        starts = start_sets(stage, previous)
        tasks = [(u, mu, sigma2, s, settings) for u, s in zip(units, starts)]
        return list(pool.map(unit_e_step, tasks, chunksize=1)) if pool is not None else [unit_e_step(t) for t in tasks]

    mu, sigma2 = np.asarray(mu0, dtype=float), np.asarray(sigma2_0, dtype=float)
    e = e_step(mu, sigma2, 0, None)
    lml = log_marginal_likelihood(e, mu, sigma2)
    trace = [{"iteration": 0, **{f"mu_{i}": v for i, v in enumerate(mu)}, **{f"sigma_{i}": v for i, v in enumerate(np.sqrt(sigma2))},
              "log_marginal_likelihood": lml, "max_abs_d_mu": np.nan, "max_abs_d_log_sigma": np.nan, "d_log_marginal_likelihood": np.nan}]
    converged = False
    iteration = 0
    for iteration in range(1, int(rules["max_iterations"]) + 1):
        new_mu, new_sigma2 = m_step(e)
        new_sigma2 = np.maximum(new_sigma2, float(rules["sigma2_floor"]))
        e = e_step(new_mu, new_sigma2, iteration, [r["mode"] for r in e])
        new_lml = log_marginal_likelihood(e, new_mu, new_sigma2)
        d_mu = float(np.max(np.abs(new_mu - mu)))
        d_log_sigma = float(np.max(np.abs(0.5 * np.log(new_sigma2) - 0.5 * np.log(sigma2))))
        d_lml = float(new_lml - lml)
        mu, sigma2, lml = new_mu, new_sigma2, new_lml
        trace.append({"iteration": iteration, **{f"mu_{i}": v for i, v in enumerate(mu)}, **{f"sigma_{i}": v for i, v in enumerate(np.sqrt(sigma2))},
                      "log_marginal_likelihood": lml, "max_abs_d_mu": d_mu, "max_abs_d_log_sigma": d_log_sigma, "d_log_marginal_likelihood": d_lml})
        if d_mu < float(rules["mu_tolerance"]) and d_log_sigma < float(rules["log_sigma_tolerance"]) and abs(d_lml) < float(rules["evidence_tolerance"]):
            converged = True
            break
    final = e_step(mu, sigma2, -1, [r["mode"] for r in e])
    return {"mu": mu, "sigma2": sigma2, "e": final, "trace": pd.DataFrame(trace), "iterations": iteration, "converged": converged,
            "log_marginal_likelihood": log_marginal_likelihood(final, mu, sigma2)}


def fit_group(units: Sequence[Mapping[str, Any]], model: str, settings: Mapping[str, Any], seed: int, model_code: int,
              initial_estimates: np.ndarray, pool: Any = None) -> dict[str, Any]:
    """Hierarchical fit of one model to one group of units (dicts with ids, number, sequence).

    The prior starts from ``initial_estimates`` (bounded-ML, units x parameters, optimizer order) clipped to
    ``initial_bounds`` and mapped to phi. The first and final E-steps use ``n_generated_starts`` random starts
    (the final one also the previous mode); intermediate E-steps use the previous mode plus
    ``n_intermediate_starts`` random starts. Random starts follow ``choice_fit.generated_starts`` mapped to phi,
    from ``default_rng(SeedSequence([seed, n, model_code, stage_code]))`` for unit n (stage_code = stage s >= 0,
    or ``final_stage_code`` for the final step). Returns per-unit records (native parameters, NLL, posterior SDs
    in phi, convergence report, boundary flags), the population table and the EM trace.
    """
    names = parameter_names(model)
    k = len(names)
    bounds = settings["initial_bounds"]
    clipped = np.column_stack([np.clip(initial_estimates[:, :-1], *bounds["alpha"]), np.clip(initial_estimates[:, -1], *bounds["beta"])])
    phi0 = np.array([to_phi(v) for v in clipped])
    mu0, sigma2_0 = phi0.mean(axis=0), np.maximum(phi0.var(axis=0), float(settings["em"]["sigma2_floor"]))
    objects = [ChoiceUnit(u["sequence"], model, float(settings["initial_value"]), settings["likelihood"], float(settings["probability_epsilon"])) for u in units]
    final_code = int(settings["final_stage_code"])

    def start_sets(stage: int, previous: list | None) -> list[list[np.ndarray]]:
        code = final_code if stage < 0 else stage
        n = int(settings["n_generated_starts"]) if stage <= 0 else int(settings["n_intermediate_starts"])
        sets = []
        for index, u in enumerate(units):
            random = random_phi_starts(model, n, np.random.SeedSequence([int(seed), int(u["number"]), int(model_code), code]), settings)
            sets.append(([previous[index]] if previous is not None else []) + random)
        return sets

    result = empirical_bayes(objects, mu0, sigma2_0, start_sets, settings, pool)
    records = []
    for u, r in zip(units, result["e"]):
        values = from_phi(r["mode"])
        nll = r["nll"]
        n = u["sequence"].n_trials
        record = {**u["ids"], "procedure": settings.get("procedure", "hierarchical"), "method": "hierarchical", "model": model, "n_trials": n,
                  "n_parameters": k, "negative_log_likelihood": nll, "log_likelihood": -nll, "objective": r["objective"],
                  "aic": 2.0 * k + 2.0 * nll, "bic": k * math.log(n) + 2.0 * nll, "n_starts": r["n_starts"],
                  "n_near_optimal_starts": r["n_near_optimal_starts"], "single_start_optimum": r["single_start_optimum"],
                  "best_optimizer_success": r["optimizer_success"], "hessian_positive_definite": r["positive_definite"],
                  "at_phi_guard": r["at_phi_guard"]}
        record.update(boundary_flags(values, model, settings["boundary_flags"]))
        record.update({name: float(v) for name, v in zip(names, values)})
        record.update({f"posterior_sd_phi_{name}": float(math.sqrt(r["covariance"][j, j])) for j, name in enumerate(names)})
        records.append(record)
    population = pd.DataFrame([{"model": model, "parameter": name, "transform": "log" if name == "beta" else "logit", "mu": float(result["mu"][j]),
                                "sigma": float(math.sqrt(result["sigma2"][j])), "initial_mu": float(mu0[j]), "initial_sigma": float(math.sqrt(sigma2_0[j])),
                                "iterations": result["iterations"], "converged": result["converged"],
                                "log_marginal_likelihood": result["log_marginal_likelihood"]} for j, name in enumerate(names)])
    trace = result["trace"].rename(columns={**{f"mu_{j}": f"mu_{n}" for j, n in enumerate(names)}, **{f"sigma_{j}": f"sigma_{n}" for j, n in enumerate(names)}})
    trace.insert(0, "model", model)
    return {"fits": pd.DataFrame(records), "population": population, "trace": trace}


def fit_groups(groups: Mapping[str, Sequence[Mapping[str, Any]]], initial_estimates: Mapping[tuple, np.ndarray], choice_fit: Mapping[str, Any],
               seed: int, procedure: str = "hierarchical", models: Sequence[str] = ("one_rate", "separate_rate"),
               workers: int = 1) -> dict[str, pd.DataFrame]:
    """Hierarchical fits of every model, one population prior per group (e.g. per cohort).

    ``groups``: group label -> units; ``initial_estimates[(group, model)]``: bounded-ML estimates of those units
    (rows in unit order); settings from ``choice_fit.procedure_settings(choice_fit, procedure)``. Returns the
    concatenated fits, population and trace tables, each with a ``prior_group`` column.
    """
    from fbeeg.choice_fit import procedure_settings

    settings = procedure_settings(choice_fit, procedure)
    codes = choice_fit["model_codes"]
    out: dict[str, list[pd.DataFrame]] = {"fits": [], "population": [], "trace": []}
    pool = None
    if workers > 1:
        from concurrent.futures import ProcessPoolExecutor

        pool = ProcessPoolExecutor(max_workers=workers)
    try:
        for group, units in groups.items():
            for model in models:
                result = fit_group(units, model, settings, seed, int(codes[model]), np.asarray(initial_estimates[(group, model)], dtype=float), pool)
                for name, frame in result.items():
                    frame.insert(0, "prior_group", group)
                    out[name].append(frame)
    finally:
        if pool is not None:
            pool.shutdown()
    return {name: pd.concat(frames, ignore_index=True) for name, frames in out.items()}
