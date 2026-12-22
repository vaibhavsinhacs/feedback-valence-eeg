"""Tests of the empirical-Bayes hierarchical fit."""

import math

import numpy as np
import pytest

from fbeeg import config
from fbeeg.choice_fit import procedure_settings
from fbeeg.hierarchical_fit import (GaussianUnit, empirical_bayes, fit_group, from_phi, hessian, log_marginal_likelihood, m_step,
                                    to_phi)
from fbeeg.qlearning import ChoiceSequence

SETTINGS = {"phi_bounds": [-25.0, 25.0], "lbfgsb": {"maxiter": 2000, "ftol": 1e-14, "gtol": 1e-10}, "hessian_step": 1e-3,
            "near_optimal_tolerance": 1e-4,
            "em": {"max_iterations": 500, "mu_tolerance": 1e-7, "log_sigma_tolerance": 1e-7, "evidence_tolerance": 1e-8, "sigma2_floor": 1e-10}}


def test_transform_round_trip():
    values = np.array([0.2, 0.9, 3.5])
    assert np.allclose(from_phi(to_phi(values)), values, rtol=1e-14)
    assert np.allclose(to_phi(np.array([0.5, 1.0])), [0.0, 0.0])


def test_hessian_of_quadratic():
    a = np.array([[2.0, 0.5], [0.5, 1.0]])
    h = hessian(lambda x: 0.5 * x @ a @ x + x.sum(), np.array([0.3, -0.7]), 1e-3)
    assert np.allclose(h, a, atol=1e-6)


def test_m_step_moments():
    e = [{"mode": np.array([1.0, 0.0]), "covariance": np.diag([0.5, 0.1])}, {"mode": np.array([3.0, 2.0]), "covariance": np.diag([0.5, 0.3])}]
    mu, sigma2 = m_step(e)
    assert np.allclose(mu, [2.0, 1.0])
    assert np.allclose(sigma2, [1.0 + 0.5, 1.0 + 0.2])


def gaussian_problem(n, mu, sigma, s, seed):
    rng = np.random.default_rng(seed)
    theta = mu + sigma * rng.standard_normal((n, len(mu)))
    y = theta + s * rng.standard_normal((n, len(mu)))
    return [GaussianUnit(tuple(row), tuple(s)) for row in y], y


def test_em_reaches_marginal_maximum_likelihood_in_conjugate_case():
    # phi_i ~ N(mu, sigma^2), y_i | phi_i ~ N(phi_i, s^2): the marginal is y_i ~ N(mu, sigma^2 + s^2), so the
    # maximum-likelihood prior is mu = mean(y), sigma^2 = var(y) - s^2, and the Laplace step is exact.
    s = np.array([0.4, 0.4])
    units, y = gaussian_problem(400, np.array([0.5, -1.0]), np.array([0.8, 0.5]), s, 1)
    result = empirical_bayes(units, np.zeros(2), np.ones(2), lambda stage, previous: [[np.zeros(2)] if previous is None else [previous[i]] for i in range(len(units))], SETTINGS)
    assert result["converged"]
    assert np.allclose(result["mu"], y.mean(axis=0), atol=1e-5)
    assert np.allclose(result["sigma2"], y.var(axis=0) - s ** 2, atol=1e-4)
    exact = float(np.sum(-0.5 * ((y - result["mu"]) ** 2 / (result["sigma2"] + s ** 2) + np.log(2 * math.pi * (result["sigma2"] + s ** 2)))))
    assert result["log_marginal_likelihood"] == pytest.approx(exact, abs=1e-4)
    # The known population values lie within sampling error of the estimates (n = 400).
    assert np.allclose(result["mu"], [0.5, -1.0], atol=0.15)
    assert np.allclose(np.sqrt(result["sigma2"]), [0.8, 0.5], atol=0.15)
    # Shrinkage: the variance of the posterior modes is smaller than sigma^2.
    modes = np.array([r["mode"] for r in result["e"]])
    assert np.all(modes.var(axis=0) < result["sigma2"])


def test_log_marginal_likelihood_single_unit():
    unit = GaussianUnit((1.0,), (1.0,))
    mu, sigma2 = np.array([0.0]), np.array([1.0])
    mode = np.array([0.5])
    h = np.array([[2.0]])
    e = [{"mode": mode, "nll": unit.nll(mode), "hessian": h}]
    expected = -0.5 * (1.0 / 2.0 + math.log(2 * math.pi * 2.0))
    assert log_marginal_likelihood(e, mu, sigma2) == pytest.approx(expected, abs=1e-12)


def random_sequence(rng, n):
    chosen = rng.integers(0, 6, n)
    unchosen = (chosen + rng.integers(1, 6, n)) % 6
    return ChoiceSequence(chosen, unchosen, rng.integers(0, 2, n).astype(float), 6)


def test_fit_group_on_choice_sequences_runs_and_reports():
    choice_fit = config.load_analysis_config()["choice_fit"]
    settings = procedure_settings(choice_fit, "hierarchical")
    settings.update({"n_generated_starts": 3, "n_intermediate_starts": 1, "em": {**settings["em"], "max_iterations": 2}})
    rng = np.random.default_rng(3)
    units = [{"ids": {"unit": f"u{i}"}, "number": i, "sequence": random_sequence(rng, 40)} for i in range(5)]
    initial = np.column_stack([rng.uniform(0.1, 0.9, 5), rng.uniform(0.5, 5.0, 5)])
    result = fit_group(units, "one_rate", settings, 7, 1, initial)
    fits = result["fits"]
    assert len(fits) == 5 and set(fits["unit"]) == {f"u{i}" for i in range(5)}
    assert fits["alpha"].between(0, 1).all() and (fits["beta"] > 0).all()
    assert (fits["n_starts"] == 4).all()  # final step: previous mode plus three random starts
    assert list(result["population"]["parameter"]) == ["alpha", "beta"]
    assert (result["population"]["sigma"] > 0).all()
    assert len(result["trace"]) == result["population"]["iterations"].iloc[0] + 1
