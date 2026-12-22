"""Multistart Q-learning fitting: likelihood forms, starts, methods and toy recovery."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats as sps

from fbeeg import qlearning
from fbeeg.choice_fit import (as_parameters, fit_choices, fit_units, generated_starts, log_prior, negative_log_likelihood,
                              procedure_settings)
from fbeeg.qlearning import ChoiceSequence, QLearningParameters

CHOICE_FIT = {
    "initial_value": 0.5, "probability_epsilon": 1e-12, "near_optimal_tolerance": 1e-4,
    "boundary_flags": {"alpha_low": 0.001, "alpha_high": 0.999, "beta_high": 20.0},
    "starts": {"alpha_range": [0.02, 0.98], "beta_range": [0.1, 20.0], "central": {"alpha": 0.5, "beta": 1.0},
               "grid": {"one_rate": {"alpha": [0.05, 0.25, 0.6, 0.9], "beta": [0.2, 2.0, 10.0]},
                        "separate_rate": {"alpha_positive": [0.1, 0.5, 0.9], "alpha_negative": [0.1, 0.5, 0.9], "beta": [0.5, 5.0]}}},
    "model_codes": {"one_rate": 1, "separate_rate": 2},
    "procedures": {
        "bounded_ml": {"method": "bounded_ml", "likelihood": "logistic", "bounds": {"alpha": [0.001, 0.999], "beta": [0.01, 20.0]},
                       "lbfgsb": {"maxiter": 2000, "ftol": 1e-12, "gtol": 1e-8}, "start_scheme": "uniform", "n_generated_starts": 8},
        "map": {"method": "map", "likelihood": "logistic", "bounds": {"alpha": [1e-6, 1 - 1e-6], "beta": [1e-3, 100.0]},
                "prior": {"alpha_beta": [1.1, 1.1], "beta_gamma": {"shape": 1.2, "scale": 5.0}},
                "lbfgsb": {"maxiter": 2000, "ftol": 1e-12, "gtol": 1e-8}, "start_scheme": "uniform", "n_generated_starts": 8},
        "grid_bounded_ml": {"method": "bounded_ml", "likelihood": "logistic", "bounds": {"alpha": [0.001, 0.999], "beta": [0.01, 20.0]},
                            "lbfgsb": {"maxiter": 2000, "ftol": 1e-12}, "start_scheme": "grid", "n_generated_starts": 0},
        "unconstrained_ml": {"method": "unconstrained_ml", "likelihood": "clipped_logistic",
                             "nelder_mead": {"maxiter": 10000, "maxfev": 20000, "xatol": 1e-8, "fatol": 1e-8, "disp": False, "adaptive": False},
                             "beta_floor": 1e-8, "softplus_linear_threshold": 50.0, "start_epsilon": 1e-10,
                             "start_scheme": "central_then_uniform", "n_generated_starts": 4, "successful_tolerance": 1e-4},
    },
}
BEHAVIOR = {"initial_value": 0.5, "probability_epsilon": 1e-12, "beta_floor": 1e-8, "softplus_linear_threshold": 50.0}
PAIRS = np.array([[0, 1], [2, 3], [4, 5]])
PROBABILITIES = np.array([0.8, 0.2, 0.7, 0.3, 0.6, 0.4])


def simulated(parameters: QLearningParameters, n_trials: int, seed: int) -> ChoiceSequence:
    offered = PAIRS[np.arange(n_trials) % 3]
    return qlearning.simulate_choices(offered, PROBABILITIES, parameters, seed, BEHAVIOR)


def test_likelihood_forms_agree_without_clipping_and_match_qlearning():
    sequence = ChoiceSequence(np.array([0, 2, 1, 0]), np.array([1, 3, 0, 1]), np.array([1, 0, 1, 1]))
    parameters = QLearningParameters(0.4, 0.2, 3.0)
    logistic = negative_log_likelihood(sequence, parameters, 0.5, "logistic", 1e-12)
    clipped = negative_log_likelihood(sequence, parameters, 0.5, "clipped_logistic", 1e-12)
    assert logistic == pytest.approx(clipped, rel=1e-14)
    assert clipped == pytest.approx(-qlearning.log_likelihood(sequence, parameters, BEHAVIOR), rel=1e-15)
    with pytest.raises(ValueError):
        negative_log_likelihood(sequence, parameters, 0.5, "probit", 1e-12)


def test_first_trial_likelihood_is_log_two():
    sequence = ChoiceSequence(np.array([0]), np.array([1]), np.array([1]))
    assert negative_log_likelihood(sequence, QLearningParameters(0.3, 0.3, 5.0), 0.5, "logistic", 1e-12) == pytest.approx(np.log(2.0))


def test_log_prior_is_beta_and_gamma():
    prior = CHOICE_FIT["procedures"]["map"]["prior"]
    value = log_prior(QLearningParameters(0.3, 0.6, 4.0), "separate_rate", prior)
    expected = sps.beta.logpdf(0.3, 1.1, 1.1) + sps.beta.logpdf(0.6, 1.1, 1.1) + sps.gamma.logpdf(4.0, 1.2, scale=5.0)
    assert value == pytest.approx(expected)
    assert log_prior(as_parameters([0.3, 4.0], "one_rate"), "one_rate", prior) == pytest.approx(
        sps.beta.logpdf(0.3, 1.1, 1.1) + sps.gamma.logpdf(4.0, 1.2, scale=5.0))


def test_start_schemes():
    ranges = CHOICE_FIT["starts"]
    grid = generated_starts("separate_rate", 0, None, "grid", ranges)
    assert len(grid) == 18 and list(grid[0]) == [0.1, 0.1, 0.5] and list(grid[1]) == [0.1, 0.1, 5.0]
    assert len(generated_starts("one_rate", 0, None, "grid", ranges)) == 12
    central = generated_starts("separate_rate", 3, 7, "central_then_uniform", ranges)
    assert list(central[0]) == [0.5, 0.5, 1.0] and len(central) == 3
    a = generated_starts("one_rate", 5, np.random.SeedSequence([1, 2, 1]), "uniform", ranges)
    b = generated_starts("one_rate", 5, np.random.SeedSequence([1, 2, 1]), "uniform", ranges)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    assert all(0.02 <= x[0] <= 0.98 and 0.1 <= x[1] <= 20.0 for x in a)


@pytest.mark.parametrize("procedure", ["bounded_ml", "map", "grid_bounded_ml", "unconstrained_ml"])
def test_toy_recovery(procedure):
    truth = QLearningParameters(0.3, 0.3, 6.0)
    sequence = simulated(truth, 600, 11)
    settings = procedure_settings(CHOICE_FIT, procedure)
    fit = fit_choices(sequence, "one_rate", settings, seed=np.random.SeedSequence([5, 1, 1]))
    assert fit["parameters"]["alpha"] == pytest.approx(0.3, abs=0.15)
    assert fit["parameters"]["beta"] == pytest.approx(6.0, rel=0.5)
    assert fit["log_likelihood"] == pytest.approx(-fit["negative_log_likelihood"])
    assert fit["aic"] == pytest.approx(2 * 2 + 2 * fit["negative_log_likelihood"])
    assert 1 <= fit["n_near_optimal_starts"] <= fit["n_starts"]
    assert fit["single_start_optimum"] == (fit["n_near_optimal_starts"] == 1)


def test_map_objective_includes_the_prior_and_supplied_starts_come_first():
    sequence = simulated(QLearningParameters(0.5, 0.2, 4.0), 150, 3)
    settings = procedure_settings(CHOICE_FIT, "map")
    fit = fit_choices(sequence, "separate_rate", settings, seed=1, supplied_starts=[[0.5, 0.2, 4.0]])
    starts = fit["starts"]
    assert starts["start_role"].iloc[0] == "supplied" and list(starts.loc[0, ["initial_alpha_positive", "initial_alpha_negative", "initial_beta"]]) == [0.5, 0.2, 4.0]
    values = as_parameters([fit["parameters"][k] for k in ("alpha_positive", "alpha_negative", "beta")], "separate_rate")
    assert fit["objective"] == pytest.approx(fit["negative_log_likelihood"] - log_prior(values, "separate_rate", settings["prior"]))
    assert fit["n_starts"] == 9


def test_bounded_ml_stays_within_bounds_and_flags_boundaries():
    # Always rewarded choices of option 0: the fitted learning rate and beta go to their bounds.
    sequence = ChoiceSequence(np.zeros(60, dtype=int), np.ones(60, dtype=int), np.ones(60))
    fit = fit_choices(sequence, "one_rate", procedure_settings(CHOICE_FIT, "bounded_ml"), seed=2)
    assert 0.001 <= fit["parameters"]["alpha"] <= 0.999 and 0.01 <= fit["parameters"]["beta"] <= 20.0
    assert fit["practical_beta_high"] and fit["any_practical_boundary"]


def test_fit_units_seeds_are_per_unit_and_model():
    sequences = [simulated(QLearningParameters(0.4, 0.4, 5.0), 90, s) for s in (1, 2)]
    units = [{"ids": {"participant_id": f"p{i}"}, "number": i + 1, "sequence": s} for i, s in enumerate(sequences)]
    fits, starts = fit_units(units, ["bounded_ml"], CHOICE_FIT, seed=9, models=("one_rate",))
    assert list(fits["participant_id"]) == ["p0", "p1"] and fits["alpha"].equals(fits["alpha_positive"])
    first = starts.loc[starts["participant_id"].eq("p0"), "initial_alpha"].to_numpy()
    again = generated_starts("one_rate", 8, np.random.SeedSequence([9, 1, 1]), "uniform", CHOICE_FIT["starts"])
    assert np.allclose(first, [s[0] for s in again])
    with pytest.raises(ValueError):
        procedure_settings(CHOICE_FIT, "unknown")
