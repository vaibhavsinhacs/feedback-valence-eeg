"""Staged unconstrained fits and the grid fit that supplies the final dual-rate start."""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pytest

from fbeeg import config, qlearning
from fbeeg.choice_fit import generated_starts
from fbeeg.qlearning import ChoiceSequence, QLearningParameters
from fbeeg.staged_fit import grid_fit, grid_log_likelihood, grid_parameters, grid_starts, staged_fits

from test_choice_fit import BEHAVIOR, CHOICE_FIT, simulated

GRID = {"initial_value": 0.5, "probability_epsilon": 1e-12, "beta_offset": 1e-6, "inverse_softplus_floor": 1e-8,
        "softplus_linear_threshold": 50.0, "start_clip": 1e-4, "invalid_objective": 1e12,
        "lbfgsb": {"maxiter": 1000, "ftol": 1e-10, "gtol": 1e-7},
        "grid": {"alpha_positive": [0.1, 0.6], "alpha_negative": [0.05, 0.4], "beta": [1.0, 5.0]}}


def staged_choice_fit(order: list[dict]) -> dict:
    choice_fit = copy.deepcopy(CHOICE_FIT)
    choice_fit["procedures"]["unconstrained_ml"]["stages"] = {
        "n_starts": 4, "model_index": {"one_rate": 0, "separate_rate": 1}, "order": order, "grid_fit": GRID}
    return choice_fit


def test_grid_likelihood_matches_qlearning():
    sequence = simulated(QLearningParameters(0.3, 0.1, 4.0), 60, 3)
    parameters = {"alpha_positive": 0.3, "alpha_negative": 0.1, "beta": 4.0}
    expected = qlearning.log_likelihood(sequence, QLearningParameters(0.3, 0.1, 4.0), BEHAVIOR)
    assert grid_log_likelihood(sequence, parameters, 0.5, 1e-12) == pytest.approx(expected, rel=1e-13)
    first = ChoiceSequence(np.array([0]), np.array([1]), np.array([1]))
    assert grid_log_likelihood(first, parameters, 0.5, 1e-12) == pytest.approx(-np.log(2.0))


def test_grid_starts_follow_the_grid_and_invert():
    starts = grid_starts(GRID)
    assert len(starts) == 8
    back = grid_parameters(starts[1], 0.0)
    assert back == pytest.approx({"alpha_positive": 0.1, "alpha_negative": 0.05, "beta": 5.0}, rel=1e-12)
    clipped = grid_starts({**GRID, "grid": {"alpha_positive": [0.0], "alpha_negative": [1.0], "beta": [0.0]}})[0]
    assert grid_parameters(clipped, 0.0) == pytest.approx({"alpha_positive": 1e-4, "alpha_negative": 1 - 1e-4, "beta": 1e-4}, rel=1e-9)


def test_grid_fit_reaches_at_least_the_generating_likelihood():
    truth = QLearningParameters(0.5, 0.1, 6.0)
    sequence = simulated(truth, 300, 11)
    fit = grid_fit(sequence, GRID)
    at_truth = grid_log_likelihood(sequence, {"alpha_positive": 0.5, "alpha_negative": 0.1, "beta": 6.0}, 0.5, 1e-12)
    assert fit["log_likelihood"] >= at_truth - 1e-6 and fit["n_starts"] == 8
    assert fit["alpha_positive"] > fit["alpha_negative"]


def test_staged_starts_carry_over_through_csv(tmp_path):
    units = [{"ids": {"participant_id": f"p{i}"}, "number": i + 1, "sequence": simulated(QLearningParameters(a, b, 5.0), 120, i)}
             for i, (a, b) in enumerate([(0.4, 0.2), (0.7, 0.1)])]
    order = [{"name": "initial", "seed_base": 100}, {"name": "final", "seed_base": 200, "grid_start": True}]
    fits, starts = staged_fits(units, staged_choice_fit(order), "unconstrained_ml", tmp_path)
    assert list(zip(fits["participant_id"], fits["model"])) == [("p0", "one_rate"), ("p0", "separate_rate"),
                                                                ("p1", "one_rate"), ("p1", "separate_rate")]
    initial = pd.read_csv(tmp_path / "behavior_fits_unconstrained_ml_initial.csv").set_index(["participant_id", "model"])
    grid = pd.read_csv(tmp_path / "behavior_fit_grid_start.csv").set_index("participant_id")
    final = pd.read_csv(tmp_path / "behavior_fits_unconstrained_ml_final.csv")
    assert np.allclose(final["log_likelihood"], fits["log_likelihood"])
    ranges = CHOICE_FIT["starts"]
    for unit in units:
        pid, number = unit["ids"]["participant_id"], unit["number"]
        rows = starts[starts["participant_id"].eq(pid)]
        first = rows[rows["stage"].eq("initial") & rows["model"].eq("one_rate")]
        seeded = generated_starts("one_rate", 4, 100 + 10 * number, "central_then_uniform", ranges)
        assert np.allclose(first["initial_alpha"], [s[0] for s in seeded], rtol=1e-9)
        one = rows[rows["stage"].eq("final") & rows["model"].eq("one_rate")]
        assert one["initial_alpha"].iloc[0] == pytest.approx(initial.loc[(pid, "one_rate"), "alpha"], rel=1e-8)
        seeded = generated_starts("one_rate", 3, 200 + 10 * number, "central_then_uniform", ranges)
        assert np.allclose(one["initial_alpha"].iloc[1:], [s[0] for s in seeded], rtol=1e-9)
        separate = rows[rows["stage"].eq("final") & rows["model"].eq("separate_rate")]
        nested = fits[fits["participant_id"].eq(pid) & fits["model"].eq("one_rate")].iloc[0]
        carried = [(nested["alpha"], nested["alpha"]),
                   (initial.loc[(pid, "separate_rate"), "alpha_positive"], initial.loc[(pid, "separate_rate"), "alpha_negative"]),
                   (grid.loc[pid, "alpha_positive"], grid.loc[pid, "alpha_negative"])]
        for k, (a_pos, a_neg) in enumerate(carried):
            assert separate["initial_alpha_positive"].iloc[k] == pytest.approx(a_pos, rel=1e-8)
            assert separate["initial_alpha_negative"].iloc[k] == pytest.approx(a_neg, rel=1e-8)
        assert len(separate) == 4
        for model in ("one_rate", "separate_rate"):
            before = initial.loc[(pid, model), "log_likelihood"]
            after = fits.loc[fits["participant_id"].eq(pid) & fits["model"].eq(model), "log_likelihood"].iloc[0]
            assert after >= before - 1e-4


def test_single_stage_option_matches_first_stage(tmp_path):
    units = [{"ids": {"participant_id": "p0"}, "number": 1, "sequence": simulated(QLearningParameters(0.4, 0.2, 5.0), 90, 0)}]
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    one = staged_fits(units, staged_choice_fit([{"name": "initial", "seed_base": 100}]), "unconstrained_ml", tmp_path / "a")[0]
    order = [{"name": "initial", "seed_base": 100}, {"name": "second", "seed_base": 200}]
    staged_fits(units, staged_choice_fit(order), "unconstrained_ml", tmp_path / "b")
    first = pd.read_csv(tmp_path / "b" / "behavior_fits_unconstrained_ml_initial.csv")
    assert np.array_equal(one["log_likelihood"].to_numpy(), first["log_likelihood"].to_numpy())
    assert not (tmp_path / "a" / "behavior_fit_grid_start.csv").exists()


def test_configured_stages():
    procedures = config.load_analysis_config()["choice_fit"]["procedures"]
    stages = procedures["unconstrained_ml"]["stages"]
    assert [s["name"] for s in stages["order"]] == ["initial", "second", "final"]
    assert [s.get("grid_start", False) for s in stages["order"]] == [False, False, True]
    assert stages["n_starts"] == 10 and len(grid_starts(stages["grid_fit"])) == 180
    single = procedures["unconstrained_ml_initial_stage"]
    assert single["stages"]["order"] == stages["order"][:1]
    assert {k: v for k, v in single.items() if k != "stages"} == {k: v for k, v in procedures["unconstrained_ml"].items() if k != "stages"}
