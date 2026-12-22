"""Q-learning model, fitting and refit fidelity on small constructed problems."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from fbeeg import qlearning
from fbeeg.behavior_fit import STIMULI, fit_q_learning, participant_sequences, select_best_start, start_parameters
from fbeeg.behavior_recovery import run_behavioral_recovery, symptom_groups
from fbeeg.config import load_analysis_config
from fbeeg.qlearning import ChoiceSequence, QLearningParameters

SETTINGS = load_analysis_config()["behavior"]


def _schedule(n_trials: int, seed: int) -> np.ndarray:
    """Training pairs AB, CD, EF in random order and random left/right position."""
    rng = np.random.default_rng(seed)
    pairs = np.array([[0, 1], [2, 3], [4, 5]])[rng.integers(0, 3, n_trials)]
    flip = rng.random(n_trials) < 0.5
    pairs[flip] = pairs[flip][:, ::-1]
    return pairs


def test_three_trial_update_matches_hand_calculation():
    params = QLearningParameters(0.3, 0.6, 2.0)
    sequence = ChoiceSequence(np.array([0, 0, 2]), np.array([1, 2, 0]), np.array([1.0, 0.0, 1.0]))
    out = qlearning.trajectory(sequence, params, SETTINGS)
    # Q(A): 0.5 -> 0.65 (positive PE 0.5, rate 0.3) -> 0.26 (negative PE -0.65, rate 0.6); Q(C): 0.5 -> 0.65
    np.testing.assert_allclose(out["prediction_error"], [0.5, -0.65, 0.5], rtol=0, atol=1e-15)
    np.testing.assert_allclose(out["q_chosen_post"], [0.65, 0.26, 0.65], rtol=0, atol=1e-15)
    np.testing.assert_allclose(out["alpha_used"], [0.3, 0.6, 0.3])
    expected_p = [0.5, expit(2 * 0.15), expit(2 * 0.24)]
    np.testing.assert_allclose(out["choice_probability"], expected_p, rtol=1e-14)
    assert out["log_likelihood"] == pytest.approx(sum(math.log(p) for p in expected_p), rel=1e-14)
    assert qlearning.log_likelihood(sequence, params, SETTINGS) == out["log_likelihood"]


def test_transform_round_trip():
    for model, params in (("separate_rate", QLearningParameters(0.07, 0.83, 3.2)), ("one_rate", QLearningParameters(0.4, 0.4, 0.15)),
                          ("separate_rate", QLearningParameters(0.5, 0.5, 120.0))):
        theta = qlearning.to_unconstrained(params, model, SETTINGS)
        back = qlearning.from_unconstrained(theta, model, SETTINGS)
        np.testing.assert_allclose([back.alpha_positive, back.alpha_negative, back.beta],
                                   [params.alpha_positive, params.alpha_negative, params.beta], rtol=1e-12)


def test_simulation_is_deterministic_and_seed_dependent():
    pairs = _schedule(200, 1)
    params = QLearningParameters(0.3, 0.2, 4.0)
    probabilities = np.array(SETTINGS["recovery"]["reward_probabilities"])
    a = qlearning.simulate_choices(pairs, probabilities, params, 11, SETTINGS)
    b = qlearning.simulate_choices(pairs, probabilities, params, 11, SETTINGS)
    c = qlearning.simulate_choices(pairs, probabilities, params, 12, SETTINGS)
    assert np.array_equal(a.chosen, b.chosen) and np.array_equal(a.reward, b.reward)
    assert not (np.array_equal(a.chosen, c.chosen) and np.array_equal(a.reward, c.reward))
    # the chosen and unchosen options are always the offered pair
    assert np.array_equal(np.sort(np.column_stack([a.chosen, a.unchosen]), axis=1), np.sort(pairs, axis=1))


def test_start_parameters_and_best_start_rule():
    starts = start_parameters("separate_rate", 5, 3, SETTINGS["fit"]["starts"])
    assert starts[0] == QLearningParameters(0.5, 0.5, 1.0)
    assert all(0.02 <= s.alpha_positive <= 0.98 and 0.1 <= s.beta <= 20 for s in starts[1:])
    assert start_parameters("separate_rate", 5, 3, SETTINGS["fit"]["starts"]) == starts
    nll = np.array([10.0, 9.99995, 9.9999, 12.0])
    finite = np.array([True, True, True, True])
    # lowest endpoint (index 2) did not succeed; best successful within 1e-4 is index 1
    assert select_best_start(nll, np.array([True, True, False, True]), finite, 1e-4) == 1
    # no successful start within the tolerance: the lowest endpoint is reported
    assert select_best_start(nll, np.array([False, False, False, True]), finite, 1e-4) == 2
    # ties go to the lower index
    assert select_best_start(np.array([1.0, 1.0]), np.array([True, True]), np.array([True, True]), 1e-4) == 0


def test_fit_recovers_parameters_of_a_long_sequence():
    truth = QLearningParameters(0.35, 0.10, 6.0)
    sequence = qlearning.simulate_choices(_schedule(1500, 2), np.array(SETTINGS["recovery"]["reward_probabilities"]), truth, 5, SETTINGS)
    settings = {**SETTINGS, "fit": {**SETTINGS["fit"], "n_starts": 3}}
    fit = fit_q_learning(sequence, "separate_rate", 9, settings)
    est = fit["parameters"]
    assert abs(est.alpha_positive - truth.alpha_positive) < 0.12
    assert abs(est.alpha_negative - truth.alpha_negative) < 0.06
    assert abs(math.log(est.beta / truth.beta)) < 0.35
    # the fitted likelihood is at least that of the generating parameters
    assert fit["log_likelihood"] >= qlearning.log_likelihood(sequence, truth, SETTINGS) - 1e-9
    assert fit["aic"] == pytest.approx(6 - 2 * fit["log_likelihood"])


def test_symptom_groups_cutoffs():
    frame = pd.DataFrame({"participant_id": ["a", "b", "c", "d"], "bdi_total": [7, 8, 13, np.nan]})
    groups = symptom_groups(frame, "bdi_total", 7, 13)
    assert groups["group"].tolist() == ["CTL", "UNASSIGNED", "DEP", "MISSING_BDI"]


def _toy_tables(n_trials: int = 150):
    rows, fits = [], []
    truths = {"sub-001": (0.4, 0.15, 5.0), "sub-002": (0.2, 0.3, 3.0)}
    for number, (pid, (ap, an, beta)) in enumerate(truths.items(), start=1):
        pairs = _schedule(n_trials, number)
        seq = qlearning.simulate_choices(pairs, np.array(SETTINGS["recovery"]["reward_probabilities"]), QLearningParameters(ap, an, beta), 100 + number, SETTINGS)
        for t in range(n_trials):
            rows.append({"trial_id": f"{pid}-{t}", "participant_id": pid, "participant_number": number, "trial_number_phase": t + 1,
                         "phase": "training", "option_1": STIMULI[pairs[t, 0]], "option_2": STIMULI[pairs[t, 1]],
                         "chosen_option": STIMULI[seq.chosen[t]], "unchosen_option": STIMULI[seq.unchosen[t]], "reward": int(seq.reward[t]),
                         "usable_for_rl": True, "temporal_order_valid": True})
        fits.append({"participant_id": pid, "participant_number": number, "model": "separate_rate", "n_trials": n_trials,
                     "alpha_positive": ap, "alpha_negative": an, "beta": beta, "any_practical_boundary": False, "identifiability_flag": "ok"})
    participants = pd.DataFrame({"participant_id": list(truths), "bdi_total": [3, 20]})
    # rows in reverse order: the analysis orders them
    return pd.DataFrame(rows[::-1]), pd.DataFrame(fits), participants


def test_participant_sequences_restore_trial_order():
    trials, _, _ = _toy_tables(20)
    parts = list(participant_sequences(trials))
    assert [p["participant_id"] for p in parts] == ["sub-001", "sub-002"]
    assert parts[0]["trials"]["trial_number_phase"].tolist() == list(range(1, 21))


def test_recovery_pipeline_and_fidelity_identity():
    trials, fits, participants = _toy_tables()
    settings = {**SETTINGS, "fit": {**SETTINGS["fit"], "n_starts": 2}, "recovery": {**SETTINGS["recovery"], "expected_participants": 2}}
    result = run_behavioral_recovery(trials, fits, participants, settings)
    fidelity = result["refit_fidelity"]
    assert fidelity["group"].tolist() == ["CTL", "DEP"]
    # f = r g + u v rho for every participant
    assert (fidelity["identity_error"].abs() < 1e-12).all()
    assert np.allclose(fidelity["conditional_valence_mapping"], fidelity["r"] - fidelity["g"] * fidelity["conditional_PE_mapping"])
    # seeds follow base + 10 n + 1 and + 2
    base = settings["recovery"]["base_seed"]
    assert result["refits"]["simulation_seed"].tolist() == [base + 11, base + 21]
    assert result["refits"]["fit_seed"].tolist() == [base + 12, base + 22]
    # reusing the refit table reproduces the fidelity table exactly
    again = run_behavioral_recovery(trials, fits, participants, settings, refits=result["refits"])
    pd.testing.assert_frame_equal(again["refit_fidelity"], fidelity)
    traj = result["trajectories"]["sub-001"]
    # valence = 1 - reward, and the generating PE is positive exactly on rewarded trials
    assert set(np.unique(traj["valence"])) <= {0.0, 1.0}
    assert np.array_equal(traj["true_pe"] > 0, traj["valence"] == 0)
