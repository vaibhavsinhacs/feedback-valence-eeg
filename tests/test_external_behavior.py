"""Tests for training-trial reconstruction, bounded Q-learning fits, predictor geometry and design recovery."""

import math

import numpy as np
import pandas as pd
import pytest

from fbeeg import choice_fit, config, task_events
from fbeeg import external_behavior as eb
from fbeeg.regression import least_squares_cr1

EVENTS = config.load_analysis_config()["events"]["ds004532"]
SETTINGS = config.load_analysis_config()["external_behavior"]
CHOICE_FIT = config.load_analysis_config()["choice_fit"]
GRID = choice_fit.procedure_settings(CHOICE_FIT, "grid_bounded_ml")
KEYS = {"analysis_role": "cohort", "participant_id": "sub-01", "session_id": "ses-01"}


def events_table(rows):
    return pd.DataFrame([{"onset": str(o), "trial_type": t, "value": v} for o, t, v in rows])


def test_training_trials_decode_choice_outcome_and_no_response():
    events = events_table([
        (1.0, "Trn Stim: AB", "S1"), (1.6, "Trn Resp: left,correct", "S2"), (2.0, "fb", "S 8"),
        (3.0, "Trn Stim: DC", "S1"), (3.5, "Trn Resp: left,incorrect", "S2"), (4.0, "fb", "S 9"),
        (5.0, "Trn Stim: EF", "S1"), (6.0, "no response", "S 7"),
        (7.0, "Trn Stim: FE", "S1"), (7.4, "Trn Resp: right,correct", "S2"), (8.0, "fb", "S 9"),
    ])
    trials, errors = task_events.training_trials(events, EVENTS, KEYS)
    assert errors == []
    assert trials["chosen_symbol"].tolist() == ["A", "D", "", "E"]
    assert trials["outcome"].tolist() == [1.0, 0.0, "", 0.0]
    assert trials["model_included"].tolist() == [True, True, False, True]
    assert trials["feedback_valence"].tolist() == ["positive", "negative", "no_response", "negative"]
    assert trials["completed_trial_index"].tolist() == [1, 2, "", 3]
    assert trials["response_label_matches_reconstruction"].tolist() == [True, True, "", True]
    assert trials["response_time_s"].iloc[0] == pytest.approx(0.6)


def test_training_trials_report_sequence_errors():
    events = events_table([(1.0, "Trn Stim: AB", "S1"), (2.0, "fb", "S 8"), (3.0, "Trn Stim: CD", "S1")])
    trials, errors = task_events.training_trials(events, EVENTS, KEYS)
    assert [e["error_type"] for e in errors] == ["feedback_without_training_response", "unterminated_training_trial_at_file_end"]
    assert trials.empty


def hand_nll(alpha_positive, alpha_negative, beta, pairs, chose_left, outcomes):
    q = dict.fromkeys("ABCDEF", 0.5)
    total = 0.0
    for (left, right), choose_left, outcome in zip(pairs, chose_left, outcomes):
        p_left = 1.0 / (1.0 + math.exp(-beta * (q[left] - q[right])))
        total -= math.log(p_left if choose_left else 1.0 - p_left)
        chosen = left if choose_left else right
        delta = outcome - q[chosen]
        q[chosen] += (alpha_positive if delta >= 0 else alpha_negative) * delta
    return total


def session_frame(pairs, chose_left, outcomes):
    return pd.DataFrame({
        "left_symbol": [p[0] for p in pairs], "right_symbol": [p[1] for p in pairs],
        "response_side": ["left" if c else "right" for c in chose_left], "outcome": outcomes,
    })


def test_negative_log_likelihood_matches_hand_computation():
    pairs, chose_left, outcomes = ["AB", "AB", "CD", "BA"], [True, False, True, True], [1.0, 0.0, 0.0, 1.0]
    data = eb.choice_arrays(session_frame(pairs, chose_left, outcomes), SETTINGS["symbols"])
    assert eb.negative_log_likelihood(np.array([0.3, 2.0]), data, "one_rate", 0.5) == pytest.approx(hand_nll(0.3, 0.3, 2.0, pairs, chose_left, outcomes), rel=1e-12)
    assert eb.negative_log_likelihood(np.array([0.4, 0.1, 3.0]), data, "dual_rate", 0.5) == pytest.approx(hand_nll(0.4, 0.1, 3.0, pairs, chose_left, outcomes), rel=1e-12)
    # equal learning rates: the dual-rate model reduces to the one-rate model
    assert eb.negative_log_likelihood(np.array([0.3, 0.3, 2.0]), data, "dual_rate", 0.5) == eb.negative_log_likelihood(np.array([0.3, 2.0]), data, "one_rate", 0.5)


def simulate_session(alpha, beta, n, seed):
    rng = np.random.default_rng(seed)
    reward = {"A": 0.8, "B": 0.2, "C": 0.7, "D": 0.3, "E": 0.6, "F": 0.4}
    q = dict.fromkeys("ABCDEF", 0.5)
    rows = []
    for t in range(n):
        pair = ["AB", "CD", "EF"][t % 3]
        left, right = (pair[0], pair[1]) if rng.random() < 0.5 else (pair[1], pair[0])
        choose_left = rng.random() < 1.0 / (1.0 + math.exp(-beta * (q[left] - q[right])))
        chosen = left if choose_left else right
        outcome = float(rng.random() < reward[chosen])
        q[chosen] += alpha * (outcome - q[chosen])
        rows.append({"analysis_role": "cohort", "participant_id": "sub-01", "session_id": "ses-01", "training_trial_index": t + 1,
                     "completed_trial_index": t + 1, "feedback_onset_s": float(t), "feedback_marker": 8 if outcome else 9,
                     "feedback_valence": "positive" if outcome else "negative", "outcome": outcome, "stimulus_pair": left + right,
                     "left_symbol": left, "right_symbol": right, "response_side": "left" if choose_left else "right", "chosen_symbol": chosen})
    return pd.DataFrame(rows)


def test_bounded_fit_recovers_generating_parameters():
    trials = simulate_session(0.15, 6.0, 3000, seed=4)
    fit, trajectory, starts = eb.fit_session(trials, "one_rate", SETTINGS, GRID)
    assert fit["alpha"] == pytest.approx(0.15, abs=0.05)
    assert fit["beta"] == pytest.approx(6.0, rel=0.25)
    assert len(starts) == 12 and fit["starts_requested"] == 12
    assert fit["negative_log_likelihood"] == pytest.approx(starts["negative_log_likelihood"].min())
    # the trajectory's chosen probabilities reproduce the minimised likelihood
    assert -np.log(trajectory["chosen_probability"]).sum() == pytest.approx(fit["negative_log_likelihood"], rel=1e-10)
    assert (trajectory["signed_PE"] == trajectory["outcome"] - trajectory["Q_chosen_pre"]).all()


def test_choice_sequence_and_shared_likelihood_agree_with_the_left_right_form():
    pairs, chose_left, outcomes = ["AB", "AB", "CD", "BA"], [True, False, True, True], [1.0, 0.0, 0.0, 1.0]
    frame = session_frame(pairs, chose_left, outcomes)
    sequence = eb.choice_sequence(frame, SETTINGS["symbols"])
    assert sequence.chosen.tolist() == [0, 1, 2, 1] and sequence.unchosen.tolist() == [1, 0, 3, 0]
    data = eb.choice_arrays(frame, SETTINGS["symbols"])
    shared = choice_fit.negative_log_likelihood(sequence, choice_fit.as_parameters([0.4, 0.1, 3.0], "separate_rate"), 0.5, "logistic", 1e-12)
    assert shared == eb.negative_log_likelihood(np.array([0.4, 0.1, 3.0]), data, "dual_rate", 0.5)


def test_unit_number_and_map_procedure():
    assert eb.unit_number("sub-012", "ses-02") == 1202
    trials = simulate_session(0.3, 4.0, 300, seed=2)
    fit, _, starts = eb.fit_session(trials, "dual_rate", SETTINGS, choice_fit.procedure_settings(CHOICE_FIT, "map"), seed=np.random.SeedSequence([1, 101, 2]))
    assert fit["procedure"] == "map" and fit["starts_requested"] == 100 and len(starts) == 100
    assert fit["objective"] > fit["negative_log_likelihood"] - 50 and fit["n_near_optimal_starts"] >= 1


def test_session_fits_do_not_depend_on_the_number_of_processes():
    sessions = []
    for number, (alpha, beta) in enumerate([(0.2, 5.0), (0.5, 3.0)], start=1):
        frame = simulate_session(alpha, beta, 150, seed=number)
        frame["session_id"] = f"ses-0{number}"
        sessions.append(frame)
    trials = pd.concat(sessions, ignore_index=True)
    uniform = {**choice_fit.procedure_settings(CHOICE_FIT, "bounded_ml"), "n_generated_starts": 4}
    codes = CHOICE_FIT["model_codes"]
    serial = eb.fit_sessions(trials, SETTINGS, uniform, seed=7, model_codes=codes, workers=1)
    parallel = eb.fit_sessions(trials, SETTINGS, uniform, seed=7, model_codes=codes, workers=2)
    for name in serial:
        pd.testing.assert_frame_equal(serial[name], parallel[name])
    assert serial["fits_long"]["starts_requested"].tolist() == [4, 4, 4, 4]


def test_vif_and_classes():
    assert eb.vif(0.0) == 1.0
    assert eb.vif(-0.9) == pytest.approx(1.0 / 0.19)
    assert eb.vif(1.0) == math.inf
    classes = SETTINGS["vif_classes"]
    assert [eb.vif_class(v, classes) for v in (1.0, 2.5, 5.0, 10.0)] == ["low", "moderate", "high", "severe"]


def test_within_session_cr1_matches_least_squares_on_centred_data():
    rng = np.random.default_rng(3)
    codes = np.repeat(np.arange(12), 40)
    x = eb.demean_by_group(rng.normal(size=(len(codes), 2)), codes)
    y = x @ np.array([0.4, -0.2]) + rng.normal(size=12)[codes] + rng.normal(size=len(codes))
    beta, se, lower, upper = eb.within_session_cr1(x, y, codes, 0.95)
    reference = least_squares_cr1(eb.demean_by_group(y, codes), x, codes)
    np.testing.assert_allclose(beta, reference["beta"], rtol=1e-12)
    np.testing.assert_allclose(se, reference["se"], rtol=1e-10)
    np.testing.assert_allclose(lower, reference["ci_lo"], rtol=1e-10)


def test_least_squares_bic_prefers_the_generating_predictor():
    rng = np.random.default_rng(5)
    x = rng.normal(size=(2000, 2))
    y = 0.5 * x[:, 0] + rng.normal(size=2000)
    assert eb.least_squares_bic(y, x[:, [0]]) < min(eb.least_squares_bic(y, x[:, [1]]), eb.least_squares_bic(y, x))


def toy_retained(n_sessions=6, n_trials=80, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(n_sessions):
        negative = rng.random(n_trials) < 0.4
        pe = np.where(negative, -0.6, 0.4) + 0.3 * rng.normal(size=n_trials)
        for t in range(n_trials):
            rows.append({"analysis_role": "cohort", "participant_id": f"sub-{s:02d}", "session_id": "ses-01", "negative_indicator": int(negative[t]),
                         "feedback_valence": "negative" if negative[t] else "positive", "signed_PE_one_rate": pe[t], "signed_PE_dual_rate": pe[t]})
    return pd.DataFrame(rows)


def test_recovery_simulations_are_reproducible_and_select_the_generator():
    settings = {**SETTINGS, "recovery": {**SETTINGS["recovery"], "population": {**SETTINGS["recovery"]["population"], "replicates": 20},
                                          "participant": {**SETTINGS["recovery"]["participant"], "replicates": 5}}}
    retained = toy_retained()
    first = eb.population_recovery(retained, ["cohort"], settings)
    assert first.equals(eb.population_recovery(retained, ["cohort"], settings))
    _, selection = eb.summarize_population_recovery(first, settings)
    assert (selection["correct_model_selection_rate"] >= 0.9).all()
    participant = eb.participant_recovery(retained, ["cohort"], settings)
    assert len(participant) == 2 * 5
    assert participant["true_estimated_source_slope_correlation"].between(-1, 1).all()


def test_geometry_of_a_design_with_known_correlation():
    retained = toy_retained()
    geometry = eb.predictor_geometry(retained, ["cohort"], SETTINGS)
    row = geometry["summary"].iloc[0]
    assert row["fixed_effects_relevant_VIF"] == pytest.approx(eb.vif(row["fixed_effects_relevant_within_session_correlation"]))
    assert row["fixed_effects_relevant_within_session_correlation"] < -0.7
    assert len(geometry["sessions"]) == 2 * 6


def test_hierarchical_session_fits_keep_the_fit_table_layout():
    sessions = []
    for number, (alpha, beta) in enumerate([(0.2, 5.0), (0.5, 3.0), (0.3, 4.0)], start=1):
        frame = simulate_session(alpha, beta, 120, seed=number)
        frame["session_id"] = f"ses-0{number}"
        sessions.append(frame)
    trials = pd.concat(sessions, ignore_index=True)
    codes = CHOICE_FIT["model_codes"]
    bounded = {**choice_fit.procedure_settings(CHOICE_FIT, "bounded_ml"), "n_generated_starts": 3}
    hierarchical = choice_fit.procedure_settings(CHOICE_FIT, "hierarchical")
    hierarchical.update({"n_generated_starts": 2, "n_intermediate_starts": 1, "em": {**hierarchical["em"], "max_iterations": 2}, "initial_settings": bounded})
    result = eb.fit_sessions(trials, SETTINGS, hierarchical, seed=7, model_codes=codes, workers=1)
    reference = eb.fit_sessions(trials, SETTINGS, bounded, seed=7, model_codes=codes, workers=1)
    assert set(reference["fits_long"].columns) <= set(result["fits_long"].columns)
    assert set(result["fits_long"]["procedure"]) == {"hierarchical"}
    assert len(result["latents_long"]) == len(reference["latents_long"])
    assert set(result["hierarchical_population"]["model"]) == {"one_rate", "separate_rate"}
    eb.session_fit_table(result["fits_long"])  # same downstream table as the other procedures


def test_training_feedback_uses_marker_even_when_text_and_response_disagree():
    events = events_table([
        (0.0, "SimonConflict", "boundary"),
        (1.0, "Trn Stim: AB", "S143"), (1.3, "Trn Resp: left,correct", "S103"), (2.0, "FB: +1", "S  9"),
        (3.0, "Trn Stim: CD", "S143"), (3.3, "Trn Resp: right,incorrect", "S103"), (4.0, "FB: 0", "S  8"),
        (5.0, "Trn Stim: EF", "S143"), (6.0, "FB: +1", "S 7"),
    ])
    trials, errors = task_events.training_trials(events, EVENTS, KEYS)
    assert not errors
    assert trials.feedback_valence.tolist() == ["negative", "positive", "no_response"]
    assert trials.outcome.tolist() == [0.0, 1.0, ""]
    assert trials.model_included.tolist() == [True, True, False]
