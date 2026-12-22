"""Tests for the per-participant behavioural summary."""

import numpy as np
import pandas as pd
import pytest

from fbeeg.behavior_summary import behavior_summary, transfer_measures


def transfer_trials():
    # AB: chooses A; Go (A vs C, A vs E): chooses A once; NoGo (B vs D, B vs F): avoids B once
    rows = [("A", "B", "A", 0.5), ("A", "C", "A", 0.6), ("E", "A", "E", 0.7), ("B", "D", "D", 0.8), ("F", "B", "B", 1.0)]
    frame = pd.DataFrame(rows, columns=["option_1", "option_2", "chosen_option", "response_time_sec"])
    frame["chose_objectively_better_option"] = [True, True, False, True, False]
    return frame


def test_transfer_measures_by_pair_type():
    values = transfer_measures(transfer_trials(), "x")
    assert (values["n_ab_trials_x"], values["n_go_trials_x"], values["n_nogo_trials_x"]) == (1, 2, 2)
    assert values["ab_accuracy_x"] == 1.0
    assert values["go_accuracy_x"] == 0.5 and values["nogo_accuracy_x"] == 0.5
    assert values["test_accuracy_x"] == pytest.approx(0.6)
    assert values["go_rt_x"] == pytest.approx(0.65) and values["nogo_rt_x"] == pytest.approx(0.9)
    assert values["nogo_minus_go_rt_x"] == pytest.approx(0.25)


def test_transfer_measures_without_trials_are_missing():
    values = transfer_measures(transfer_trials().iloc[0:0], "x")
    assert values["n_test_usable_x"] == 0 and np.isnan(values["go_minus_nogo_x"])


def test_behavior_summary_counts_and_suffixes():
    participants = pd.DataFrame({"participant_id": ["sub-001"], "participant_number": [1], "original_id": [501], "sex_code": [1],
                                 "sex_label": ["female"], "age_years": [20], "bdi_total": [3], "stai_trait_total": [40], "bdi_group": ["low"]})
    test = transfer_trials().assign(participant_id="sub-001", phase="test", usable_for_test_behavior_first_response=True)
    training = pd.DataFrame({"participant_id": ["sub-001"] * 3, "phase": ["training"] * 3, "usable_for_test_behavior_first_response": False,
                             "chose_objectively_better_option": [True, False, True], "reward": [1, 0, 1], "response_time_sec": [0.4, 0.5, 0.6]})
    trials = pd.concat([training, test], ignore_index=True)
    summary = behavior_summary(participants, trials, training.iloc[:2], test.iloc[:4])
    row = summary.iloc[0]
    assert (row["n_training_total"], row["n_training_rl_usable"], row["n_training_rl_excluded"]) == (3, 2, 1)
    assert row["train_accuracy"] == 0.5 and row["mean_train_reward"] == 0.5
    assert row["n_test_usable_first_response"] == 5 and row["n_test_usable_single_response"] == 4
    assert str(summary["n_go_trials_single_response"].dtype) == "Int64"
