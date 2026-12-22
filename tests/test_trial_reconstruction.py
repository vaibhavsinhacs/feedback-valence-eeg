"""Tests for the reconstruction of ds003474 trials from BIDS event files."""

import pandas as pd
import pytest

from fbeeg import config
from fbeeg.trial_reconstruction import TRIAL_COLUMNS, participant_trials, read_event_file, reconstruct_trials, trial_counts

SETTINGS = config.load_analysis_config()["events"]["ds003474"]

# onset, trial_type
EVENTS = [
    (1.0, "Train Stim: A B"),      # trial 1: left response chooses B; positive feedback
    (1.5, "Left response"),
    (2.0, "Feedback: Correct"),
    (3.0, "Train Stim: C D"),      # trial 2: two responses, the last before feedback is used; duplicate feedback after STATUS
    (3.4, "Left response"),
    (3.6, "Right response"),
    (4.0, "Feedback: Incorrect"),
    (4.1, "STATUS"),
    (4.2, "Feedback: Correct"),
    (5.0, "Train Stim: E F"),      # trial 3: no feedback; not used for model fitting
    (5.5, "Right response"),
    (6.0, "Test Stim: A C"),       # trial 4: test, one side
    (6.7, "Right response"),
    (6.9, "Right response"),
    (7.0, "Test Stim: B D"),       # trial 5: test, mixed sides
    (7.3, "Left response"),
    (7.4, "Right response"),
]


def write_events(path):
    rows = ["onset\tduration\tsample\ttrial_type\tvalue"]
    rows += [f"{onset}\t0\t{int(onset * 500)}\t{label}\t{index}" for index, (onset, label) in enumerate(EVENTS)]
    path.write_text("\n".join(rows) + "\n")
    return path


@pytest.fixture
def trials(tmp_path):
    events = read_event_file(write_events(tmp_path / "events.tsv"))
    return participant_trials(events, "sub-001", 1, 501, "sub-001/eeg/events.tsv", SETTINGS).set_index("trial_number_all")


def test_columns_and_phases(trials):
    assert sorted(trials.reset_index().columns) == sorted(TRIAL_COLUMNS)
    assert trials["phase"].tolist() == ["training"] * 3 + ["test"] * 2
    assert trials["trial_number_phase"].tolist() == [1, 2, 3, 1, 2]


def test_response_side_maps_to_symbol(trials):
    assert (trials.loc[1, "chosen_option"], trials.loc[1, "unchosen_option"]) == ("B", "A")
    assert not trials.loc[1, "chose_objectively_better_option"]
    assert trials.loc[4, "chosen_option"] == "A"


def test_last_response_before_first_feedback(trials):
    row = trials.loc[2]
    assert row["response_side"] == "right" and row["chosen_option"] == "C"
    assert row["reward"] == 0 and row["feedback_valence"] == "negative"
    assert row["raw_feedback_count"] == 2 and row["duplicate_feedback_after_status"]
    assert row["response_time_sec"] == pytest.approx(0.6)
    assert row["usable_for_rl"]


def test_missing_feedback_and_mixed_sides(trials):
    assert not trials.loc[3, "usable_for_rl"] and trials.loc[3, "exclusion_reason"] == "missing_training_feedback"
    assert trials.loc[4, "repeated_response_same_side"] and trials.loc[4, "usable_for_test_behavior"]
    assert trials.loc[5, "mixed_response_sides"] and not trials.loc[5, "usable_for_test_behavior"]
    assert trials.loc[5, "usable_for_test_behavior_first_response"]
    assert trials.loc[5, "exclusion_reason"] == "mixed_test_response_sides"


def test_reconstruct_trials_reads_one_file_per_participant(tmp_path):
    (tmp_path / "sub-001" / "eeg").mkdir(parents=True)
    write_events(tmp_path / "sub-001" / "eeg" / "sub-001_task-x_events.tsv")
    participants = pd.DataFrame({"participant_id": ["sub-001"], "participant_number": [1], "original_id": [501]})
    table = reconstruct_trials(participants, tmp_path, SETTINGS)
    counts = trial_counts(table)
    assert counts["trials"] == 5 and counts["usable_for_rl"] == 2 and counts["usable_for_test_behavior"] == 1
    assert counts["training_multiple_feedback"] == 1 and counts["test_mixed_sides"] == 1
    assert str(table["phase"].dtype) == "category" and str(table["reward"].dtype) == "Int64"
    (tmp_path / "sub-001" / "eeg" / "sub-001_task-y_events.tsv").write_text("onset\n")
    with pytest.raises(ValueError):
        reconstruct_trials(participants, tmp_path, SETTINGS)
