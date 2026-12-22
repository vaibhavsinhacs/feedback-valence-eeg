"""Tests for the ds004532 recording census, event integrity check and cohorts."""

import pandas as pd

from fbeeg import config
from fbeeg.recordings import (cohort_sessions, drug_condition, event_counts, event_integrity, expected_recordings,
                              integrity_exclusions, last_integer, trait_cohort)

SETTINGS = config.load_analysis_config()["datasets"]["ds004532"]["recordings"]
ALIASES = SETTINGS["drug_aliases"]


def test_last_integer_and_drug_condition():
    assert last_integer("S  8") == 8 and last_integer("FB 12 9") == 9 and last_integer("none") is None
    assert drug_condition(" Placebo", ALIASES) == "placebo" and drug_condition("Cab", ALIASES) == "cabergoline"
    assert drug_condition(float("nan"), ALIASES) == "" and drug_condition("other", ALIASES) == "other"


def test_expected_recordings_assigns_cohorts():
    participants = pd.DataFrame({"participant_id": ["sub-001", "sub-002", "sub-003"], "Original_ID": [102, 301, 320],
                                 "Study": ["Study 1", "Study 1", "Study 2"], "sess1_Drug": [None, None, "Cab"],
                                 "sess2_Drug": [None, None, "Placebo"]})
    recordings = expected_recordings(participants, SETTINGS)
    assert recordings["cohort_role"].tolist() == ["study1_untreated", "study1_early_placebo", "study2_cabergoline", "study2_placebo"]
    assert recordings["session_id"].tolist() == ["ses-01", "ses-01", "ses-01", "ses-02"]


def test_event_counts_and_integrity(tmp_path):
    rows = [("Trn Stim: AB", "S 1"), ("Trn Resp: left,correct", "S 2"), ("FB: +1", "S  8"),
            ("Trn Stim: CD", "S 1"), ("Trn Resp: right,incorrect", "S 3"), ("FB: 0", "S  9"),
            ("Trn Stim: EF", "S 1"), ("Trn No Response", "S 4"), ("STATUS", "x")]
    path = tmp_path / "sub-001" / "ses-01" / "eeg" / "sub-001_ses-01_task-PST_events.tsv"
    path.parent.mkdir(parents=True)
    path.write_text("onset\ttrial_type\tvalue\n" + "".join(f"{i}\t{t}\t{v}\n" for i, (t, v) in enumerate(rows)))
    counts = event_counts(path, tmp_path)
    assert counts["events_path"] == "sub-001/ses-01/eeg/sub-001_ses-01_task-PST_events.tsv"
    assert (counts["training_stimulus_trials"], counts["choice_response_trials"], counts["no_response_trials"]) == (3, 2, 1)
    assert (counts["positive_feedback_trials"], counts["negative_feedback_trials"], counts["status_rows"]) == (1, 1, 1)
    assert counts["stimulus_response_accounting_exact"] and counts["choice_feedback_accounting_exact"] and counts["feedback_markers_known"]
    assert counts["omission_encoding"] == "Trn No Response without separate BIDS S7 row"


def census_rows():
    base = {"Original_ID": 102, "Study": "Study 1", "condition": "untreated", "cohort_role": "study1_untreated", "events_available": True,
            "census_error": "", "training_stimulus_trials": 360, "choice_response_trials": 360, "no_response_trials": 0,
            "positive_feedback_trials": 180, "negative_feedback_trials": 180, "valid_feedback_trials": 360,
            "stimulus_response_accounting_exact": True, "choice_feedback_accounting_exact": True, "feedback_markers_known": True,
            "BDI": 5.0, "BIS": 20.0, "historical_data_note": ""}
    return pd.DataFrame([{**base, "participant_id": "sub-002", "session_id": "ses-01"},
                         {**base, "participant_id": "sub-001", "session_id": "ses-01", "BIS": float("nan")},
                         {**base, "participant_id": "sub-003", "session_id": "ses-01", "choice_feedback_accounting_exact": False}])


def test_cohort_sessions_exclusions_and_trait_cohort():
    census = census_rows()
    assert event_integrity(census).tolist() == [True, True, False]
    assert integrity_exclusions(census)["participant_id"].tolist() == ["sub-003"]
    sessions = cohort_sessions(census, "study1_untreated")
    assert sessions["participant_id"].tolist() == ["sub-001", "sub-002"]
    assert trait_cohort(sessions, ["BDI", "BIS"])["participant_id"].tolist() == ["sub-002"]
