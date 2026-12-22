"""Recording census, event integrity and session cohorts of ds004532.

ds004532 combines Study 1 (one untreated session per participant) and Study 2 (two sessions per participant,
placebo and cabergoline); see the dataset README.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
from scipy.io import loadmat

from .config import sha256_file

QUESTIONNAIRE_COLUMNS = ["ID", "BDI", "BIS", "BAS_Rew", "BAS_Fun", "BAS_Drv", "BAS", "questionnaire_source"]
COHORT_COLUMNS = [
    "participant_id", "Original_ID", "Study", "session_id", "condition", "cohort_role", "training_stimulus_trials",
    "positive_feedback_trials", "negative_feedback_trials", "no_response_trials", "valid_feedback_trials", "BDI", "BIS",
    "historical_data_note",
]
EXCLUSION_COLUMNS = [
    "participant_id", "Original_ID", "Study", "session_id", "condition", "cohort_role", "training_stimulus_trials",
    "choice_response_trials", "no_response_trials", "positive_feedback_trials", "negative_feedback_trials",
    "valid_feedback_trials", "stimulus_response_accounting_exact", "choice_feedback_accounting_exact",
    "feedback_markers_known", "historical_data_note",
]


def last_integer(value: Any) -> int | None:
    """The last run of digits in ``str(value)`` as an integer, or None if there is none (e.g. "S  8" -> 8)."""
    matches = re.findall(r"(\d+)", str(value))
    return int(matches[-1]) if matches else None


def drug_condition(value: Any, aliases: Mapping[str, list[str]]) -> str:
    """Normalise a session drug label from ``sess1_Drug`` or ``sess2_Drug``.

    ``aliases`` maps condition -> accepted lower-case labels (e.g. ``placebo: [placebo, plac, p]``). A missing
    or empty value gives ``""``; an unknown label is returned in lower case.
    """
    text = str(value).strip().lower()
    for condition, labels in aliases.items():
        if text in labels:
            return condition
    return "" if text in {"", "nan", "none"} else text


def study1_questionnaires(path: str | Path) -> pd.DataFrame:
    """Questionnaire table of Study 1 from ``CC_Quex.mat`` (header ``Quex_HDR``, values ``Quex``)."""
    mat = loadmat(path, squeeze_me=True)
    headers = [str(value) for value in np.atleast_1d(mat["Quex_HDR"]).tolist()]
    frame = pd.DataFrame(np.asarray(mat["Quex"]), columns=headers)
    frame["ID"] = pd.to_numeric(frame["ID"], errors="raise").astype(int)
    frame["questionnaire_source"] = Path(path).name
    return frame


def study2_questionnaires(path: str | Path, id_range: tuple[int, int], renames: Mapping[str, str]) -> pd.DataFrame:
    """Questionnaire table of Study 2 from ``Drug Study Quex.xlsx`` (Sheet1), rows with ID in ``id_range`` (inclusive)."""
    frame = pd.read_excel(path, sheet_name="Sheet1").rename(columns=dict(renames))
    frame["ID"] = pd.to_numeric(frame["ID"], errors="coerce").dropna().astype(int)
    frame = frame.loc[frame["ID"].between(id_range[0], id_range[1], inclusive="both")].copy()
    frame["questionnaire_source"] = Path(path).name
    return frame


def participant_questionnaires(participants: pd.DataFrame, study1: pd.DataFrame, study2: pd.DataFrame) -> pd.DataFrame:
    """Attach questionnaire totals to participants by ``Original_ID``.

    Both studies' tables are stacked and sorted by (ID, source file); for an ID present in both, the row of the
    later source file is kept. ``participants`` is left-joined on ``Original_ID`` = ``ID``.
    """
    keep = lambda frame: frame[[c for c in QUESTIONNAIRE_COLUMNS if c in frame.columns]].copy()  # noqa: E731
    stacked = pd.concat([keep(study1), keep(study2)], ignore_index=True)
    stacked = stacked.sort_values(["ID", "questionnaire_source"]).drop_duplicates(subset=["ID"], keep="last")
    return participants.merge(stacked, left_on="Original_ID", right_on="ID", how="left", validate="one_to_one")


def expected_recordings(participants: pd.DataFrame, settings: Mapping[str, Any]) -> pd.DataFrame:
    """One row per expected recording session with its condition and cohort label.

    Study 1: ``ses-01``; condition ``untreated`` (cohort ``labels.study1_untreated``) if ``Original_ID`` is
    below ``study1_drug_study_min_id`` (300), else ``labels.early_placebo_condition`` (cohort
    ``labels.study1_early_placebo``): these were early drug-study participants who received placebo and form a
    separate group. Study 2: ``ses-01`` and ``ses-02`` with the drug of ``sess<k>_Drug`` in participants.tsv
    (cohort ``labels.study2_<condition>``, or ``labels.study2_unknown`` for any other label).
    """
    labels = settings["labels"]
    aliases = {k: list(v) for k, v in settings["drug_aliases"].items()}
    rows = []
    for participant in participants.itertuples(index=False):
        base = {"participant_id": str(participant.participant_id), "Original_ID": int(participant.Original_ID), "Study": str(participant.Study)}
        if base["Study"] == settings["study1_label"]:
            early = base["Original_ID"] >= int(settings["study1_drug_study_min_id"])
            rows.append({**base, "session_id": "ses-01", "condition": labels["early_placebo_condition"] if early else "untreated",
                         "cohort_role": labels["study1_early_placebo"] if early else labels["study1_untreated"]})
        elif base["Study"] == settings["study2_label"]:
            for k in (1, 2):
                condition = drug_condition(getattr(participant, f"sess{k}_Drug"), aliases)
                role = labels.get(f"study2_{condition}", labels["study2_unknown"]) if condition in aliases else labels["study2_unknown"]
                rows.append({**base, "session_id": f"ses-{k:02d}", "condition": condition, "cohort_role": role})
        else:
            raise ValueError(f"Unknown Study value: {base['Study']}")
    return pd.DataFrame(rows)


def event_counts(path: str | Path, bids_root: str | Path) -> dict[str, Any]:
    """Count training-phase stimuli, responses, omissions and feedback markers in one events file.

    Stimuli are rows whose trial_type starts with "Trn Stim:", responses "Trn Resp:", omissions
    "Trn No Response"; feedback rows start with "FB:" and are classified by the last integer of value
    (8 positive, 9 negative, 7 no-response marker, anything else unknown). Also returns the path relative to
    ``bids_root``, file size and SHA-256, the three integrity conditions and the omission encoding.
    """
    path = Path(path)
    events = pd.read_csv(path, sep="\t")
    missing = {"trial_type", "value", "onset"}.difference(events.columns)
    if missing:
        raise RuntimeError(f"{path}: missing columns {sorted(missing)}")
    trial_type = events["trial_type"].astype(str).str.strip()
    marker = events["value"].map(last_integer)
    feedback = trial_type.str.startswith("FB:")
    n_stimulus = int(trial_type.str.startswith("Trn Stim:").sum())
    n_choice = int(trial_type.str.startswith("Trn Resp:").sum())
    n_omission = int(trial_type.eq("Trn No Response").sum())
    n_positive = int((feedback & marker.eq(8)).sum())
    n_negative = int((feedback & marker.eq(9)).sum())
    n_marker7 = int((feedback & marker.eq(7)).sum())
    n_unknown = int((feedback & ~marker.isin([7, 8, 9])).sum())
    if n_omission > 0 and n_marker7 == 0:
        encoding = "Trn No Response without separate BIDS S7 row"
    elif n_marker7 > 0:
        encoding = "BIDS S7 row present"
    else:
        encoding = "no omissions"
    return {
        "events_path": str(path.relative_to(bids_root)),
        "events_file_size_bytes": path.stat().st_size,
        "events_sha256": sha256_file(path),
        "event_rows": int(len(events)),
        "training_stimulus_trials": n_stimulus,
        "choice_response_trials": n_choice,
        "no_response_trials": n_omission,
        "positive_feedback_trials": n_positive,
        "negative_feedback_trials": n_negative,
        "valid_feedback_trials": n_positive + n_negative,
        "bids_S7_feedback_rows": n_marker7,
        "unknown_feedback_rows": n_unknown,
        "status_rows": int(trial_type.str.upper().str.startswith("STATUS").sum()),
        "stimulus_response_accounting_exact": n_stimulus == n_choice + n_omission,
        "choice_feedback_accounting_exact": n_choice == n_positive + n_negative,
        "feedback_markers_known": n_unknown == 0,
        "omission_encoding": encoding,
    }


def recording_census(bids_root: str | Path, settings: Mapping[str, Any]) -> pd.DataFrame:
    """Census of every expected ds004532 recording: cohort, questionnaire totals, notes and event counts.

    Questionnaire totals (BDI, BIS, BAS scales) come from ``code/CC_Quex.mat`` (Study 1) and
    ``code/Resources for All Drug Subjs/Drug Study Quex.xlsx`` (Study 2), matched on ``Original_ID``; the
    dataset authors' notes (``code/NSF_Metadata.xlsx``, sheet "All") are copied for reference. Paths are in
    ``settings['files']``, relative to the BIDS root. One row per expected recording, in participant order;
    ``census_error`` is empty when the events file was read.
    """
    root = Path(bids_root)
    files = settings["files"]
    participants = pd.read_csv(root / "participants.tsv", sep="\t")
    participants["Original_ID"] = pd.to_numeric(participants["Original_ID"], errors="raise").astype(int)
    questionnaires = participant_questionnaires(
        participants, study1_questionnaires(root / files["study1_questionnaires"]),
        study2_questionnaires(root / files["study2_questionnaires"], tuple(settings["study2_id_range"]), settings["study2_renames"]))
    recordings = expected_recordings(participants, settings)

    notes = pd.read_excel(root / files["notes"], sheet_name="All")
    notes["ID"] = pd.to_numeric(notes["ID"], errors="coerce")
    notes = notes.loc[notes["ID"].notna()].copy()
    notes["ID"] = notes["ID"].astype(int)
    notes = notes[["ID", "Notes about Data", "DRUG SESSION"]].rename(
        columns={"Notes about Data": "historical_data_note", "DRUG SESSION": "historical_drug_session"})

    recordings = recordings.merge(questionnaires[["participant_id", *QUESTIONNAIRE_COLUMNS[1:]]], on="participant_id", how="left", validate="many_to_one")
    recordings = recordings.merge(notes, left_on="Original_ID", right_on="ID", how="left", validate="many_to_one").drop(columns=["ID"])

    rows = []
    for recording in recordings.itertuples(index=False):
        eeg_dir = root / recording.participant_id / recording.session_id / "eeg"
        events_files = sorted(eeg_dir.glob("*_events.tsv"))
        base = {
            "participant_id": recording.participant_id, "Original_ID": int(recording.Original_ID), "Study": recording.Study,
            "session_id": recording.session_id, "condition": recording.condition, "cohort_role": recording.cohort_role,
            **{c: getattr(recording, c) for c in QUESTIONNAIRE_COLUMNS[1:]},
            "historical_data_note": recording.historical_data_note, "historical_drug_session": recording.historical_drug_session,
            "eeg_directory_exists": eeg_dir.exists(), "events_file_count": len(events_files),
        }
        if len(events_files) != 1:
            rows.append({**base, "events_available": False, "census_error": "expected exactly one events TSV"})
            continue
        try:
            rows.append({**base, "events_available": True, "census_error": "", **event_counts(events_files[0], root)})
        except Exception as error:  # a file that cannot be read is recorded, not fatal
            rows.append({**base, "events_available": True, "census_error": f"{type(error).__name__}: {error}"})
    return pd.DataFrame(rows)


def event_integrity(census: pd.DataFrame) -> pd.Series:
    """True for recordings that pass the event integrity check.

    The events file was read without error, stimuli = responses + omissions, responses = positive + negative
    feedback, and no feedback marker is unknown.
    """
    return (census["events_available"].eq(True) & census["census_error"].fillna("").eq("")
            & census["stimulus_response_accounting_exact"].eq(True) & census["choice_feedback_accounting_exact"].eq(True)
            & census["feedback_markers_known"].eq(True))


def integrity_exclusions(census: pd.DataFrame) -> pd.DataFrame:
    """Recordings that fail the event integrity check, with their counts and notes."""
    return census.loc[~event_integrity(census), EXCLUSION_COLUMNS].copy()


def cohort_sessions(census: pd.DataFrame, cohort_role: str) -> pd.DataFrame:
    """Recordings of one cohort that pass the event integrity check, sorted by participant and session."""
    selected = census.loc[census["cohort_role"].eq(cohort_role) & event_integrity(census), COHORT_COLUMNS]
    return selected.sort_values(["participant_id", "session_id"]).reset_index(drop=True)


def trait_cohort(sessions: pd.DataFrame, traits: list[str]) -> pd.DataFrame:
    """Sessions whose participants have every listed trait score (non-missing after numeric conversion)."""
    present = np.ones(len(sessions), dtype=bool)
    for trait in traits:
        present &= pd.to_numeric(sessions[trait], errors="coerce").notna().to_numpy()
    return sessions.loc[present].copy()
