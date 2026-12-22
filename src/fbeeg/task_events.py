"""Training-phase trials of the probabilistic selection task reconstructed from BIDS event files (ds004532)."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Mapping

import pandas as pd

STIMULUS = re.compile(r"^Trn Stim:\s*([A-F]{2})\s*$", re.IGNORECASE)
RESPONSE = re.compile(r"^Trn Resp:\s*(left|right)\s*,\s*(correct|incorrect)\s*$", re.IGNORECASE)


def bids_label(value: Any, prefix: str) -> str:
    """BIDS entity label with its prefix, e.g. bids_label('001', 'sub') -> 'sub-001'."""
    text = str(value).strip()
    return text if text.startswith(f"{prefix}-") else f"{prefix}-{text}"


def events_file(root: Path, participant_id: str, session_id: str, task: str) -> Path:
    """Path of the events file of one recording: <root>/<sub>/<ses>/eeg/<sub>_<ses>_task-<task>_events.tsv.

    Otherwise the single ``*_task-<task>_events.tsv`` in the recording's eeg folder; raises if not exactly one.
    """
    root = Path(root)
    exact = root / participant_id / session_id / "eeg" / f"{participant_id}_{session_id}_task-{task}_events.tsv"
    if exact.exists():
        return exact
    matches = sorted(root.glob(f"{participant_id}/{session_id}/eeg/*_task-{task}_events.tsv"))
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected one events file for {participant_id} {session_id}; found {len(matches)} under {root}.")
    return matches[0]


def read_events(path: Path) -> pd.DataFrame:
    """Events table with every column read as text (no missing-value conversion)."""
    return pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)


def _marker_number(value: Any) -> int | None:
    digits = "".join(character for character in str(value) if character.isdigit())
    return int(digits) if digits else None


def training_trials(
    events: pd.DataFrame,
    settings: Mapping[str, Any],
    keys: Mapping[str, str],
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Reconstruct the training trials of one recording from its events (onset, trial_type, value as text).

    Each trial is "Trn Stim: XY" (X shown left, Y right), then "Trn Resp: left|right,correct|incorrect"
    (absent on no-response trials), then marker S7 | S8 | S9 (no response | positive | negative feedback).
    The chosen symbol is X for a left and Y for a right response; recorded correctness is compared with that
    implied by the chosen symbol (``optimal_symbols``: A, C, E of pairs AB, CD, EF). A trial is
    ``model_included`` when it has a response and S8 (outcome 1) or S9 (outcome 0). ``keys`` are copied to
    every row. Returns one row per stimulus closed by a marker, in event order, and the list of sequence
    errors (stimulus before the previous trial closed, invalid pair, duplicate response, feedback without
    response, no-response marker after a response, trial open at file end).
    """
    valid_pairs = {str(p) for p in settings["valid_pairs"]}
    optimal = {str(s) for s in settings["optimal_symbols"]}
    markers = settings["markers"]
    no_response, positive, negative = int(markers["no_response"]), int(markers["positive"]), int(markers["negative"])
    feedback_markers = {positive, negative}

    rows: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    pending: dict[str, Any] | None = None
    stimulus_count = 0
    completed_count = 0

    def error(kind: str, row_index: int, detail: str) -> None:
        errors.append({**keys, "event_row_index": int(row_index), "error_type": kind, "detail": detail})

    for row_index, event in events.iterrows():
        trial_type = str(event["trial_type"]).strip()
        onset = float(event["onset"])

        stimulus = STIMULUS.match(trial_type)
        if stimulus:
            if pending is not None:
                error("new_training_stimulus_before_prior_trial_closed", row_index, json.dumps(pending, sort_keys=True))
            stimulus_count += 1
            pair = stimulus.group(1).upper()
            if pair not in valid_pairs:
                error("invalid_training_pair", row_index, pair)
            pending = {
                "training_trial_index": stimulus_count,
                "stimulus_pair": pair,
                "stimulus_onset_s": onset,
                "stimulus_event_row": int(row_index),
                "response_side": None,
                "response_correct_label": None,
                "response_onset_s": None,
                "response_event_row": None,
            }
            continue

        response = RESPONSE.match(trial_type)
        if response:
            if pending is None:
                continue
            if pending["response_side"] is not None:
                error("duplicate_training_response", row_index, trial_type)
                continue
            pending["response_side"] = response.group(1).lower()
            pending["response_correct_label"] = response.group(2).lower() == "correct"
            pending["response_onset_s"] = onset
            pending["response_event_row"] = int(row_index)
            continue

        marker = _marker_number(event["value"])
        if marker not in {no_response, positive, negative} or pending is None:
            continue
        responded = pending["response_side"] is not None
        if marker in feedback_markers and not responded:
            error("feedback_without_training_response", row_index, f"marker={marker}; pending={json.dumps(pending, sort_keys=True)}")
            pending = None
            continue
        if marker == no_response and responded:
            error("no_response_marker_after_recorded_response", row_index, f"marker={marker}; pending={json.dumps(pending, sort_keys=True)}")

        pair = str(pending["stimulus_pair"])
        side = pending["response_side"]
        chosen = unchosen = ""
        correct_reconstructed: bool | None = None
        response_time: float | None = None
        if responded:
            chosen = pair[0] if side == "left" else pair[1]
            unchosen = pair[1] if side == "left" else pair[0]
            correct_reconstructed = chosen in optimal
            response_time = float(pending["response_onset_s"] - pending["stimulus_onset_s"])
            completed_count += 1

        outcome: float | None = None
        valence = "no_response"
        if marker == positive:
            outcome, valence = 1.0, "positive"
        elif marker == negative:
            outcome, valence = 0.0, "negative"

        rows.append(
            {
                **keys,
                "training_trial_index": int(pending["training_trial_index"]),
                "completed_trial_index": completed_count if responded else "",
                "stimulus_pair": pair,
                "left_symbol": pair[0],
                "right_symbol": pair[1],
                "response_side": side or "",
                "chosen_symbol": chosen,
                "unchosen_symbol": unchosen,
                "response_correct_label": bool(pending["response_correct_label"]) if responded else "",
                "response_correct_reconstructed": bool(correct_reconstructed) if responded else "",
                "response_label_matches_reconstruction": (
                    bool(pending["response_correct_label"]) == bool(correct_reconstructed) if responded else ""
                ),
                "stimulus_onset_s": float(pending["stimulus_onset_s"]),
                "response_onset_s": float(pending["response_onset_s"]) if responded else "",
                "feedback_onset_s": onset,
                "response_time_s": response_time if response_time is not None else "",
                "feedback_delay_s": onset - float(pending["response_onset_s"]) if responded else "",
                "feedback_marker": marker,
                "feedback_valence": valence,
                "outcome": outcome if outcome is not None else "",
                "model_included": bool(responded and marker in feedback_markers),
                "stimulus_event_row": int(pending["stimulus_event_row"]),
                "response_event_row": pending["response_event_row"] if responded else "",
                "feedback_event_row": int(row_index),
            }
        )
        pending = None

    if pending is not None:
        error("unterminated_training_trial_at_file_end", len(events), json.dumps(pending, sort_keys=True))
    return pd.DataFrame(rows), errors


def recording_summary(
    events: pd.DataFrame,
    trials: pd.DataFrame,
    errors: list[dict[str, Any]],
    settings: Mapping[str, Any],
    keys: Mapping[str, str],
) -> dict[str, Any]:
    """Trial and error counts of one recording, with optimal-choice rate and mean RT of the model trials."""
    markers = settings["markers"]
    included = trials.loc[trials["model_included"].eq(True)].copy() if not trials.empty else trials
    return {
        **keys,
        "event_rows": int(len(events)),
        "training_trials": int(len(trials)),
        "model_included_trials": int(len(included)),
        "no_response_trials": int(trials["feedback_marker"].eq(int(markers["no_response"])).sum()) if not trials.empty else 0,
        "positive_feedback_trials": int(trials["feedback_marker"].eq(int(markers["positive"])).sum()) if not trials.empty else 0,
        "negative_feedback_trials": int(trials["feedback_marker"].eq(int(markers["negative"])).sum()) if not trials.empty else 0,
        "optimal_choice_rate": float(pd.to_numeric(included["response_correct_reconstructed"]).mean()) if len(included) else math.nan,
        "mean_response_time_s": float(pd.to_numeric(included["response_time_s"]).mean()) if len(included) else math.nan,
        "sequence_errors": len(errors),
    }
