"""Trials of the probabilistic selection task reconstructed from BIDS event files (ds003474).

One row per stimulus event, with the chosen option, feedback, timing, data-quality flags and usability for analysis.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

MISSING_VALUES = ["n/a", "N/A", "NA", ""]

TRIAL_COLUMNS = [
    "trial_id", "participant_id", "participant_number", "original_id", "trial_number_all", "trial_number_phase", "phase",
    "source_event_file", "stimulus_source_event_row", "response_source_event_row", "feedback_source_event_row",
    "stimulus_onset_sec", "response_onset_sec", "feedback_onset_sec", "response_time_sec",
    "feedback_delay_from_response_sec", "feedback_delay_from_stimulus_sec",
    "stimulus_sample", "response_sample", "feedback_sample",
    "stimulus_value_code", "response_value_code", "feedback_value_code",
    "option_1", "option_2", "stimulus_pair_ordered", "stimulus_pair_unordered",
    "option_1_reinforcement_probability", "option_2_reinforcement_probability",
    "objectively_better_option", "objectively_worse_option", "response_side", "chosen_option", "unchosen_option",
    "chosen_reinforcement_probability", "unchosen_reinforcement_probability", "chose_objectively_better_option",
    "feedback_valence", "reward",
    "raw_response_count", "raw_pre_feedback_response_count", "raw_post_feedback_response_count", "raw_feedback_count",
    "raw_status_count",
    "repeated_response_same_side", "mixed_response_sides", "duplicate_feedback_after_status",
    "feedback_before_first_response", "missing_selected_response", "missing_training_feedback",
    "ambiguous_response_mapping", "temporal_order_valid",
    "usable_for_rl", "usable_for_test_behavior", "usable_for_test_behavior_first_response",
    "response_selection_rule", "feedback_selection_rule", "exclusion_reason", "participant_source", "trial_source",
]

STRING_COLUMNS = [
    "trial_id", "participant_id", "source_event_file", "stimulus_value_code", "response_value_code", "feedback_value_code",
    "option_1", "option_2", "stimulus_pair_ordered", "stimulus_pair_unordered", "objectively_better_option",
    "objectively_worse_option", "response_side", "chosen_option", "unchosen_option", "feedback_valence",
    "response_selection_rule", "feedback_selection_rule", "exclusion_reason", "participant_source", "trial_source",
]
INTEGER_COLUMNS = [
    "participant_number", "original_id", "trial_number_all", "trial_number_phase", "stimulus_source_event_row",
    "response_source_event_row", "feedback_source_event_row", "reward", "raw_response_count",
    "raw_pre_feedback_response_count", "raw_post_feedback_response_count", "raw_feedback_count", "raw_status_count",
]
FLOAT_COLUMNS = [
    "stimulus_onset_sec", "response_onset_sec", "feedback_onset_sec", "response_time_sec",
    "feedback_delay_from_response_sec", "feedback_delay_from_stimulus_sec", "stimulus_sample", "response_sample",
    "feedback_sample", "option_1_reinforcement_probability", "option_2_reinforcement_probability",
    "chosen_reinforcement_probability", "unchosen_reinforcement_probability",
]
BOOLEAN_COLUMNS = [
    "chose_objectively_better_option", "repeated_response_same_side", "mixed_response_sides",
    "duplicate_feedback_after_status", "feedback_before_first_response", "missing_selected_response",
    "missing_training_feedback", "ambiguous_response_mapping", "temporal_order_valid", "usable_for_rl",
    "usable_for_test_behavior", "usable_for_test_behavior_first_response",
]


def read_event_file(path: str | Path) -> pd.DataFrame:
    """Read a BIDS ``*_events.tsv`` file as text, adding numeric timing.

    Adds ``source_event_row`` (0-based, ``Int64``) and float ``onset_numeric``, ``duration_numeric`` and
    ``sample_numeric`` (unparseable values are NaN).
    """
    events = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=True, na_values=MISSING_VALUES)
    events["source_event_row"] = pd.Series(range(len(events)), dtype="Int64")
    for source, numeric in [("onset", "onset_numeric"), ("duration", "duration_numeric"), ("sample", "sample_numeric")]:
        events[numeric] = pd.to_numeric(events[source], errors="coerce")
    return events


def _text(value: Any) -> str | None:
    return None if value is None or (not isinstance(value, str) and pd.isna(value)) else value


def _number(value: Any) -> float:
    return np.nan if value is None or pd.isna(value) else float(value)


def exclusion_reason(phase: str, missing_response: bool, missing_feedback: bool, feedback_before_response: bool,
                     mixed_sides: bool, order_valid: bool) -> str:
    """Semicolon-separated reasons a trial is not used (``"none"`` if it is).

    Reasons, in this order: ``missing_selected_response``; ``missing_training_feedback`` (learning phase);
    ``feedback_before_response``; ``mixed_test_response_sides`` (transfer phase);
    ``invalid_stimulus_response_feedback_order`` (learning phase with response and feedback present).
    """
    reasons = []
    if missing_response:
        reasons.append("missing_selected_response")
    if phase == "training" and missing_feedback:
        reasons.append("missing_training_feedback")
    if feedback_before_response:
        reasons.append("feedback_before_response")
    if phase == "test" and mixed_sides:
        reasons.append("mixed_test_response_sides")
    if phase == "training" and not missing_response and not missing_feedback and not order_valid:
        reasons.append("invalid_stimulus_response_feedback_order")
    return ";".join(reasons) if reasons else "none"


def participant_trials(events: pd.DataFrame, participant_id: str, participant_number: int, original_id: int,
                       source_event_file: str, settings: Mapping[str, Any]) -> pd.DataFrame:
    """Reconstruct every stimulus-defined trial of one participant (columns ``TRIAL_COLUMNS``, untyped).

    A trial is the window from one stimulus event (``settings['stimulus_pattern']``, e.g. "Train Stim: X Y" or
    "Test Stim: X Y") to the next. Learning (training) phase: the first feedback event is the trial's feedback and
    the response is the last response before it; without feedback the first response is kept for description and
    the trial is not used for fitting; later responses and feedback events are ignored. Transfer (test) phase: the
    response is the first response event; there is no feedback, and responses on both sides are flagged as
    ambiguous. ``response_choice`` maps side to the symbol position chosen (left: second symbol, right: first);
    the objectively better symbol of a pair has the higher ``reward_probabilities`` value (A-F: 0.8, 0.2, 0.7,
    0.3, 0.6, 0.4). A learning trial is usable for fitting with a response, feedback, chosen symbol and reward,
    onsets stimulus < response < feedback, and no feedback before the first response. A transfer trial is usable
    with a response, a chosen symbol and stimulus < response (``usable_for_test_behavior_first_response``), and
    additionally responses on one side only (``usable_for_test_behavior``).
    """
    pattern = re.compile(settings["stimulus_pattern"])
    phase_labels = dict(settings["phase_labels"])
    response_labels = dict(settings["response_labels"])
    feedback_labels = {k: (v["valence"], int(v["reward"])) for k, v in settings["feedback_labels"].items()}
    status_label = settings["status_label"]
    choice_position = {side: int(position) for side, position in settings["response_choice"].items()}
    probability = {symbol: float(p) for symbol, p in settings["reward_probabilities"].items()}

    types = [_text(v) for v in events["trial_type"].tolist()]
    values = [_text(v) for v in events["value"].tolist()]
    onsets = events["onset_numeric"].to_numpy(dtype=float)
    samples = events["sample_numeric"].to_numpy(dtype=float)
    n_events = len(events)

    stimuli = []
    for row, label in enumerate(types):
        match = pattern.fullmatch(label) if label is not None else None
        if match is not None:
            stimuli.append((row, phase_labels[match.group(1)], match.group(2), match.group(3)))

    phase_counts = {"training": 0, "test": 0}
    records = []
    for number, (row, phase, option_1, option_2) in enumerate(stimuli, start=1):
        end = stimuli[number][0] if number < len(stimuli) else n_events
        window = range(row + 1, end)
        phase_counts[phase] += 1
        responses = [i for i in window if types[i] in response_labels]
        feedbacks = [i for i in window if types[i] in feedback_labels]
        statuses = [i for i in window if types[i] == status_label]

        first_feedback = feedbacks[0] if feedbacks else None
        if first_feedback is None:
            before, after = responses, []
        else:
            before = [i for i in responses if i < first_feedback]
            after = [i for i in responses if i > first_feedback]

        if phase == "training":
            if first_feedback is not None:
                response = before[-1] if before else None
                response_rule = "last_response_before_first_feedback"
            else:
                response = responses[0] if responses else None
                response_rule = "first_response_when_feedback_missing"
            feedback = first_feedback
            feedback_rule = "first_feedback"
        else:
            response = responses[0] if responses else None
            feedback = None
            response_rule = "first_response"
            feedback_rule = "not_applicable_test_phase"

        sides = [response_labels[types[i]] for i in responses]
        repeated_same_side = len(sides) > 1 and len(set(sides)) == 1
        mixed_sides = len(set(sides)) > 1
        duplicate_after_status = False
        if len(feedbacks) > 1:
            duplicate_after_status = any(feedbacks[0] + 1 <= i <= feedbacks[1] - 1 for i in statuses)
        feedback_before_response = phase == "training" and feedback is not None and bool(responses) and not before

        side = response_labels[types[response]] if response is not None else None
        options = (option_1, option_2)
        if side is None:
            chosen = unchosen = None
        else:
            chosen = options[choice_position[side] - 1]
            unchosen = options[2 - choice_position[side]]
        p1, p2 = probability[option_1], probability[option_2]
        better, worse = (option_1, option_2) if p1 > p2 else (option_2, option_1) if p2 > p1 else (None, None)
        if chosen is None:
            chosen_p = unchosen_p = np.nan
            chose_better: Any = pd.NA
        else:
            chosen_p, unchosen_p = probability[chosen], probability[unchosen]
            chose_better = chosen == better
        valence, reward = feedback_labels[types[feedback]] if feedback is not None else (None, None)

        stimulus_onset = _number(onsets[row])
        response_onset = _number(onsets[response]) if response is not None else np.nan
        feedback_onset = _number(onsets[feedback]) if feedback is not None else np.nan
        finite = np.isfinite
        response_time = response_onset - stimulus_onset if finite(response_onset) and finite(stimulus_onset) else np.nan
        delay_response = feedback_onset - response_onset if finite(feedback_onset) and finite(response_onset) else np.nan
        delay_stimulus = feedback_onset - stimulus_onset if finite(feedback_onset) and finite(stimulus_onset) else np.nan

        missing_response = response is None
        missing_feedback = phase == "training" and feedback is None
        if phase == "training":
            order_valid = bool(response is not None and feedback is not None and finite(stimulus_onset) and finite(response_onset)
                               and finite(feedback_onset) and stimulus_onset < response_onset < feedback_onset)
        else:
            order_valid = bool(response is not None and finite(stimulus_onset) and finite(response_onset) and stimulus_onset < response_onset)
        ambiguous = bool((phase == "test" and mixed_sides) or feedback_before_response
                         or (phase == "training" and feedback is None and mixed_sides))
        usable_rl = bool(phase == "training" and response is not None and feedback is not None and chosen is not None
                         and reward is not None and order_valid and not feedback_before_response)
        usable_test_first = bool(phase == "test" and response is not None and chosen is not None and order_valid)
        usable_test_single = usable_test_first and not mixed_sides

        records.append({
            "trial_id": f"{participant_id}_trial-{number:03d}",
            "participant_id": participant_id,
            "participant_number": participant_number,
            "original_id": original_id,
            "trial_number_all": number,
            "trial_number_phase": phase_counts[phase],
            "phase": phase,
            "source_event_file": source_event_file,
            "stimulus_source_event_row": row,
            "response_source_event_row": response if response is not None else pd.NA,
            "feedback_source_event_row": feedback if feedback is not None else pd.NA,
            "stimulus_onset_sec": stimulus_onset,
            "response_onset_sec": response_onset,
            "feedback_onset_sec": feedback_onset,
            "response_time_sec": response_time,
            "feedback_delay_from_response_sec": delay_response,
            "feedback_delay_from_stimulus_sec": delay_stimulus,
            "stimulus_sample": _number(samples[row]),
            "response_sample": _number(samples[response]) if response is not None else np.nan,
            "feedback_sample": _number(samples[feedback]) if feedback is not None else np.nan,
            "stimulus_value_code": values[row],
            "response_value_code": values[response] if response is not None else None,
            "feedback_value_code": values[feedback] if feedback is not None else None,
            "option_1": option_1,
            "option_2": option_2,
            "stimulus_pair_ordered": f"{option_1}{option_2}",
            "stimulus_pair_unordered": "".join(sorted([option_1, option_2])),
            "option_1_reinforcement_probability": p1,
            "option_2_reinforcement_probability": p2,
            "objectively_better_option": better,
            "objectively_worse_option": worse,
            "response_side": side,
            "chosen_option": chosen,
            "unchosen_option": unchosen,
            "chosen_reinforcement_probability": chosen_p,
            "unchosen_reinforcement_probability": unchosen_p,
            "chose_objectively_better_option": chose_better,
            "feedback_valence": valence,
            "reward": pd.NA if reward is None else reward,
            "raw_response_count": len(responses),
            "raw_pre_feedback_response_count": len(before),
            "raw_post_feedback_response_count": len(after),
            "raw_feedback_count": len(feedbacks),
            "raw_status_count": len(statuses),
            "repeated_response_same_side": repeated_same_side,
            "mixed_response_sides": mixed_sides,
            "duplicate_feedback_after_status": duplicate_after_status,
            "feedback_before_first_response": feedback_before_response,
            "missing_selected_response": missing_response,
            "missing_training_feedback": missing_feedback,
            "ambiguous_response_mapping": ambiguous,
            "temporal_order_valid": order_valid,
            "usable_for_rl": usable_rl,
            "usable_for_test_behavior": usable_test_single,
            "usable_for_test_behavior_first_response": usable_test_first,
            "response_selection_rule": response_rule,
            "feedback_selection_rule": feedback_rule,
            "exclusion_reason": exclusion_reason(phase, missing_response, missing_feedback, feedback_before_response, mixed_sides, order_valid),
            "participant_source": settings["participant_source"],
            "trial_source": settings["trial_source"],
        })
    return pd.DataFrame.from_records(records, columns=TRIAL_COLUMNS)


def set_trial_dtypes(trials: pd.DataFrame) -> pd.DataFrame:
    """Set column types: text ``string``, counts and identifiers ``Int64``, times and probabilities ``Float64``,
    flags ``boolean``, and ``phase`` an ordered categorical (training < test).
    """
    trials = trials.copy()
    for column in STRING_COLUMNS:
        trials[column] = trials[column].astype("string")
    for column in INTEGER_COLUMNS:
        trials[column] = pd.to_numeric(trials[column], errors="coerce").astype("Int64")
    for column in FLOAT_COLUMNS:
        trials[column] = pd.to_numeric(trials[column], errors="coerce").astype("Float64")
    for column in BOOLEAN_COLUMNS:
        trials[column] = trials[column].astype("boolean")
    trials["phase"] = trials["phase"].astype(pd.CategoricalDtype(["training", "test"], ordered=True))
    return trials[TRIAL_COLUMNS]


def reconstruct_trials(participants: pd.DataFrame, bids_root: str | Path, settings: Mapping[str, Any]) -> pd.DataFrame:
    """Reconstruct every participant's trials from the one ``*_events.tsv`` under ``<bids_root>/<participant_id>``.

    Returns all trials typed by :func:`set_trial_dtypes`, sorted by participant and trial number; raises ValueError
    if a participant has no events file or more than one.
    """
    root = Path(bids_root)
    frames, errors = [], []
    for row in participants.sort_values("participant_number", kind="stable").itertuples(index=False):
        pid = str(row.participant_id)
        paths = sorted((root / pid).rglob("*_events.tsv"))
        if len(paths) != 1:
            errors.append(f"{pid}: {len(paths)} event files")
            continue
        relative = str(paths[0].relative_to(root))
        frames.append(participant_trials(read_event_file(paths[0]), pid, int(row.participant_number), int(row.original_id), relative, settings))
    if errors:
        raise ValueError("Each participant needs exactly one events file: " + "; ".join(errors))
    trials = set_trial_dtypes(pd.concat(frames, ignore_index=True))
    return trials.sort_values(["participant_number", "trial_number_all"], kind="stable").reset_index(drop=True)


def trial_counts(trials: pd.DataFrame) -> dict[str, int]:
    """Counts used to check a reconstruction: trials per phase, usable trials, and flagged windows."""
    training = trials["phase"].eq("training")
    test = trials["phase"].eq("test")
    return {
        "participants": int(trials["participant_id"].nunique()),
        "trials": len(trials),
        "training_trials": int(training.sum()),
        "test_trials": int(test.sum()),
        "usable_for_rl": int(trials["usable_for_rl"].sum()),
        "test_with_response": int((test & ~trials["missing_selected_response"]).sum()),
        "test_mixed_sides": int((test & trials["mixed_response_sides"]).sum()),
        "usable_for_test_behavior": int(trials["usable_for_test_behavior"].sum()),
        "training_without_feedback": int((training & trials["missing_training_feedback"]).sum()),
        "training_multiple_feedback": int((training & trials["raw_feedback_count"].gt(1)).sum()),
        "feedback_before_response": int(trials["feedback_before_first_response"].sum()),
    }
