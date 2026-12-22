"""Per-participant behavioural summary of the probabilistic selection task (ds003474).

Learning-phase accuracy, reward and response time; transfer-phase AB, Go and NoGo measures (Frank et al. 2004).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

PARTICIPANT_FIELDS = ["sex_code", "sex_label", "age_years", "bdi_total", "stai_trait_total"]


def mean_or_nan(series: pd.Series) -> float:
    """Mean of the numeric non-missing values, or NaN if there are none."""
    values = pd.to_numeric(series, errors="coerce").dropna()
    return np.nan if values.empty else float(values.mean())


def _difference(a: float, b: float) -> float:
    return a - b if np.isfinite(a) and np.isfinite(b) else np.nan


def transfer_measures(trials: pd.DataFrame, suffix: str, better: str = "A", worse: str = "B") -> dict[str, Any]:
    """Transfer-phase accuracy and response time for AB, Go and NoGo pairs, names suffixed ``_<suffix>``.

    Frank et al. (2004), Science 306:1940-1943: AB pairs, accuracy = P(choose A); Go pairs (A with a symbol other
    than B), accuracy = P(choose A); NoGo pairs (B with a symbol other than A), accuracy = P(avoid B); plus
    Go - NoGo and NoGo - Go differences of accuracy and response time (seconds). ``better``/``worse``: A and B.
    """
    has_better = trials["option_1"].eq(better) | trials["option_2"].eq(better)
    has_worse = trials["option_1"].eq(worse) | trials["option_2"].eq(worse)
    ab, go, nogo = trials.loc[has_better & has_worse], trials.loc[has_better & ~has_worse], trials.loc[has_worse & ~has_better]
    go_accuracy = mean_or_nan(go["chosen_option"].eq(better).astype(float))
    nogo_accuracy = mean_or_nan(nogo["chosen_option"].ne(worse).astype(float))
    go_rt, nogo_rt = mean_or_nan(go["response_time_sec"]), mean_or_nan(nogo["response_time_sec"])
    values = {
        "n_test_usable": len(trials), "n_ab_trials": len(ab), "n_go_trials": len(go), "n_nogo_trials": len(nogo),
        "test_accuracy": mean_or_nan(trials["chose_objectively_better_option"]),
        "ab_accuracy": mean_or_nan(ab["chosen_option"].eq(better).astype(float)),
        "go_accuracy": go_accuracy, "nogo_accuracy": nogo_accuracy,
        "go_minus_nogo": _difference(go_accuracy, nogo_accuracy), "nogo_minus_go": _difference(nogo_accuracy, go_accuracy),
        "go_rt": go_rt, "nogo_rt": nogo_rt,
        "go_minus_nogo_rt": _difference(go_rt, nogo_rt), "nogo_minus_go_rt": _difference(nogo_rt, go_rt),
    }
    return {f"{name}_{suffix}": value for name, value in values.items()}


def behavior_summary(participants: pd.DataFrame, trials: pd.DataFrame, fitting_trials: pd.DataFrame,
                     single_response_trials: pd.DataFrame) -> pd.DataFrame:
    """One row per participant (ascending participant number): identifiers, scores, learning and transfer measures.

    Learning-phase measures use ``fitting_trials`` (training accuracy = proportion choosing the more often
    rewarded symbol; n_training_rl_excluded = all training trials minus fitting trials). Transfer measures are
    computed twice: on test trials scored by the first response in the window (suffix ``first_response``) and on
    ``single_response_trials``, whose responses were all on one side (suffix ``single_response``).
    """
    phase = trials["phase"].astype("string")
    first_response = trials.loc[phase.eq("test") & trials["usable_for_test_behavior_first_response"].fillna(False)]
    training = trials.loc[phase.eq("training")]
    records = []
    for participant in participants.sort_values("participant_number", kind="stable").itertuples(index=False):
        pid = str(participant.participant_id)
        fitting = fitting_trials.loc[fitting_trials["participant_id"].astype(str).eq(pid)]
        n_training = int(training["participant_id"].astype(str).eq(pid).sum())
        record = {
            "participant_id": pid,
            "participant_number": int(participant.participant_number),
            "original_id": int(participant.original_id),
            **{field: getattr(participant, field) for field in PARTICIPANT_FIELDS},
            "bdi_group": pd.NA if pd.isna(participant.bdi_group) else str(participant.bdi_group),
            "n_training_total": n_training,
            "n_training_rl_usable": len(fitting),
            "n_training_rl_excluded": n_training - len(fitting),
            "train_accuracy": mean_or_nan(fitting["chose_objectively_better_option"]),
            "mean_train_reward": mean_or_nan(fitting["reward"]),
            "mean_training_rt": mean_or_nan(fitting["response_time_sec"]),
        }
        record.update(transfer_measures(first_response.loc[first_response["participant_id"].astype(str).eq(pid)], "first_response"))
        record.update(transfer_measures(single_response_trials.loc[single_response_trials["participant_id"].astype(str).eq(pid)], "single_response"))
        records.append(record)
    summary = pd.DataFrame.from_records(records)
    for column in ["participant_id", "sex_label", "bdi_group"]:
        summary[column] = summary[column].astype("string")
    counts = [c for c in summary.columns if c.startswith("n_")]
    for column in ["participant_number", "original_id", "sex_code", "age_years", "bdi_total", "stai_trait_total", *counts]:
        summary[column] = pd.to_numeric(summary[column], errors="coerce").astype("Int64")
    return summary
