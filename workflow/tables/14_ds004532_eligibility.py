"""Feedback valence of the ds004532 epochs and session eligibility by retained trials per valence.

Reads the preprocessing tables of workflow/tables/13_ds004532_eeg_qc.py (<derived>/ds004532/preprocessing/
recordings.csv and epoch_register.csv), each included session's events file under <datasets.ds004532>, and
``preprocessing.ds004532`` (``eligibility``) of config/analysis.yaml. Writes, in <derived>/ds004532/eligibility/,
  valence_register.csv   one row per feedback epoch: onset, marker, valence, rejection flags, retained
  sessions.csv           one row per included session: trials per valence, eligibility at each level
  cohorts.csv            eligible sessions and retained trials per analysis cohort

Usage: python workflow/tables/14_ds004532_eligibility.py [--paths config/paths.yaml]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from fbeeg import config
from fbeeg.external_trials import SESSION_KEYS, as_bool, cohort_eligibility, session_eligibility, valence_register
from fbeeg.external_preprocessing import feedback_event_table

REGISTER_COLUMNS = [*SESSION_KEYS, "pooled_event_index", "feedback_onset_s", "feedback_marker", "feedback_valence", "retained",
                    "reject_global_EEG", "reject_FCz", "reject_relative_EOG", "maximum_EEG_PTP_uV", "FCz_PTP_uV", "EOG_PTP_uV",
                    "EOG_log_PTP_robust_z", "epoch_sample"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--paths", type=Path, default=None, help="paths file (default config/paths.yaml)")
    parser.add_argument("--analysis", type=Path, default=None, help="analysis file (default config/analysis.yaml)")
    args = parser.parse_args()

    paths = config.load_paths(args.paths)
    settings = config.load_analysis_config(args.analysis)["preprocessing"]["ds004532"]
    rules = settings["eligibility"]
    root = Path(paths["datasets"]["ds004532"])
    derived = Path(paths["derived"]) / "ds004532"
    recordings = pd.read_csv(derived / "preprocessing" / "recordings.csv", keep_default_na=False)
    epochs = pd.read_csv(derived / "preprocessing" / "epoch_register.csv", keep_default_na=False)
    included = recordings[as_bool(recordings["technical_included"])]

    registers, rows = [], []
    for record in included.itertuples(index=False):
        keys = {k: getattr(record, k) for k in SESSION_KEYS}
        session_epochs = epochs[(epochs["participant_id"] == keys["participant_id"]) & (epochs["session_id"] == keys["session_id"])]
        events_file = sorted((root / keys["participant_id"] / keys["session_id"] / "eeg").glob("*_events.tsv"))
        if len(events_file) != 1:
            raise FileNotFoundError(f"Expected one events file for {keys}")
        events = feedback_event_table(events_file[0], settings)
        if len(events) != int(record.feedback_events) or len(session_epochs) != int(record.epochs_created):
            raise ValueError(f"Event or epoch count differs from the preprocessing table for {keys}")
        register = valence_register(session_epochs, events, float(rules["onset_atol"]))[REGISTER_COLUMNS]
        row = session_eligibility(register, rules)
        if row["retained_total_trials"] != int(record.retained_epochs):
            raise ValueError(f"Retained count differs from the preprocessing table for {keys}")
        registers.append(register)
        rows.append({**keys, "technical_included": True, **row})

    output = derived / "eligibility"
    output.mkdir(parents=True, exist_ok=True)
    register = pd.concat(registers, ignore_index=True)
    register.to_csv(output / "valence_register.csv", index=False)
    sessions = pd.DataFrame(rows).sort_values(SESSION_KEYS).reset_index(drop=True)
    sessions.to_csv(output / "sessions.csv", index=False)
    cohorts = cohort_eligibility(sessions, rules)
    cohorts.to_csv(output / "cohorts.csv", index=False)
    print(f"{len(register)} feedback epochs of {len(sessions)} sessions; measurement-eligible sessions per cohort: "
          + ", ".join(f"{r.analysis_role} {r.measurement_eligible_sessions}" for r in cohorts.itertuples()) + f" -> {output}")


if __name__ == "__main__":
    main()
