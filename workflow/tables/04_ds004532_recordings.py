"""Recording census, event integrity check and session cohorts of ds004532.

Reads <datasets.ds004532> (participants.tsv, the questionnaire and notes files under code/, and every
recording's events file) and the ``datasets.ds004532.recordings`` section of config/analysis.yaml. Writes
  <derived>/ds004532/recording_census.csv            one row per expected recording
  <derived>/ds004532/event_integrity_exclusions.csv  recordings failing the event integrity check
  <derived>/ds004532/sessions_<analysis role>.csv     event-valid sessions of each analysis cohort
  tables.ds004532_event_sessions                     analysis_role, participant_id, session_id of those sessions
  tables.ds004532_trait_participants                 Study 1 untreated sessions with BDI and BIS totals

Usage: python workflow/tables/04_ds004532_recordings.py [--paths config/paths.yaml]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from fbeeg import config
from fbeeg.recordings import cohort_sessions, integrity_exclusions, recording_census, trait_cohort


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--paths", type=Path, default=None, help="paths file (default config/paths.yaml)")
    parser.add_argument("--analysis", type=Path, default=None, help="analysis file (default config/analysis.yaml)")
    parser.add_argument("--other-visit", action="store_true", help="select only the other Study 2 visit for EEG analysis")
    args = parser.parse_args()

    paths = config.load_paths(args.paths)
    analysis = config.load_analysis_config(args.analysis)
    settings = analysis["datasets"]["ds004532"]["recordings"]
    output = paths["derived"] / "ds004532"
    output.mkdir(parents=True, exist_ok=True)

    census = recording_census(paths["datasets"]["ds004532"], settings)
    exclusions = integrity_exclusions(census)
    cohorts = {role: cohort_sessions(census, settings["labels"][label]) for role, label in settings["analysis_cohorts"].items()}
    trait = trait_cohort(cohorts[settings["trait_cohort"]["analysis_role"]], list(settings["trait_cohort"]["traits"]))

    counts = {"participants": census["participant_id"].nunique(), "recordings": len(census), "integrity_exclusions": len(exclusions),
              **{role: len(frame) for role, frame in cohorts.items()}, "trait_cohort": len(trait)}
    expected = {k: int(v) for k, v in settings["expected_counts"].items()}
    if counts != expected:
        raise ValueError(f"Counts {counts} differ from the expected counts {expected}")

    census.to_csv(output / "recording_census.csv", index=False)
    exclusions.to_csv(output / "event_integrity_exclusions.csv", index=False)
    for role, frame in cohorts.items():
        frame.to_csv(output / f"sessions_{role}.csv", index=False)
    if args.other_visit:
        model = analysis["models"]
        role = model["other_visit"]
        selected = cohort_sessions(census, settings["labels"][model["other_visit_label"]])
        if len(selected) != model["other_visit_sessions"]:
            raise ValueError("Unexpected event-valid count at the other Study 2 visit")
        selected.to_csv(output / f"sessions_{role}.csv", index=False)
        cohorts = {role: selected}
    sessions = pd.concat([frame[["participant_id", "session_id"]].assign(analysis_role=role) for role, frame in cohorts.items()], ignore_index=True)
    for key, frame in (("ds004532_event_sessions", sessions[["analysis_role", "participant_id", "session_id"]]), ("ds004532_trait_participants", trait)):
        paths["tables"][key].parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(paths["tables"][key], index=False)
    print(f"Census of {counts['recordings']} recordings of {counts['participants']} participants; "
          f"{counts['integrity_exclusions']} fail the event integrity check; cohorts {counts}")


if __name__ == "__main__":
    main()
