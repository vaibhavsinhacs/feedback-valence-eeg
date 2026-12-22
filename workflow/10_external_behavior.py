"""Behavioral model fits, predictor geometry and design recovery in ds004532.

Reads the training-phase events of every recording listed in
``tables.ds004532_event_sessions`` from the BIDS root ``datasets.ds004532``,
the retained EEG trials ``tables.ds004532_retained_trials`` and the
``events.ds004532``, ``external_behavior`` and ``choice_fit`` sections of config/analysis.yaml
(fitting procedure ``choice_fit.datasets.ds004532.procedure`` unless ``--procedure`` is given).
Writes to <results>/external_behavior/: event_files, training_trials,
recordings, fits_long, fits, optimizer_starts, model_selection, latents,
retained_trials, session_geometry, geometry, pe_distributions,
population_replicates, population_coefficients, population_selection,
participant_replicates and participant_recovery (.csv).
With a hierarchical procedure (initialised from ``initial_procedure``, one prior per cohort) also
hierarchical_population and hierarchical_trace.

Usage: python workflow/10_external_behavior.py [--paths config/paths.yaml] [--procedure P] [--workers N]
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import pandas as pd

from fbeeg import config, task_events
from fbeeg.choice_fit import procedure_settings
from fbeeg.external_behavior import event_sessions, run_external_behavior


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--paths", type=Path, default=None, help="paths file (default config/paths.yaml)")
    parser.add_argument("--analysis", type=Path, default=None, help="analysis file (default config/analysis.yaml)")
    parser.add_argument("--procedure", default=None, help="fitting procedure (default choice_fit.datasets.ds004532.procedure)")
    parser.add_argument("--workers", type=int, default=1, help="processes for the behavioral fits (results do not depend on it)")
    parser.add_argument("--other-visit", action="store_true", help="fit only the other Study 2 visit")
    args = parser.parse_args()

    paths = config.load_paths(args.paths)
    analysis = config.load_analysis_config(args.analysis)
    event_settings = analysis["events"]["ds004532"]
    settings = analysis["external_behavior"]
    cohorts = [analysis["models"]["other_visit"]] if args.other_visit else list(analysis["datasets"]["ds004532"]["cohorts"])
    root = Path(paths["datasets"]["ds004532"])
    output = paths["results"] / "external_behavior"
    output.mkdir(parents=True, exist_ok=True)

    sessions = pd.read_csv(paths["tables"]["ds004532_event_sessions"], dtype=str, keep_default_na=False)
    sessions["participant_id"] = sessions["participant_id"].map(lambda v: task_events.bids_label(v, "sub"))
    sessions["session_id"] = sessions["session_id"].map(lambda v: task_events.bids_label(v, "ses"))
    sessions = event_sessions(sessions, cohorts)

    files, trials, recordings, errors = [], [], [], []
    for row in sessions.itertuples(index=False):
        keys = {"analysis_role": row.analysis_role, "participant_id": row.participant_id, "session_id": row.session_id}
        path = task_events.events_file(root, row.participant_id, row.session_id, event_settings["task"])
        events = task_events.read_events(path)
        session_trials, session_errors = task_events.training_trials(events, event_settings, keys)
        trials.append(session_trials)
        errors.extend(session_errors)
        recordings.append(task_events.recording_summary(events, session_trials, session_errors, event_settings, keys))
        files.append({**keys, "events_file": str(path.relative_to(root)), "size_bytes": path.stat().st_size, "sha256": sha256(path)})
    if errors:
        pd.DataFrame(errors).to_csv(output / "sequence_errors.csv", index=False)
        raise RuntimeError(f"{len(errors)} event sequence errors; see {output / 'sequence_errors.csv'}")
    training = pd.concat(trials, ignore_index=True)
    pd.DataFrame(files).to_csv(output / "event_files.csv", index=False)
    training.to_csv(output / "training_trials.csv", index=False)
    pd.DataFrame(recordings).to_csv(output / "recordings.csv", index=False)

    labels = pd.read_csv(paths["tables"]["ds004532_retained_trials"], dtype=str, keep_default_na=False)
    labels["participant_id"] = labels["participant_id"].map(lambda v: task_events.bids_label(v, "sub"))
    labels["session_id"] = labels["session_id"].map(lambda v: task_events.bids_label(v, "ses"))
    fitting = analysis["choice_fit"]
    dataset = fitting["datasets"]["ds004532"]
    fit_settings = procedure_settings(fitting, args.procedure or dataset["procedure"])
    if fit_settings["method"] == "hierarchical":
        fit_settings["initial_settings"] = procedure_settings(fitting, fit_settings["initial_procedure"])
    results = run_external_behavior(training, labels, cohorts, settings, fit_settings, int(dataset["seed"]), fitting["model_codes"], args.workers)
    for name, frame in results.items():
        frame.to_csv(output / f"{name}.csv", index=False)
    print(f"Fitted {len(results['fits'])} sessions; aligned {len(results['retained_trials'])} retained trials; wrote {len(results) + 3} tables to {output}")


if __name__ == "__main__":
    main()
