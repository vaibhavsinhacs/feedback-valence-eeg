"""Trials of ds003474 reconstructed from the BIDS event files (all trials, model-fitting trials, transfer-phase trials).

Reads the participant table (``tables.ds003474_participants``), the event files under
<datasets.ds003474> and the ``events.ds003474`` section of config/analysis.yaml. Writes
  <derived>/ds003474/trials_all.parquet          every stimulus-defined trial
  tables.ds003474_training_trials                 learning-phase trials used for model fitting (usable_for_rl)
  tables.ds003474_test_behavior                   transfer-phase trials with a single-side response
Each table is written in the format given by its file suffix (.csv or .parquet); a CSV table also
gets a Parquet copy with the column types next to it.

Usage: python workflow/tables/02_ds003474_trials.py [--paths config/paths.yaml]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from fbeeg import config
from fbeeg.trial_reconstruction import reconstruct_trials, trial_counts


def write_table(table: pd.DataFrame, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.suffix == ".parquet":
        table.to_parquet(target, index=False, engine="pyarrow")
    else:
        table.to_csv(target, index=False)
        table.to_parquet(target.with_suffix(".parquet"), index=False, engine="pyarrow")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--paths", type=Path, default=None, help="paths file (default config/paths.yaml)")
    parser.add_argument("--analysis", type=Path, default=None, help="analysis file (default config/analysis.yaml)")
    args = parser.parse_args()

    paths = config.load_paths(args.paths)
    settings = config.load_analysis_config(args.analysis)["events"]["ds003474"]
    participants_path = paths["tables"]["ds003474_participants"]
    participants_typed = participants_path.with_suffix(".parquet")
    participants = pd.read_parquet(participants_typed) if participants_typed.exists() else pd.read_csv(participants_path)

    trials = reconstruct_trials(participants, paths["datasets"]["ds003474"], settings)
    counts = trial_counts(trials)
    expected = {k: int(v) for k, v in settings["expected_counts"].items()}
    if counts != expected:
        differing = {k: (counts.get(k), expected.get(k)) for k in set(counts) | set(expected) if counts.get(k) != expected.get(k)}
        raise ValueError(f"Trial counts differ from the expected counts (found, expected): {differing}")

    write_table(trials, paths["derived"] / "ds003474" / "trials_all.parquet")
    write_table(trials.loc[trials["phase"].eq("training") & trials["usable_for_rl"]], paths["tables"]["ds003474_training_trials"])
    write_table(trials.loc[trials["phase"].eq("test") & trials["usable_for_test_behavior"]], paths["tables"]["ds003474_test_behavior"])
    print(f"Reconstructed {counts['trials']} trials of {counts['participants']} participants: "
          f"{counts['usable_for_rl']} for model fitting, {counts['usable_for_test_behavior']} transfer-phase trials")


if __name__ == "__main__":
    main()
