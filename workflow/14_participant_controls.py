"""Participant-level control models for the STAI-by-valence theta association (ds003474, elevated-BDI group).

Reads the trial table (``tables.ds003474_trials``), the behavioural summary
(``tables.ds003474_behavior_summary``) and the ``participant_controls`` section of
config/analysis.yaml. Writes to <results>/participant_controls/:
participant_controls.csv, coefficients.csv, targets.csv, condition_means.csv,
condition_slopes.csv, wild_bootstrap_replicates.parquet and
condition_slope_replicates.parquet.

Usage: python workflow/14_participant_controls.py [--paths config/paths.yaml]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from fbeeg import config
from fbeeg.participant_controls import control_models


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--paths", type=Path, default=None, help="paths file (default config/paths.yaml)")
    parser.add_argument("--analysis", type=Path, default=None, help="analysis file (default config/analysis.yaml)")
    args = parser.parse_args()

    paths = config.load_paths(args.paths)
    settings = config.load_analysis_config(args.analysis)["participant_controls"]
    output = paths["results"] / "participant_controls"
    output.mkdir(parents=True, exist_ok=True)

    table = pd.read_parquet(paths["tables"]["ds003474_trials"])
    behavior = pd.read_parquet(paths["tables"]["ds003474_behavior_summary"])
    results = control_models(table, behavior, settings)
    for name, frame in results.items():
        if name.endswith("replicates"):
            frame.to_parquet(output / f"{name}.parquet", index=False)
        else:
            frame.to_csv(output / f"{name}.csv", index=False)
    print(f"Wrote {len(results['targets'])} control models and {len(results['condition_slopes'])} condition slopes to {output}")


if __name__ == "__main__":
    main()
