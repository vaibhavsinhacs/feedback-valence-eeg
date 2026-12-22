"""Participant-level associations among symptoms, theta gain and transfer-phase behaviour (ds003474, elevated-BDI group).

Reads the trial table (``tables.ds003474_trials``), the behavioural summary
(``tables.ds003474_behavior_summary``) and the ``symptom_behavior`` section of
config/analysis.yaml. Writes to <results>/symptom_behavior/: participants.csv,
associations.csv and mediation.csv, and the replicate tables as parquet.

Usage: python workflow/17_symptom_behavior.py [--paths config/paths.yaml]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from fbeeg import config
from fbeeg.symptom_behavior import symptom_behavior_associations


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--paths", type=Path, default=None, help="paths file (default config/paths.yaml)")
    parser.add_argument("--analysis", type=Path, default=None, help="analysis file (default config/analysis.yaml)")
    args = parser.parse_args()

    paths = config.load_paths(args.paths)
    settings = config.load_analysis_config(args.analysis)["symptom_behavior"]
    output = paths["results"] / "symptom_behavior"
    output.mkdir(parents=True, exist_ok=True)

    table = pd.read_parquet(paths["tables"]["ds003474_trials"])
    behavior = pd.read_parquet(paths["tables"]["ds003474_behavior_summary"])
    results = symptom_behavior_associations(table, behavior, settings)
    for name, frame in results.items():
        if name.endswith(("permutations", "bootstraps")):
            frame.to_parquet(output / f"{name}.parquet", index=False)
        else:
            frame.to_csv(output / f"{name}.csv", index=False)
    print(f"Wrote {len(results['associations'])} association and {len(results['mediation'])} mediation tests to {output}")


if __name__ == "__main__":
    main()
