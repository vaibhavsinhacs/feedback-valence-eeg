"""Predictor geometry of the participant valence and prediction-error designs (ds003474).

Reads the analysis trial table (``tables.ds003474_trials`` in config/paths.yaml)
and the ``geometry`` section of config/analysis.yaml, and writes
<results>/geometry/participant_geometry.csv, design_summary.csv and predictors.csv.

Usage: python workflow/02_geometry.py [--paths config/paths.yaml]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from fbeeg import config
from fbeeg.geometry import run_geometry


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--paths", type=Path, default=None, help="paths file (default config/paths.yaml)")
    parser.add_argument("--analysis", type=Path, default=None, help="analysis file (default config/analysis.yaml)")
    args = parser.parse_args()

    paths = config.load_paths(args.paths)
    analysis = config.load_analysis_config(args.analysis)
    output = paths["results"] / "geometry"
    output.mkdir(parents=True, exist_ok=True)

    tables = run_geometry(
        pd.read_parquet(paths["tables"]["ds003474_trials"]),
        analysis["datasets"]["ds003474"]["symptom_sample"],
        analysis["geometry"],
    )
    for name, table in tables.items():
        table.to_csv(output / f"{name}.csv", index=False)
    print(f"Wrote {len(tables)} tables to {output}")


if __name__ == "__main__":
    main()
