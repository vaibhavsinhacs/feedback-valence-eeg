"""Theta and P3-minus-N2 participant gains and their rank associations (ds003474, elevated-BDI group).

Reads the trial table (``tables.ds003474_trials``), the ERP feature table
(``tables.ds003474_erp_features``) and the ``gain_covariation`` section of
config/analysis.yaml. Writes to <results>/gain_covariation/: gains.csv and tests.csv.

Usage: python workflow/15_gain_covariation.py [--paths config/paths.yaml]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from fbeeg import config
from fbeeg.participant_gains import gain_covariation


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--paths", type=Path, default=None, help="paths file (default config/paths.yaml)")
    parser.add_argument("--analysis", type=Path, default=None, help="analysis file (default config/analysis.yaml)")
    args = parser.parse_args()

    paths = config.load_paths(args.paths)
    settings = config.load_analysis_config(args.analysis)["gain_covariation"]
    output = paths["results"] / "gain_covariation"
    output.mkdir(parents=True, exist_ok=True)

    table = pd.read_parquet(paths["tables"]["ds003474_trials"])
    features = pd.read_parquet(paths["tables"]["ds003474_erp_features"])
    results = gain_covariation(table, features, settings)
    for name, frame in results.items():
        frame.to_csv(output / f"{name}.csv", index=False)
    print(f"Wrote {len(results['gains'])} participant gains and {len(results['tests'])} tests to {output}")


if __name__ == "__main__":
    main()
