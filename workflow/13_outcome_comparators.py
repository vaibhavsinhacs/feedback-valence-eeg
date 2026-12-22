"""Symptom models refitted to the P3-minus-N2 and delta feedback outcomes (ds003474, elevated-BDI group).

Reads the trial table (``tables.ds003474_trials``), the conventional-feature
table (``tables.ds003474_erp_features``), the trialwise learning-model
latents (``tables.ds003474_rl_latents``) and the ``outcome_comparators`` section
of config/analysis.yaml. Writes to <results>/outcome_comparators/:
coefficients.csv and wild_bootstrap.csv.

Usage: python workflow/13_outcome_comparators.py [--paths config/paths.yaml]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from fbeeg import config
from fbeeg.outcome_comparators import outcome_comparator_models


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--paths", type=Path, default=None, help="paths file (default config/paths.yaml)")
    parser.add_argument("--analysis", type=Path, default=None, help="analysis file (default config/analysis.yaml)")
    args = parser.parse_args()

    paths = config.load_paths(args.paths)
    settings = config.load_analysis_config(args.analysis)["outcome_comparators"]
    output = paths["results"] / "outcome_comparators"
    output.mkdir(parents=True, exist_ok=True)

    table = pd.read_parquet(paths["tables"]["ds003474_trials"])
    features = pd.read_parquet(paths["tables"]["ds003474_erp_features"])
    latents = pd.read_parquet(paths["tables"]["ds003474_rl_latents"])
    results = outcome_comparator_models(table, features, latents, settings)
    for name, frame in results.items():
        frame.to_csv(output / f"{name}.csv", index=False)
    print(f"Wrote {len(results['coefficients'])} coefficients and {len(results['wild_bootstrap'])} wild-cluster tests to {output}")


if __name__ == "__main__":
    main()
