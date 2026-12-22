"""Symptom moderation of feedback theta in learning-model coordinates (ds003474, elevated-BDI group).

Reads the trial table (``tables.ds003474_trials``), the trialwise learning-model
latents (``tables.ds003474_rl_latents``) and the ``latent_symptom_models``
section of config/analysis.yaml. Writes to <results>/latent_symptom_models/:
coefficients.csv, wild_bootstrap.csv, leave_one_out.csv and
leave_one_out_summary.csv.

Usage: python workflow/12_latent_symptom_models.py [--paths config/paths.yaml]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from fbeeg import config
from fbeeg.latent_symptom_models import latent_symptom_models


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--paths", type=Path, default=None, help="paths file (default config/paths.yaml)")
    parser.add_argument("--analysis", type=Path, default=None, help="analysis file (default config/analysis.yaml)")
    args = parser.parse_args()

    paths = config.load_paths(args.paths)
    settings = config.load_analysis_config(args.analysis)["latent_symptom_models"]
    output = paths["results"] / "latent_symptom_models"
    output.mkdir(parents=True, exist_ok=True)

    table = pd.read_parquet(paths["tables"]["ds003474_trials"])
    latents = pd.read_parquet(paths["tables"]["ds003474_rl_latents"])
    results = latent_symptom_models(table, latents, settings)
    for name, frame in results.items():
        frame.to_csv(output / f"{name}.csv", index=False)
    print(f"Wrote {len(results['coefficients'])} coefficients and {len(results['wild_bootstrap'])} wild-cluster tests to {output}")


if __name__ == "__main__":
    main()
