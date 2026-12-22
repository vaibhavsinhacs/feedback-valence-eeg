"""BIS and FCz theta feedback contrast, adjusted for BDI, in ds004532 Study 1.

Reads the participant scores ``tables.ds004532_trait_participants``, the trial
table ``tables.ds004532_trials`` and the ``external_traits`` and ``external``
sections of config/analysis.yaml. Writes to <results>/external_traits/:
cohort, result, permutation_draws, bootstrap_draws and plot_points (.csv).

Usage: python workflow/11_external_traits.py [--paths config/paths.yaml]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from fbeeg import config
from fbeeg.external_traits import run_trait_association


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--paths", type=Path, default=None, help="paths file (default config/paths.yaml)")
    parser.add_argument("--analysis", type=Path, default=None, help="analysis file (default config/analysis.yaml)")
    args = parser.parse_args()

    paths = config.load_paths(args.paths)
    analysis = config.load_analysis_config(args.analysis)
    output = paths["results"] / "external_traits"
    output.mkdir(parents=True, exist_ok=True)

    participants = pd.read_csv(paths["tables"]["ds004532_trait_participants"], keep_default_na=False)
    trials = pd.read_csv(paths["tables"]["ds004532_trials"], keep_default_na=False)
    results = run_trait_association(participants, trials, analysis["external_traits"], analysis["external"])
    for name, frame in results.items():
        frame.to_csv(output / f"{name}.csv", index=False)
    row = results["result"].iloc[0]
    print(f"N = {row['n_participants']}, partial Spearman {row['partial_Spearman_rho']:.4f}, permutation p {row['permutation_two_sided_p']:.4f}; "
          f"wrote {len(results)} tables to {output}")


if __name__ == "__main__":
    main()
