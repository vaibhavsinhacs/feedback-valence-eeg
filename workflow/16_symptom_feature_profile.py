"""Spatial, temporal and spectral profile of the STAI-by-valence association (ds003474, elevated-BDI group).

Reads the trial table (``tables.ds003474_trials``), the trialwise
time-frequency features (``tables.ds003474_tf_features``), the ERP feature
table (``tables.ds003474_erp_features``), the channel-quality table
(``tables.ds003474_channel_quality``) and the ``symptom_feature_profile`` section
of config/analysis.yaml. Writes one CSV per table to
<results>/symptom_feature_profile/.

Usage: python workflow/16_symptom_feature_profile.py [--paths config/paths.yaml]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from fbeeg import config
from fbeeg.symptom_feature_profile import symptom_feature_profile


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--paths", type=Path, default=None, help="paths file (default config/paths.yaml)")
    parser.add_argument("--analysis", type=Path, default=None, help="analysis file (default config/analysis.yaml)")
    args = parser.parse_args()

    paths = config.load_paths(args.paths)
    settings = config.load_analysis_config(args.analysis)["symptom_feature_profile"]
    output = paths["results"] / "symptom_feature_profile"
    output.mkdir(parents=True, exist_ok=True)

    tables = paths["tables"]
    results = symptom_feature_profile(pd.read_parquet(tables["ds003474_trials"]), pd.read_parquet(tables["ds003474_tf_features"]),
                                      pd.read_parquet(tables["ds003474_erp_features"]), pd.read_csv(tables["ds003474_channel_quality"]),
                                      settings)
    for name, frame in results.items():
        frame.to_csv(output / f"{name}.csv", index=False)
    print(f"Wrote {len(results)} tables to {output}")


if __name__ == "__main__":
    main()
