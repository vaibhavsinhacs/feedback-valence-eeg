"""Split-half reliability of feedback markers in ds003474 and ds004532.

Reads the trial tables listed under ``tables`` in config/paths.yaml and the
``reliability``, ``external`` and ``datasets`` sections of config/analysis.yaml,
and writes result tables to <results>/reliability/.

Usage: python workflow/01_reliability.py [--paths config/paths.yaml]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from fbeeg import config
from fbeeg.reliability import cohort_reliability, run_primary_reliability
from fbeeg.session_contrasts import run_session_reliability


def write_tables(tables: dict[str, pd.DataFrame], directory: Path, prefix: str) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        if name.endswith(("draws", "markers", "splits")):
            table.to_parquet(directory / f"{prefix}_{name}.parquet", index=False)
        else:
            table.to_csv(directory / f"{prefix}_{name}.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--paths", type=Path, default=None, help="paths file (default config/paths.yaml)")
    parser.add_argument("--analysis", type=Path, default=None, help="analysis file (default config/analysis.yaml)")
    parser.add_argument("--other-visit", action="store_true", help="analyse only the alternate Study 2 visit in a separate results directory")
    parser.add_argument("--cohorts-only", action="store_true", help="write only the primary cohort reliability summary")
    args = parser.parse_args()
    if args.cohorts_only and args.other_visit:
        parser.error("--cohorts-only and --other-visit address different datasets")

    paths = config.load_paths(args.paths)
    analysis = config.load_analysis_config(args.analysis)
    tables = paths["tables"]
    output = paths["results"] / "reliability"

    if args.other_visit:
        primary = {}
        analysis["datasets"]["ds004532"]["cohorts"] = [analysis["models"]["other_visit"]]
    else:
        inputs = (
            pd.read_parquet(tables["ds003474_trials"]),
            pd.read_parquet(tables["ds003474_erp_features"]),
            pd.read_parquet(tables["ds003474_test_behavior"]),
        )
        dataset = analysis["datasets"]["ds003474"]
        sample = dataset["reliability_sample"]
        settings = analysis["reliability"]
        cohorts = cohort_reliability(
            *inputs, sample, dataset["participants"]["bdi_bands"]["low_max"], settings
        )
        if args.cohorts_only:
            write_tables({"cohort_reliability": cohorts}, output, "ds003474")
            return
        primary = run_primary_reliability(*inputs, sample, settings)
        write_tables({**primary, "cohort_reliability": cohorts}, output, "ds003474")

    external = run_session_reliability(
        pd.read_csv(tables["ds004532_trials"], keep_default_na=False),
        pd.read_parquet(tables["ds004532_feature_trials"]),
        analysis["datasets"]["ds004532"],
        analysis["external"],
    )
    write_tables(external, output, "ds004532")
    print(f"Wrote {len(primary) + len(external)} tables to {output}")


if __name__ == "__main__":
    main()
