"""Participant table of ds003474 (scores, BDI-II bands, eligibility flags) from participants.tsv.

Reads <datasets.ds003474>/participants.tsv and the ``datasets.ds003474.participants``
section of config/analysis.yaml. Writes ``tables.ds003474_participants`` (CSV, or
Parquet if the path ends in .parquet) and a Parquet copy with the column types
next to it when the table path is a CSV.

Usage: python workflow/tables/01_ds003474_participants.py [--paths config/paths.yaml]
"""

from __future__ import annotations

import argparse
from pathlib import Path

from fbeeg import config
from fbeeg.participants import band_counts, participant_table, read_participants_tsv


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--paths", type=Path, default=None, help="paths file (default config/paths.yaml)")
    parser.add_argument("--analysis", type=Path, default=None, help="analysis file (default config/analysis.yaml)")
    args = parser.parse_args()

    paths = config.load_paths(args.paths)
    settings = config.load_analysis_config(args.analysis)["datasets"]["ds003474"]["participants"]
    bids_root = paths["datasets"]["ds003474"]

    table = participant_table(read_participants_tsv(bids_root / "participants.tsv"), bids_root, settings)
    counts = band_counts(table)
    if len(table) != int(settings["expected_participants"]):
        raise ValueError(f"Expected {settings['expected_participants']} participants, found {len(table)}")
    if counts != {k: int(v) for k, v in settings["expected_band_counts"].items()}:
        raise ValueError(f"BDI-II band counts {counts} differ from {settings['expected_band_counts']}")

    target = paths["tables"]["ds003474_participants"]
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.suffix == ".parquet":
        table.to_parquet(target, index=False, engine="pyarrow")
    else:
        table.to_csv(target, index=False)
        table.to_parquet(target.with_suffix(".parquet"), index=False, engine="pyarrow")
    print(f"Wrote {len(table)} participants ({counts}) to {target}")


if __name__ == "__main__":
    main()
