"""Behavioural summary per participant of ds003474 (learning-phase accuracy and reward, transfer-phase AB/Go/NoGo measures).

Reads the participant table (``tables.ds003474_participants``), the trials written by
workflow/tables/02_ds003474_trials.py (<derived>/ds003474/trials_all.parquet,
``tables.ds003474_training_trials`` and ``tables.ds003474_test_behavior``; typed Parquet copies
are used when a table path is a CSV). Writes ``tables.ds003474_behavior_summary`` (CSV or
Parquet by suffix; a CSV also gets a typed Parquet copy).

Usage: python workflow/tables/03_ds003474_behavior_summary.py [--paths config/paths.yaml]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from fbeeg import config
from fbeeg.behavior_summary import behavior_summary


def read_typed(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path if path.suffix == ".parquet" else path.with_suffix(".parquet"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--paths", type=Path, default=None, help="paths file (default config/paths.yaml)")
    parser.add_argument("--analysis", type=Path, default=None, help="analysis file (default config/analysis.yaml)")
    args = parser.parse_args()

    paths = config.load_paths(args.paths)
    tables = paths["tables"]
    summary = behavior_summary(read_typed(tables["ds003474_participants"]), pd.read_parquet(paths["derived"] / "ds003474" / "trials_all.parquet"),
                               read_typed(tables["ds003474_training_trials"]), read_typed(tables["ds003474_test_behavior"]))
    target = tables["ds003474_behavior_summary"]
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.suffix == ".parquet":
        summary.to_parquet(target, index=False, engine="pyarrow")
    else:
        summary.to_csv(target, index=False)
        summary.to_parquet(target.with_suffix(".parquet"), index=False, engine="pyarrow")
    print(f"Wrote the behavioural summary of {len(summary)} participants ({summary.shape[1]} columns) to {target}")


if __name__ == "__main__":
    main()
