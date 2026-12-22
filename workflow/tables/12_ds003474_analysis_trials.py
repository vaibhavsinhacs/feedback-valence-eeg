"""Trial-level analysis table of ds003474: regressors, FCz theta, symptom scores and within-participant z-scores.

Reads the trial regressors (``tables.ds003474_trial_regressors``), the single-trial FCz theta
(``tables.ds003474_fcz_theta``), the participant table (``tables.ds003474_participants``) and the ``analysis_table``
section of config/analysis.yaml. Writes
  <derived>/ds003474/analysis_trials_base.parquet   regressors joined with theta (one row per retained EEG trial)
  tables.ds003474_trials                             the same rows with participant symptom scores and within-participant z

Usage: python workflow/tables/12_ds003474_analysis_trials.py [--paths config/paths.yaml]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from fbeeg import config
from fbeeg.analysis_table import join_theta, participant_symptoms, symptom_table


def read_typed(path: Path) -> pd.DataFrame:
    parquet = path.with_suffix(".parquet")
    return pd.read_parquet(parquet) if parquet.exists() else (pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--paths", type=Path, default=None, help="paths file (default config/paths.yaml)")
    parser.add_argument("--analysis", type=Path, default=None, help="analysis file (default config/analysis.yaml)")
    args = parser.parse_args()

    paths = config.load_paths(args.paths)
    analysis = config.load_analysis_config(args.analysis)
    settings = analysis["analysis_table"]
    tables = paths["tables"]
    regressors = read_typed(Path(tables["ds003474_trial_regressors"]))
    theta = read_typed(Path(tables["ds003474_fcz_theta"]))
    participants = read_typed(Path(tables["ds003474_participants"]))

    base = join_theta(regressors, theta, settings["shared_columns"])
    derived = Path(paths["derived"]) / "ds003474"
    derived.mkdir(parents=True, exist_ok=True)
    base.to_parquet(derived / "analysis_trials_base.parquet", index=False, engine="pyarrow")

    symptom_settings = {**settings["symptoms"], "bdi_bands": analysis["datasets"]["ds003474"]["participants"]["bdi_bands"]}
    table = symptom_table(base, participant_symptoms(participants, symptom_settings), settings["within_participant_z"])
    target = Path(tables["ds003474_trials"])
    target.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(target, index=False, engine="pyarrow")
    complete = table[settings["symptoms"]["columns"]["complete"]].astype(bool)
    print(f"Analysis table: {len(table)} trials of {table['participant_id'].nunique()} participants, {table.shape[1]} columns "
          f"({int(complete.sum())} trials of {table.loc[complete, 'participant_id'].nunique()} participants with complete symptoms) -> {target}")


if __name__ == "__main__":
    main()
