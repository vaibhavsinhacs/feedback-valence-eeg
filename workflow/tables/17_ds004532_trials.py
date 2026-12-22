"""ds004532 trial tables: FCz theta with feedback labels, and with the signed prediction errors of the fitted models.

Run after workflow/tables/15_ds004532_fcz_theta.py and workflow/10_external_behavior.py. Reads the FCz theta table
(<derived>/ds004532/fcz_theta_trials.csv), the retained-trial labels (``tables.ds004532_retained_trials``), the
retained-trial predictors of the behavioural fits (<results>/external_behavior/retained_trials.csv, or --predictors)
and ``external_trials`` of config/analysis.yaml. Writes
  tables.ds004532_trials        keys, onset, marker, valence, negative indicator, FCz theta (dB, within-session z)
  tables.ds004532_model_trials  the same with the one- and dual-rate signed PE and their within-session z-scores

Usage: python workflow/tables/17_ds004532_trials.py [--paths config/paths.yaml] [--predictors FILE]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from fbeeg import config
from fbeeg.external_trials import feature_label_table, predictor_table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--paths", type=Path, default=None, help="paths file (default config/paths.yaml)")
    parser.add_argument("--analysis", type=Path, default=None, help="analysis file (default config/analysis.yaml)")
    parser.add_argument("--predictors", type=Path, default=None, help="retained-trial predictor table of workflow/10")
    args = parser.parse_args()

    paths = config.load_paths(args.paths)
    settings = config.load_analysis_config(args.analysis)["external_trials"]
    read = lambda path: pd.read_csv(path, keep_default_na=False)  # noqa: E731
    features = read(Path(paths["derived"]) / "ds004532" / "fcz_theta_trials.csv")
    labels = read(paths["tables"]["ds004532_retained_trials"])
    predictors = read(args.predictors or Path(paths["results"]) / "external_behavior" / "retained_trials.csv")
    trials = feature_label_table(features, labels, settings["outcome_columns"])
    model_trials = predictor_table(read_back(trials, paths["tables"]["ds004532_trials"]), predictors, settings["predictor_columns"])
    target = Path(paths["tables"]["ds004532_model_trials"])
    target.parent.mkdir(parents=True, exist_ok=True)
    model_trials.to_csv(target, index=False)
    print(f"{len(trials)} trials ({trials.shape[1]} columns) -> {paths['tables']['ds004532_trials']}; "
          f"with predictors ({model_trials.shape[1]} columns) -> {target}")


def read_back(table: pd.DataFrame, path: str | Path) -> pd.DataFrame:
    """Write the table as CSV and return it as read back, so that both outputs carry the same stored values."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    return pd.read_csv(path, keep_default_na=False)


if __name__ == "__main__":
    main()
