"""Trialwise Q-learning latents and valence-conditioned prediction-error regressors of ds003474.

Reads the learning-phase trials (``tables.ds003474_training_trials``) and the fitted Q-learning
parameters (``tables.ds003474_behavior_fits``, one row per participant and model), with the
``behavior`` and ``regressors`` sections of config/analysis.yaml. For a CSV path the typed Parquet
copy next to it is read when present (it keeps every bit of the fitted parameters). Writes
  tables.ds003474_trial_regressors    one row per learning trial: trial fields, latents, regressors,
                                      PE support flags and fitted parameters
  tables.ds003474_pe_support          one row per participant: PE magnitude support by valence and fit columns
  <derived>/ds003474/trial_regressor_checks.csv   structural checks (the step fails if any check fails)

Usage: python workflow/tables/05_ds003474_trial_regressors.py [--paths config/paths.yaml]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from fbeeg import config
from fbeeg.trial_regressors import (TRIAL_SUPPORT_COLUMNS, attach_support, pe_support, regressor_checks,
                                    trial_latents, trial_regressors)


def read_typed(path: Path) -> pd.DataFrame:
    typed = path if path.suffix == ".parquet" else path.with_suffix(".parquet")
    return pd.read_parquet(typed) if typed.exists() else pd.read_csv(path, low_memory=False)


def write_table(table: pd.DataFrame, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.suffix == ".parquet":
        table.to_parquet(target, index=False, engine="pyarrow")
    else:
        table.to_csv(target, index=False)
        table.to_parquet(target.with_suffix(".parquet"), index=False, engine="pyarrow")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--paths", type=Path, default=None, help="paths file (default config/paths.yaml)")
    parser.add_argument("--analysis", type=Path, default=None, help="analysis file (default config/analysis.yaml)")
    args = parser.parse_args()

    paths = config.load_paths(args.paths)
    analysis = config.load_analysis_config(args.analysis)
    settings = analysis["regressors"]
    tables = paths["tables"]
    trials = read_typed(tables["ds003474_training_trials"])
    fits = read_typed(tables["ds003474_behavior_fits"])

    latents = trial_latents(trials, fits, settings["model"], analysis["behavior"])
    table = trial_regressors(trials, latents, settings["trial_keys"])
    support = pe_support(table, fits, settings["model"], settings["support_fit_columns"],
                         float(settings["practical_sd_threshold"]), float(settings["exact_sd_threshold"]))
    table = attach_support(table, support, [*TRIAL_SUPPORT_COLUMNS, *settings["trial_fit_columns"]])
    checks = regressor_checks(table, support, settings["trial_keys"], {k: float(v) for k, v in settings["checks"]["limits"].items()},
                              settings["checks"]["design_predictors"])

    check_path = paths["derived"] / "ds003474" / "trial_regressor_checks.csv"
    check_path.parent.mkdir(parents=True, exist_ok=True)
    checks.to_csv(check_path, index=False)
    if not checks["passed"].all():
        raise ValueError("Regressor checks failed:\n" + checks.loc[~checks["passed"]].to_string(index=False))
    write_table(table, tables["ds003474_trial_regressors"])
    write_table(support, tables["ds003474_pe_support"])
    # Trialwise latents of both learning models (chosen value, signed PE), read by the latent-model analyses
    parts = []
    for model in ("one_rate", "separate_rate"):
        part = trial_latents(trials, fits, model, analysis["behavior"])
        part = part.rename(columns={"rl_model": "model"}) if "rl_model" in part else part.assign(model=model)
        if "reward" not in part:
            part = part.merge(trials[["participant_id", "trial_number_phase", "reward"]], on=["participant_id", "trial_number_phase"], how="left")
        parts.append(part)
    write_table(pd.concat(parts, ignore_index=True), tables["ds003474_rl_latents"])
    flags = support["pe_support_flag"].value_counts().to_dict()
    print(f"Wrote {len(table)} trial rows ({table.shape[1]} columns) and the PE support of {len(support)} participants; "
          f"support flags: {flags}")


if __name__ == "__main__":
    main()
