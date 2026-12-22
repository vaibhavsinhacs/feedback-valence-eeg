"""Comparison fits under each fitting procedure and the analysis of the other Study 2 visit.

Writes one paths file per run next to its results, derived from the main paths file, and runs the steps in
order (each command is printed; --dry-run prints them only). Run after the derived tables and workflow 10 of
the main run order.

ds003474, for each procedure P in unconstrained_ml, bounded_ml, map and hierarchical (<results>/<P>/,
derived tables in <results>/<P>/derived/, fits <derived>/ds003474/behavior_fits_<P>.csv from tables/06):
    tables/05, tables/12, workflows 01, 02, 03, 04, 09, 06 and 07
    workflow 06 refits with --procedure P (unconstrained_ml: --behavior-refit)
ds003474, unconstrained_ml_initial_stage (the first unconstrained stage alone; <results>/unconstrained_ml_initial_stage/):
    tables/05, tables/12, workflows 02 and 03
ds004532, for each procedure P in unconstrained_ml (fitted as grid_bounded_ml), bounded_ml and map
(<results>/<P>/, model trial table <derived>/ds004532/<P>_model_trials.csv):
    workflow 10 --procedure, tables/17 --predictors <results>/<P>/external_behavior/retained_trials.csv,
    workflow 08 --procedure P, workflow 18
other Study 2 visit, hierarchical and MAP (<results>/other_visit/<P>/, derived tables and epochs in
<derived>/other_visit/ and <epochs>/other_visit/):
    tables/04 --other-visit, tables/13-16 (once), workflow 10 --other-visit, tables/17, workflow 08 --other-visit,
    workflow 18; hierarchical also workflows 01 --other-visit, 21 and 24

Workflow 18 --comparisons on the main paths file then combines the visits and methods (run-order step 18).

Usage: python workflow/run_comparisons.py [--paths config/paths.yaml] [--workers 8] [--parts ds003474 ds004532 other_visit] [--dry-run]
"""

from __future__ import annotations

import argparse
import copy
import os
import subprocess
import sys
from pathlib import Path

import yaml

from fbeeg import config

DS003474 = ("unconstrained_ml", "bounded_ml", "map", "hierarchical")
DS003474_STAGE = "unconstrained_ml_initial_stage"
DS004532 = {"unconstrained_ml": "grid_bounded_ml", "bounded_ml": "bounded_ml", "map": "map"}
OTHER_VISIT = ("hierarchical", "map")
LABEL = "ds004532 joint-model summary"


def as_text(entries):
    return {k: as_text(v) for k, v in entries.items()} if isinstance(entries, dict) else str(entries)


def write(paths: dict, target: Path) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(yaml.safe_dump(as_text(paths), sort_keys=False))
    return target


def ds003474_paths(base: dict, procedure: str) -> Path:
    paths = copy.deepcopy(base)
    root = base["results"] / procedure
    tables = paths["tables"]
    tables["ds003474_behavior_fits"] = base["derived"] / "ds003474" / f"behavior_fits_{procedure}.csv"
    for key, name in (("ds003474_rl_latents", "behavior_latents.parquet"), ("ds003474_trial_regressors", "trial_regressors.parquet"),
                      ("ds003474_pe_support", "pe_support.csv"), ("ds003474_trials", "analysis_trials.parquet")):
        tables[key] = root / "tables" / name
    paths.update(derived=root / "derived", results=root)
    return write(paths, root / "ds003474_paths.yaml")


def ds004532_paths(base: dict, procedure: str) -> Path:
    paths = copy.deepcopy(base)
    root = base["results"] / procedure
    folder = base["derived"] / "ds004532"
    paths["tables"]["ds004532_trials"] = folder / f"{procedure}_trials.csv"
    paths["tables"]["ds004532_model_trials"] = folder / f"{procedure}_model_trials.csv"
    paths["results"] = root
    return write(paths, root / "ds004532_paths.yaml")


def other_visit_paths(base: dict, procedure: str) -> Path:
    paths = copy.deepcopy(base)
    root = base["results"] / "other_visit" / procedure
    derived = base["derived"] / "other_visit"
    for key, name in paths["tables"].items():
        if key.startswith("ds004532"):
            paths["tables"][key] = derived / "ds004532" / Path(name).name
    if procedure != "hierarchical":
        paths["tables"]["ds004532_trials"] = derived / "ds004532" / f"{procedure}_trials.csv"
        paths["tables"]["ds004532_model_trials"] = derived / "ds004532" / f"{procedure}_model_trials.csv"
    paths.update(derived=derived, epochs=base["epochs"] / "other_visit", results=root)
    return write(paths, root / "paths.yaml")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--paths", type=Path, default=None, help="main paths file (default config/paths.yaml)")
    parser.add_argument("--analysis", type=Path, default=None, help="analysis file (default config/analysis.yaml)")
    parser.add_argument("--workers", type=int, default=8, help="processes for the steps that accept --workers")
    parser.add_argument("--parts", nargs="*", default=["ds003474", "ds004532", "other_visit"], choices=["ds003474", "ds004532", "other_visit"])
    parser.add_argument("--dry-run", action="store_true", help="print the commands without running them")
    args = parser.parse_args()
    base = config.load_paths(args.paths)
    common = ["--analysis", str(args.analysis)] if args.analysis else []
    workers = ["--workers", str(args.workers)]

    def run(script: str, paths: Path, *extra: str) -> None:
        command = [sys.executable, f"workflow/{script}.py", "--paths", str(paths), *common, *extra]
        print(" ".join(command), flush=True)
        if not args.dry_run:
            subprocess.run(command, check=True, cwd=config.repository_root(), env={**os.environ})

    if "ds003474" in args.parts:
        for procedure in DS003474:
            paths = ds003474_paths(base, procedure)
            for script in ("tables/05_ds003474_trial_regressors", "tables/12_ds003474_analysis_trials", "01_reliability",
                           "02_geometry", "03_identifiability", "04_conditional_reliability", "09_symptom_models"):
                run(script, paths)
            run("06_behavioral_refits", paths, *(["--behavior-refit"] if procedure == "unconstrained_ml" else ["--procedure", procedure]))
            run("07_trajectory_recovery", paths)
        paths = ds003474_paths(base, DS003474_STAGE)
        for script in ("tables/05_ds003474_trial_regressors", "tables/12_ds003474_analysis_trials", "02_geometry", "03_identifiability"):
            run(script, paths)
    if "ds004532" in args.parts:
        for procedure, fit in DS004532.items():
            paths = ds004532_paths(base, procedure)
            run("10_external_behavior", paths, "--procedure", fit, *workers)
            run("tables/17_ds004532_trials", paths, "--predictors", str(base["results"] / procedure / "external_behavior" / "retained_trials.csv"))
            run("08_population_models", paths, "--procedure", procedure)
            run("18_external_model_table", paths, "--label", f"{LABEL} {procedure}")
    if "other_visit" in args.parts:
        for procedure in OTHER_VISIT:
            paths = other_visit_paths(base, procedure)
            if procedure == "hierarchical":
                run("tables/04_ds004532_recordings", paths, "--other-visit")
                run("tables/13_ds004532_eeg_qc", paths, *workers)
                run("tables/14_ds004532_eligibility", paths)
                run("tables/15_ds004532_fcz_theta", paths, *workers)
                run("tables/16_ds004532_feature_trials", paths, *workers)
            run("10_external_behavior", paths, "--other-visit", "--procedure", procedure, *workers)
            predictors = [] if procedure == "hierarchical" else ["--predictors", str(base["results"] / "other_visit" / procedure / "external_behavior" / "retained_trials.csv")]
            run("tables/17_ds004532_trials", paths, *predictors)
            run("08_population_models", paths, "--other-visit", "--procedure", procedure)
            run("18_external_model_table", paths, "--label", f"{LABEL} other visit {procedure}")
            if procedure == "hierarchical":
                run("01_reliability", paths, "--other-visit")
                run("21_eog_valence", paths, *workers)
                run("24_eog_sensitivity", paths)


if __name__ == "__main__":
    main()
