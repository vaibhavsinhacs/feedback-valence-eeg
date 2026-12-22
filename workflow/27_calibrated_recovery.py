"""Profile REML variance components and simulate exact-design recovery and split-half reliability."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from fbeeg import calibration as cal, config
from fbeeg.generator_comparison import ESTIMATORS


def check_benchmarks(folder, comparison, settings):
    """Confirm the three comparison levels reproduce both workflow 03 recovery medians."""
    source = pd.read_csv(folder / "identifiability/recovery.csv").set_index(["noise_id", "mechanism", "estimator_id"])
    for row in comparison.itertuples():
        if row.level in settings["noise_levels"]:
            key = ESTIMATORS[row.generator][int(row.estimator == "joint")]
            target = source.loc[(row.level, row.generator, key)]
            np.testing.assert_allclose([row.pearson, row.spearman],
                                       [target.recovery_median, target.spearman_recovery_median], atol=1e-12, rtol=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", type=Path)
    parser.add_argument("--paths", type=Path)
    args = parser.parse_args()
    paths = config.load_paths(args.paths)
    analysis = config.load_analysis_config(args.analysis)
    settings = analysis["identifiability"]
    spec = settings["calibration"]
    root = paths["results"]
    out = root / "calibration"
    out.mkdir(exist_ok=True)
    source = root / "external_behavior/training_trials.csv"
    study = cal.study1_trials(pd.read_csv(paths["tables"]["ds004532_trials"]), pd.read_csv(source), analysis)
    primary = cal.primary_trials(pd.read_parquet(root / "hierarchical/tables/analysis_trials.parquet"), analysis)
    fits = {key: cal.fit_calibration(frame, spec["confidence_level"])
            for key, frame in [("primary", primary), ("study1", study)]}
    pd.DataFrame.from_dict(fits, orient="index").to_csv(out / "estimates.csv", index_label="cohort")
    external = cal.study1_reliability(study, fits["study1"], settings,
                                      analysis["external"]["reliability_minimum_per_valence"])
    splits = [external.assign(cohort="study1", calibration="study1")]
    tables = {"comparison": [], "recovery": [], "selection": []}
    first = {}
    for method in settings["generator_comparison"]["procedures"]:
        folder = root / method
        trials = pd.read_parquet(folder / "tables/analysis_trials.parquet")
        comparison, recovery, selection, outcomes = cal.simulate_method(trials, analysis, fits, method)
        check_benchmarks(folder, comparison, settings)
        for name, frame in zip(tables, [comparison, recovery, selection]):
            tables[name].append(frame)
        for level, y in outcomes.items():
            if method == "hierarchical":
                split = cal.split_reliability(primary, y)
                splits.append(split.assign(cohort="primary", calibration=level))
            if level not in first:
                first[level] = y
            else:
                np.testing.assert_array_equal(first[level], y)
        print(method, "benchmarks verified", flush=True)
    for name, frames in tables.items():
        pd.concat(frames, ignore_index=True).to_csv(out / (name + ".csv"), index=False)
    draws = pd.concat(splits, ignore_index=True)
    draws.to_csv(out / "reliability_draws.csv", index=False)
    summary = draws.groupby(["cohort", "calibration", "split", "groups", "observed"]).simulated.agg(
        mean="mean", mcse="sem", median="median", q025=lambda x: x.quantile(.025),
        q975=lambda x: x.quantile(.975), draws="count").reset_index()
    summary.to_csv(out / "reliability.csv", index=False)


if __name__ == "__main__":
    main()
