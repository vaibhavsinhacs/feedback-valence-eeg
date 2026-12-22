"""Run exact-design pure and mixed generator comparisons for the four behavioural procedures."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from fbeeg import config, generator_comparison as gc


def check_pure(folder, selection, recovery):
    """Match all pure selection rates and joint recovery medians to workflow 03."""
    models = pd.read_csv(folder / "model_selection.csv").set_index(["noise_id", "mechanism"])
    slopes = pd.read_csv(folder / "recovery.csv").set_index(["noise_id", "mechanism", "estimator_id"])
    for row in selection.itertuples():
        if row.generator in gc.ESTIMATORS:
            expected = models.loc[(row.noise_id, row.generator), "selection_rate__" + row.model]
            np.testing.assert_allclose(row.rate, expected, atol=1e-12, rtol=0)
    for row in recovery.itertuples():
        if row.generator in gc.ESTIMATORS and row.estimator == "joint":
            expected = slopes.loc[(row.noise_id, row.generator, gc.ESTIMATORS[row.target][1])]
            np.testing.assert_allclose([row.pearson, row.spearman],
                                       [expected.recovery_median, expected.spearman_recovery_median],
                                       atol=1e-12, rtol=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", type=Path)
    parser.add_argument("--paths", type=Path)
    parser.add_argument("--single-predictors", action="store_true", help="check paired draws and write cross-recovery only")
    args = parser.parse_args()
    root = config.load_paths(args.paths)["results"]
    analysis = config.load_analysis_config(args.analysis)
    settings = analysis["identifiability"]
    parts = []
    for method in settings["generator_comparison"]["procedures"]:
        folder = root / method
        trials = pd.read_parquet(folder / "tables/analysis_trials.parquet")
        draws = gc.run_method(trials, analysis, method)
        check_pure(folder / "identifiability", *gc.summarize(draws, settings))
        parts.append(draws)
        print(method, "pure cases verified", flush=True)
    draws = pd.concat(parts, ignore_index=True)
    selection, recovery = gc.summarize(draws, settings)
    out = root / "generator_comparison"
    out.mkdir(exist_ok=True)
    if args.single_predictors:
        previous = pd.read_csv(out / "draws.csv", float_precision="round_trip", keep_default_na=False, na_values=[""])
        pd.testing.assert_frame_equal(draws[previous.columns], previous, check_exact=True)
        gc.single_recovery(draws, settings).to_csv(out / "single_recovery.csv", index=False)
        return
    for name, data in [("single_recovery", gc.single_recovery(draws, settings)), ("draws", draws), ("selection", selection), ("recovery", recovery)]:
        data.to_csv(out / (name + ".csv"), index=False)


if __name__ == "__main__":
    main()
