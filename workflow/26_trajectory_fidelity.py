"""Associate trajectory fidelity with refitted minus oracle recovery in each participant design."""
import argparse
from pathlib import Path

import pandas as pd

from fbeeg import config, trajectory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", type=Path)
    parser.add_argument("--paths", type=Path)
    args = parser.parse_args()
    root = config.load_paths(args.paths)["results"]
    analysis = config.load_analysis_config(args.analysis)
    spec = analysis["diagnostic_prediction"]
    sd = analysis["identifiability"]["noise_levels"][spec["noise"]]
    parts = []
    for method in spec["procedures"]:
        folder = root / method
        fidelity = pd.read_csv(folder / "behavior/refit_fidelity.csv")
        trials = pd.read_csv(folder / "behavior/refit_trajectories.csv", float_precision="round_trip")
        data, checks = trajectory.design_recovery(fidelity, trials, analysis["fidelity"], sd)
        source = pd.read_csv(folder / "fidelity/trajectory_recovery.csv")
        expected = source[source.progression & (source.noise_sd == sd) & (source.mechanism == "signed_pe")
                          & (source.subset == "all")].sort_values("assignment")
        pd.testing.assert_frame_equal(checks, expected[checks.columns].reset_index(drop=True), rtol=0, atol=1e-12)
        parts.append(data.assign(method=method))
    assignments = pd.concat(parts, ignore_index=True)
    designs = assignments.groupby(["participant_id", "method"], as_index=False).agg(
        f=("f", "first"), rho=("rho", "first"), oracle=("oracle", "mean"),
        refit=("refit", "mean"), difference=("difference", "mean"))
    if designs.participant_id.nunique() != analysis["fidelity"]["participants"]:
        raise ValueError("Unexpected trajectory sample")
    summary, draws = trajectory.fidelity_associations(designs, spec)
    out = root / "trajectory_fidelity"
    out.mkdir(exist_ok=True)
    for name, table in [("assignments", assignments), ("designs", designs), ("summary", summary), ("bootstrap", draws)]:
        table.to_csv(out / (name + ".csv"), index=False)


if __name__ == "__main__":
    main()
