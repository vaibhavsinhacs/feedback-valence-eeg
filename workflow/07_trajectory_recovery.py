"""Coefficient attribution simulated on the Q-learning trajectories of the elevated-BDI group.

Reads <results>/behavior/{refit_fidelity, refit_trajectories}.csv (written by
06_behavioral_refits.py) and the ``fidelity`` section of config/analysis.yaml.
Writes <results>/fidelity/trajectory_{checks, recovery, summary}.csv.

Usage: python workflow/07_trajectory_recovery.py [--paths config/paths.yaml]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from fbeeg import config
from fbeeg.trajectory import recovery_summary, trajectory_recovery


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--paths", type=Path, default=None, help="paths file (default config/paths.yaml)")
    parser.add_argument("--analysis", type=Path, default=None, help="analysis file (default config/analysis.yaml)")
    args = parser.parse_args()

    paths = config.load_paths(args.paths)
    analysis = config.load_analysis_config(args.analysis)
    behavior = paths["results"] / "behavior"
    output = paths["results"] / "fidelity"
    output.mkdir(parents=True, exist_ok=True)

    fidelity = pd.read_csv(behavior / "refit_fidelity.csv")
    long = pd.read_csv(behavior / "refit_trajectories.csv", float_precision="round_trip")
    trajectories = {pid: {c: part[c].to_numpy(float) for c in ("valence", "true_pe", "refit_pe")}
                    for pid, part in long.sort_values(["participant_id", "trial"], kind="stable").groupby("participant_id", sort=False)}
    result = trajectory_recovery(fidelity, trajectories, analysis["fidelity"])
    result["summary"] = recovery_summary(result["recovery"])
    for name, table in result.items():
        table.to_csv(output / f"trajectory_{name}.csv", index=False)
    print(f"Wrote trajectory checks for {len(result['checks'])} designs and {len(result['recovery'])} recovery rows to {output}")


if __name__ == "__main__":
    main()
