"""Calibrate sustained voltage and assess expected rank and neural slope recovery."""
import argparse
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd

from fbeeg import config, waveform_recovery as w
from fbeeg.parallel import ordered_map


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", type=Path)
    parser.add_argument("--analysis", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--timing", action="store_true")
    args = parser.parse_args()
    start = monotonic()
    root = config.load_paths(args.paths)["results"]
    analysis = config.load_analysis_config(args.analysis)
    spec = analysis["punishment_coupling"]
    cfg = spec["recovery"]
    people, frames = w.empirical(root, spec)
    fit, rows, factor = w.calibrate(frames, spec)
    if fit["boundary"] or not np.isfinite(rows.sd).all() or (rows.sd <= 0).any():
        raise ValueError("Calibration does not support random slopes with positive noise")
    x = people.STAI.to_numpy()
    stai = (x-x.mean())/x.std()
    shared = (stai, fit, rows.sd.to_numpy(), factor, cfg)
    predictors = [g[["hierarchical", "source_ml"]].to_numpy().T for g in frames]
    tasks = []
    batch = cfg["batch"]
    for design in ["exact", "trajectory"]:
        n = cfg["exact_draws"] if design == "exact" else cfg["per_trajectory"]
        for i in range(1 if design == "exact" else analysis["refit_repetitions"]["count"]):
            if design == "trajectory":
                path = root / f"refit_repetitions/rep_{i:02}/behavior/refit_trajectories.csv"
                g = pd.read_csv(path, float_precision="round_trip").query("valence == 1").sort_values("trial")
                by_id = dict(tuple(g.groupby("participant_id")))
                predictors = [-by_id[s][["true_pe", "refit_pe"]].to_numpy().T for s in people.participant_id]
            for j in range(0, n, batch):
                tasks.append((design, i, j, min(batch,n-j), predictors, *shared))
                if args.timing:
                    break
            if args.timing:
                break
    draws = pd.concat(ordered_map(w.simulate, tasks, args.workers), ignore_index=True)
    result = w.summarize(draws)
    if not args.timing:
        out = root / "punishment_recovery"
        out.mkdir(exist_ok=True, parents=True)
        pd.DataFrame([fit]).to_csv(out / "calibration.csv", index=False)
        rows.to_csv(out / "scales.csv", index=False)
        np.save(out / "factor.npy", factor)
        draws.to_parquet(out / "draws.parquet", index=False)
        result.to_csv(out / "summary.csv", index=False)
    print(len(tasks), "batches", len(draws), "rows", monotonic()-start, "seconds")


if __name__ == "__main__":
    main()
