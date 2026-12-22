"""Split-half coupling, within-punishment Q support and saved hierarchical trajectory fidelity."""
import argparse
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd

from fbeeg import config, punishment as p, punishment_diagnostics as d
from fbeeg.parallel import ordered_map


def empirical_inputs(paths):
    """Join the two ERP baselines, scalar theta and all fitted Qs by verified trial keys."""
    root = paths["results"]
    src = root / "punishment_coupling"
    wave = pd.read_parquet(src / "waveforms.parquet")
    base = pd.read_parquet(src / "trial_matches.parquet")
    g = base.query("baseline=='code' and complete and source and reward==0").copy()
    expected = len(g)
    for procedure in ["nested", "transfer"]:
        other = pd.read_parquet(root / ("punishment_"+procedure) / "trial_matches.parquet")
        part = other.query("baseline=='code'")[p.MARKER+["source_ml"]].rename(columns={"source_ml": procedure})
        g = g.merge(part, on=p.MARKER, validate="one_to_one")
    for label in ["code", "paper"]:
        part = wave[wave.baseline.eq(label) & wave.complete]
        part = part[p.KEY + list(part.filter(regex="^uv_"))]
        if label == "paper":
            part = part.rename(columns=lambda c: "paper_"+c if c.startswith("uv_") else c)
        g = g.merge(part, on=p.KEY, validate="one_to_one")
    theta = pd.read_parquet(paths["tables"]["ds003474_fcz_theta"])
    g = g.merge(theta[p.KEY + ["feedback_onset_sec", "fcz_theta_pooled_db"]], on=p.KEY+["feedback_onset_sec"],
                validate="one_to_one")
    if len(g) != expected or not np.isfinite(g[d.FITS+["fcz_theta_pooled_db"]]).all().all():
        raise ValueError("Incomplete cross-method match")
    return g


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", type=Path)
    parser.add_argument("--analysis", type=Path)
    parser.add_argument("--stage", choices=["markers", "fidelity", "summary"], required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--time-first", type=int, help="Time a subset without saving")
    args = parser.parse_args()
    start = monotonic()
    paths = config.load_paths(args.paths)
    analysis = config.load_analysis_config(args.analysis)
    spec = analysis["punishment_coupling"]
    root = paths["results"]
    people = pd.read_csv(root / "punishment_coupling/membership.csv")
    out = root / "punishment_diagnostics"
    output = {}
    if args.stage == "markers":
        g = empirical_inputs(paths)
        drop = pd.read_csv(paths["derived"] / "ds003474/preprocessing/epoch_dropout.csv")
        suffix = analysis["preprocessing"]["ds003474"]["epoch_file_suffix"]
        tasks = [(paths["epochs"] / "ds003474" / (pid+suffix), drop[drop.participant_id == pid], frame, analysis)
                 for pid, frame in g.groupby(d.PID)]
        if len(tasks) != len(people):
            raise ValueError("Missing participants")
        frames = ordered_map(d.empirical_task, tasks[:args.time_first], args.workers)
        output["grid"] = d.source_grid(analysis)
        for label, parts in zip(["support", "markers", "wavelet_bounds"], zip(*frames)):
            output[label] = pd.concat(parts, ignore_index=True)
        print(output["grid"].to_string(index=False))
        print("Maximum neighbour bound", output["wavelet_bounds"].relative_bound.max())
    if args.stage == "fidelity":
        train = pd.read_csv(paths["tables"]["ds003474_training_trials"], usecols=p.KEY).sort_values(p.KEY)
        train["trial"] = train.groupby(d.PID).cumcount()
        tasks = [(i, root / f"refit_repetitions/rep_{i:02}/behavior/refit_trajectories.csv", train, spec)
                 for i in range(analysis["refit_repetitions"]["count"])]
        items = ordered_map(d.repetition, tasks[:args.time_first], args.workers)
        data = pd.concat(items, ignore_index=True).merge(people[[d.PID, "group"]], validate="many_to_one")
        output["fidelity"] = data
        output["repetitions"], output["fidelity_summary"] = d.summarize_fidelity(data)
        print(output["repetitions"].groupby("cohort").pearson_median.describe())
    if args.stage == "summary":
        data = pd.read_csv(out / "markers.csv", float_precision="round_trip")
        support = pd.read_csv(out / "support.csv", float_precision="round_trip")
        output["support_summary"] = d.summarize_support(support.merge(people[[d.PID, "group"]], validate="many_to_one"))
        groups = list(data.groupby(["marker", "estimator"]))[:args.time_first]
        tasks = [(g, people, analysis) for _, g in groups]
        frames = ordered_map(d.summarize_marker, tasks, args.workers)
        for name, parts in zip(["reliability", "associations"], zip(*frames)):
            output[name] = pd.concat(parts, ignore_index=True)
    if not args.time_first:
        out.mkdir(exist_ok=True, parents=True)
        for name, frame in output.items():
            frame.to_csv(out / (name+".csv"), index=False)
    print(args.stage, "seconds", monotonic()-start)


if __name__ == "__main__":
    main()
