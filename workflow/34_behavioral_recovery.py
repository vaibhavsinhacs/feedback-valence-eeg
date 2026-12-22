"""Behavioural parameter recovery with three generating and three refitting methods (Table S3).

Groups: the elevated-BDI participants of ds003474 (``reliability_sample``) and the Study 1 and Study 2
sessions of ds004532, each its own group. Generators: each unit's bounded-ML, MAP and hierarchical
estimates of the one-rate and dual-rate models. Every simulated dataset (k = 0..datasets-1) is refitted with
bounded ML and MAP (100 starts) and hierarchically, the prior re-estimated on the simulated group.

Stages, run in this order:
  generators  hierarchical fits of both models in both datasets (ds003474 one prior over all participants,
              ds004532 one prior per cohort), initialised from the bounded-ML fits
  simulate    one job per (group, model, generator, k); jobs write parts/*.csv, so a stopped run resumes
  summarize   Pearson, Spearman, RMSE and median error per cell (alpha native scale, log beta), Monte Carlo
              SEs from bootstrap draws of whole simulated datasets, and mean and worst case over generators

Reads <derived>/ds003474/behavior_fits_{bounded_ml,map}.parquet (tables/06), ``tables.ds003474_training_trials``,
``tables.ds003474_participants``, <results>/external_behavior/training_trials.csv (workflow 10) and
<results>/{bounded_ml,map}/external_behavior/fits_long.csv (workflow 10 with --procedure bounded_ml and map,
results in those subfolders). Writes <results>/behavioral_recovery/: generators/, parts/, recovery.csv,
prior.csv, tradeoff.csv, fit_counts.csv and across_generators.csv.

Usage: python workflow/34_behavioral_recovery.py --stage generators|simulate|summarize [--workers 15] [--datasets N]
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from fbeeg import config, method_recovery as mr


def read_typed(path: Path) -> pd.DataFrame:
    typed = path if path.suffix == ".parquet" else path.with_suffix(".parquet")
    return pd.read_parquet(typed) if typed.exists() else pd.read_csv(path, low_memory=False)


def inputs(paths, analysis):
    """Units and bounded-ML and MAP fits of both datasets, and the elevated-BDI participant identifiers."""
    root = paths["results"]
    fits3 = {m: pd.read_parquet(paths["derived"] / "ds003474" / f"behavior_fits_{m}.parquet") for m in ("bounded_ml", "map")}
    primary = mr.ds003474(read_typed(paths["tables"]["ds003474_training_trials"]), fits3)
    training = pd.read_csv(root / "external_behavior" / "training_trials.csv", low_memory=False)
    fits4 = {m: pd.read_csv(root / m / "external_behavior" / "fits_long.csv") for m in ("bounded_ml", "map")}
    external = mr.ds004532(training, fits4, analysis["external_behavior"]["symbols"])
    sample = analysis["datasets"]["ds003474"]["reliability_sample"]
    participants = pd.read_csv(paths["tables"]["ds003474_participants"])
    keep = set(participants.loc[participants[sample["score_column"]].ge(sample["minimum_score"]), "participant_id"])
    return primary, external, keep


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--paths", type=Path, default=None, help="paths file (default config/paths.yaml)")
    parser.add_argument("--analysis", type=Path, default=None, help="analysis file (default config/analysis.yaml)")
    parser.add_argument("--stage", choices=("generators", "simulate", "summarize"), required=True)
    parser.add_argument("--workers", type=int, default=1, help="processes (results do not depend on it)")
    parser.add_argument("--datasets", type=int, default=None, help="simulated datasets per cell (default method_recovery.datasets)")
    args = parser.parse_args()
    paths = config.load_paths(args.paths)
    analysis = config.load_analysis_config(args.analysis)
    choice, settings = analysis["choice_fit"], analysis["method_recovery"]
    out = paths["results"] / "behavioral_recovery"
    generators, parts = out / "generators", out / "parts"
    for folder in (generators, parts):
        folder.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    if args.stage in ("generators", "simulate"):
        primary, external, keep = inputs(paths, analysis)

    if args.stage == "generators":
        rows = []
        for dataset, (groups, other, keys) in (("ds003474", primary), ("ds004532", external)):
            result = mr.fit_generators(groups, other, choice, int(choice["datasets"][dataset]["seed"]), args.workers)
            for name, frame in result.items():
                frame.to_csv(generators / f"{dataset}_{name}.csv", index=False)
            rows += mr.comparison(dataset, result, other, keys)
            pd.DataFrame(rows).to_csv(generators / "comparison.csv", index=False)
            print(f"{dataset}: hierarchical fits in {time.perf_counter() - t0:.1f} s", flush=True)
        return

    if args.stage == "simulate":
        groups, truths = mr.build_groups(primary, external, keep, generators)
        common = {"parts": parts, "choice_fit": choice, "seed": int(settings["seed"]), "reward": np.asarray(settings["reward_probabilities"], dtype=float)}
        todo = mr.tasks(groups, truths, args.datasets or int(settings["datasets"]), common)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for i, _ in enumerate(pool.map(mr.job, todo, chunksize=1)):
                if (i + 1) % 20 == 0 or i + 1 == len(todo):
                    print(f"{i + 1}/{len(todo)} jobs, {time.perf_counter() - t0:.0f} s", flush=True)
        return

    n = int(settings["datasets"])
    data = mr.read_parts(parts, choice["boundary_flags"])
    rec, sigma, tradeoff, counts, draws = mr.aggregate(data, n, int(settings["seed"]), int(settings["bootstrap_draws"]))
    across = mr.robustness(rec, counts, draws, pd.read_csv(generators / "comparison.csv", float_precision="round_trip"))
    for name, frame in (("recovery", rec), ("prior", sigma), ("tradeoff", tradeoff), ("fit_counts", counts), ("across_generators", across)):
        frame.to_csv(out / f"{name}.csv", index=False)
    print(f"Summarized {len(data):,} refits in {out}")


if __name__ == "__main__":
    main()
