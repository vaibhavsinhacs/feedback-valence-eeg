"""Repeat the hierarchical choices and trajectory simulations with independent random streams."""
import argparse
from copy import deepcopy
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import yaml

from fbeeg import config
from fbeeg.parallel import ordered_map


def summarize(f, trajectory, analysis):
    """Return count split by PE support, median fidelities and all-design recovery."""
    spec = analysis["refit_repetitions"]
    limit = analysis["fidelity"]["trajectory"]["support_threshold"]
    noise = analysis["identifiability"]["noise_levels"][spec["noise"]]
    selected = (f.f >= spec["overall_min"]) & (f.rho < spec["residual_max"])
    supported = (f.true_residual_sd > limit) & (f.fitted_residual_sd > limit)
    row = trajectory[trajectory.progression & (trajectory.subset == "all") &
                     (trajectory.mechanism == "signed_pe") & (trajectory.noise_sd == noise)]
    if len(f) != 122 or f.participant_id.nunique() != 122 or row.n.tolist() != [46]:
        raise ValueError("Unexpected sample size")
    if not np.isfinite(f[["f", "rho", "true_residual_sd", "fitted_residual_sd"]]).all().all():
        raise ValueError("Incomplete fidelity measures")
    return dict(conditioning_limited=int((selected & ~supported).sum()),
                fidelity_limited=int((selected & supported).sum()),
                median_overall=f.f.median(), median_residual=f.rho.median(),
                trajectory_pearson=row.refit_target_recovery_mean.item(),
                trajectory_spearman=row.refit_target_spearman_recovery_mean.item())


def repeat(task):
    """Run workflows 06 and 07 with independent seeds and a separate output directory."""
    directory, paths, analysis, seeds = task
    directory.mkdir(parents=True, exist_ok=True)
    cfg = deepcopy(analysis)
    cfg["behavior"]["recovery"].update(base_seed=seeds[0], fit_base_seed=seeds[1])
    cfg["fidelity"]["seed"] = seeds[2]
    for name, data in [("analysis", cfg), ("paths", dict(paths, results=str(directory)))]:
        target = directory / (name + ".yaml")
        text = yaml.safe_dump(data, sort_keys=False)
        if target.exists() and target.read_text() != text:
            raise ValueError(f"Incompatible settings at {target}")
        target.write_text(text)
    done = directory / "statistics.csv"
    if not done.exists():
        for script in ["06_behavioral_refits.py", "07_trajectory_recovery.py"]:
            args = [sys.executable, str(Path(__file__).with_name(script)), "--paths", str(directory / "paths.yaml"),
                    "--analysis", str(directory / "analysis.yaml")]
            if script.startswith("06"):
                args.extend(["--procedure", "hierarchical"])
            with (directory / "run.log").open("a") as log:
                subprocess.run(args, stdout=log, stderr=subprocess.STDOUT, check=True)
        f = pd.read_csv(directory / "behavior/refit_fidelity.csv")
        t = pd.read_csv(directory / "fidelity/trajectory_summary.csv")
        pd.DataFrame([summarize(f, t, cfg)]).to_csv(done, index=False)
    print(directory.name, "complete", flush=True)
    return pd.read_csv(done, float_precision="round_trip").iloc[0].to_dict()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", type=Path, default=config.repository_root() / "config/paths.yaml")
    parser.add_argument("--analysis", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    analysis = config.load_analysis_config(args.analysis)
    if analysis["choice_fit"]["datasets"]["ds003474"]["procedure"] != "hierarchical":
        raise ValueError("Hierarchical generating fits required")
    paths = config.load_yaml(args.paths)
    out = config.load_paths(args.paths)["results"] / "refit_repetitions"
    spec = analysis["refit_repetitions"]
    children = np.random.SeedSequence(spec["seed"]).spawn(3 * spec["count"])
    seeds = np.array([s.generate_state(1, dtype=np.uint64)[0] >> np.uint64(1) for s in children]).reshape(-1, 3)
    out.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(seeds, columns=["simulation", "fit", "trajectory"]).to_csv(out / "seeds.csv", index_label="repetition")
    tasks = [(out / f"rep_{i:02}", paths, analysis, row.tolist()) for i, row in enumerate(seeds)]
    rows = pd.DataFrame(ordered_map(repeat, tasks, args.workers))
    if len(rows) != spec["count"] or not np.isfinite(rows).all().all():
        raise ValueError("Incomplete repetitions")
    rows.to_csv(out / "repetitions.csv", index_label="repetition")
    pd.DataFrame(dict(mean=rows.mean(), mcse=rows.std(ddof=1) / np.sqrt(len(rows)),
                      repetitions=len(rows))).to_csv(out / "summary.csv", index_label="measure")


if __name__ == "__main__":
    main()
