"""EOG valence contrasts by cohort on measurement-eligible trials after tables/15."""
import argparse
from pathlib import Path

import pandas as pd

from fbeeg import config, eog
from fbeeg.parallel import ordered_map


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", type=Path)
    parser.add_argument("--analysis", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    paths = config.load_paths(args.paths)
    analysis = config.load_analysis_config(args.analysis)
    theta = analysis["timefreq"]["external_fcz_theta"]
    suffix = analysis["preprocessing"]["ds004532"]["epoch_file_suffix"]
    labels = pd.read_csv(paths["tables"]["ds004532_retained_trials"])
    tasks = [(trials, paths["epochs"] / "ds004532" / f"{pid}_{sid}{suffix}", theta)
             for (pid, sid), trials in labels.groupby(["participant_id", "session_id"])]
    trials = pd.concat(ordered_map(eog.session_amplitudes, tasks, args.workers), ignore_index=True)
    out = paths["results"] / "eog"
    out.mkdir(parents=True, exist_ok=True)
    trials.to_csv(out / "amplitudes.csv", index=False)
    eog.valence_tests(trials).to_csv(out / "valence.csv", index=False)


if __name__ == "__main__":
    main()
