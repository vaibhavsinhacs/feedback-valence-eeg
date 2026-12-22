"""Estimate punishment PE coupling from ds003474 behavioural histories and retained FCz epochs."""
import argparse
from pathlib import Path
from time import monotonic

import pandas as pd

from fbeeg import config, punishment
from fbeeg.parallel import ordered_map


def extract(paths, analysis, workers, limit):
    """Extract the two ERP baselines from the same retained feedback epochs."""
    suffix = analysis["preprocessing"]["ds003474"]["epoch_file_suffix"]
    dropout = pd.read_csv(paths["derived"] / "ds003474/preprocessing/epoch_dropout.csv")
    files = sorted((paths["epochs"] / "ds003474").glob(f"*{suffix}"))[:limit]
    tasks = [(f, dropout[dropout.participant_id.eq(f.name[:-len(suffix)])],
              analysis["erp"], analysis["punishment_coupling"]) for f in files]
    wave = pd.concat(ordered_map(punishment.waveform_task, tasks, workers), ignore_index=True)
    if not limit:
        expected = dropout[dropout.retained].set_index(punishment.KEY).index.sort_values()
        for _, group in wave.groupby("baseline"):
            if not expected.equals(group.set_index(punishment.KEY).index.sort_values()):
                raise ValueError("Epoch keys differ from the retained trials")
    return wave


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", type=Path)
    parser.add_argument("--paths", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--stage", choices=["epochs", "fit", "summary"], required=True)
    parser.add_argument("--time-first", type=int, help="Time a subset without writing outputs")
    args = parser.parse_args()
    if args.time_first is not None and (args.time_first < 1 or args.stage == "summary"):
        parser.error("--time-first requires a positive count and the fit or epochs stage")
    paths = config.load_paths(args.paths)
    analysis = config.load_analysis_config(args.analysis)
    out = paths["results"] / "punishment_coupling"
    out.mkdir(exist_ok=True, parents=True)
    start = monotonic()
    if args.stage == "fit":
        members = punishment.membership(paths, analysis["punishment_coupling"]["source_group_cut"])
        ledger = punishment.ledger(paths)
        groups = list(ledger.groupby("participant_id"))[:args.time_first]
        if not args.time_first and set(members.participant_id) != {s for s, _ in groups}:
            raise ValueError("Incomplete participant histories")
        tasks = [(s, g, analysis) for s, g in groups]
        results = ordered_map(punishment.fit_task, tasks, args.workers)
        print(ledger.groupby(["source", "current"], dropna=False).size())
        if not args.time_first:
            members.to_csv(out / "membership.csv", index=False)
            ledger.to_parquet(out / "ledger.parquet", index=False)
            for name, frames in zip(["fits", "starts", "trajectories"], zip(*results)):
                pd.concat(frames, ignore_index=True).to_parquet(out / (name + ".parquet"), index=False)
    if args.stage == "summary":
        spec = analysis["punishment_coupling"]
        people = pd.read_csv(out / "membership.csv")
        fits = pd.read_parquet(out / "fits.parquet")
        traces = pd.read_parquet(out / "trajectories.parquet")
        summary, parameters = punishment.fit_tables(fits, people, analysis["choice_fit"]["near_optimal_tolerance"])
        comparison = punishment.compare_histories(traces, fits)
        if not pd.read_csv(paths["tables"]["ds003474_behavior_fits"]).procedure.eq("hierarchical").all():
            raise ValueError("Expected hierarchical behaviour tables")
        matched = punishment.match_trials(pd.read_parquet(out / "ledger.parquet"),
                                          pd.read_parquet(out / "waveforms.parquet"), traces,
                                          pd.read_parquet(paths["tables"]["ds003474_rl_latents"]))
        values, points = punishment.participant_tables(matched, spec)
        associations = punishment.association_table(values, people, spec)
        print(associations.query("minimum == 3 and symptom == 'stai' and selection == 'matched' and baseline == 'code'"))
        if not args.time_first:
            for name, table in [("behavior_summary", summary), ("parameters", parameters),
                                ("trajectory_comparisons", comparison), ("coupling", values), ("associations", associations)]:
                table.to_csv(out / (name + ".csv"), index=False)
            points.to_parquet(out / "timepoints.parquet", index=False)
            matched.drop(columns=punishment.sample_columns(spec)).to_parquet(out / "trial_matches.parquet", index=False)
    if args.stage == "epochs":
        wave = extract(paths, analysis, args.workers, args.time_first)
        print(wave.groupby(["baseline", "complete"]).size())
        if not args.time_first:
            wave.to_parquet(out / "waveforms.parquet", index=False)
    print(args.stage, "seconds", monotonic() - start)


if __name__ == "__main__":
    main()
