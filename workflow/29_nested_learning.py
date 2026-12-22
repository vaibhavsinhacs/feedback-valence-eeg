"""Nested-rate sensitivity using workflow 28 choices, fit candidates and fixed EEG markers."""
import argparse
from pathlib import Path
from time import monotonic

import pandas as pd

from fbeeg import choice_fit, config, nested_learning as nl, punishment as p
from fbeeg.parallel import ordered_map


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", type=Path)
    parser.add_argument("--analysis", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--time-first", type=int)
    args = parser.parse_args()
    start = monotonic()
    paths = config.load_paths(args.paths)
    analysis = config.load_analysis_config(args.analysis)
    settings = choice_fit.procedure_settings(analysis["choice_fit"], "unconstrained_ml")
    src = paths["results"] / "punishment_coupling"
    fits = pd.read_parquet(src / "fits.parquet")
    ledger = pd.read_parquet(src / "ledger.parquet")
    starts = pd.read_parquet(src / "starts.parquet")
    units = dict(tuple(ledger.groupby("participant_id")))
    losses = dict(tuple(starts[starts.model.eq("separate_rate")].groupby(nl.INDEX)))
    tasks = [(g, units[key[0]], losses[key].final_objective.to_numpy(), settings)
             for key, g in fits.groupby(nl.INDEX) if key[0] in list(units)[:args.time_first]]
    solutions, diagnostics, traces = zip(*ordered_map(nl.fit_task, tasks, args.workers))
    checks = pd.DataFrame(diagnostics)
    print(len(checks), "starts in seconds", monotonic()-start)
    print(checks.groupby(["history", "coordinates", "winner"]).size())
    if args.time_first:
        return
    out = paths["results"] / "punishment_nested"
    out.mkdir(exist_ok=True, parents=True)
    people = pd.read_csv(src / "membership.csv")
    dual = pd.DataFrame(solutions)
    both = pd.concat([fits.loc[fits.model.eq("one_rate"), dual.columns.drop("winner")], dual], ignore_index=True)
    summary, parameters = p.fit_tables(both, people, settings["near_optimal_tolerance"])
    trace = pd.concat(traces, ignore_index=True)
    matched = p.match_trials(ledger, pd.read_parquet(src / "waveforms.parquet"), trace,
                             pd.read_parquet(paths["tables"]["ds003474_rl_latents"]))
    spec = analysis["punishment_coupling"]
    values, _ = p.participant_tables(matched, spec)
    values = values[values.estimator.ne("hierarchical")]
    association = p.association_table(values, people, spec)
    for name, frame in [("diagnostics", checks), ("fits", dual), ("trajectories", trace),
                        ("trial_matches", matched.drop(columns=p.sample_columns(spec)))]:
        frame.to_parquet(out / (name+".parquet"), index=False)
    for name, frame in [("behavior_summary", summary), ("parameters", parameters),
                        ("coupling", values), ("associations", association)]:
        frame.to_csv(out / (name+".csv"), index=False)
    print("total seconds", monotonic()-start)


if __name__ == "__main__":
    main()
