"""Check discrepant dual-rate solutions in both coordinate systems after workflow 29."""
import argparse
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from fbeeg import config, choice_fit, nested_learning as nl, punishment as p


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", type=Path)
    parser.add_argument("--analysis", type=Path)
    parser.add_argument("--time-first", type=int)
    args = parser.parse_args()
    start = monotonic()
    paths = config.load_paths(args.paths)
    analysis = config.load_analysis_config(args.analysis)
    settings = choice_fit.procedure_settings(analysis["choice_fit"], "unconstrained_ml")
    src = paths["results"] / "punishment_coupling"
    nested = paths["results"] / "punishment_nested"
    out = paths["results"] / "punishment_transfer"
    ledger = pd.read_parquet(src / "ledger.parquet")
    dual = pd.read_parquet(nested / "fits.parquet")
    traces = pd.read_parquet(nested / "trajectories.parquet")
    tasks = list(nl.transfer_tasks(dual, ledger, settings))
    dual = dual.drop(columns=["single_start_optimum", "n_successful_starts"]).set_index(nl.INDEX)
    dual["winner"] = "incoming"
    checks = []
    for task in tasks[:args.time_first]:
        record, info, q = nl.transfer_task(task)
        checks.append(info)
        key = tuple(record.pop(col) for col in nl.INDEX)
        dual.loc[key, list(record)] = list(record.values())
        take = (traces[nl.INDEX] == list(key)).all(axis=1)
        if not traces.loc[take, "feedback_source_event_row"].is_monotonic_increasing:
            raise ValueError("Unordered trajectory")
        traces.loc[take, "q"] = q
    print(len(checks), "starts, seconds", monotonic()-start)
    if args.time_first:
        return
    dual = dual.reset_index()
    common = pd.read_parquet(src / "fits.parquet").query("model == 'one_rate'")
    both = pd.concat([common, dual], ignore_index=True)
    people = pd.read_csv(src / "membership.csv")
    summary, parameters = p.fit_tables(both, people, settings["near_optimal_tolerance"])
    if summary.dual_worse.any() or not np.isfinite(dual.negative_log_likelihood).all():
        raise ValueError("Invalid nested fit")
    summary = summary.drop(columns=["single", "successful"])
    matched = p.match_trials(ledger, pd.read_parquet(src / "waveforms.parquet"), traces,
                             pd.read_parquet(paths["tables"]["ds003474_rl_latents"]))
    spec = analysis["punishment_coupling"]
    values, _ = p.participant_tables(matched, spec)
    values = values[values.estimator.ne("hierarchical")]
    association = p.association_table(values, people, spec)
    agreement = []
    source = traces[(traces.history == "source") & (traces.reward == 0)]
    for s, g in source.groupby("participant_id"):
        y = g.pivot(index="feedback_source_event_row", columns="coordinates", values="q")
        agreement.append(dict(participant_id=s, rho=spearmanr(y.direct, y.open_logit).statistic))
    out.mkdir(exist_ok=True, parents=True)
    for name, frame in [("diagnostics", pd.DataFrame(checks)), ("fits", dual), ("trajectories", traces),
                        ("trial_matches", matched.drop(columns=p.sample_columns(spec)))]:
        frame.to_parquet(out / (name+".parquet"), index=False)
    for name, frame in [("behavior_summary", summary), ("parameters", parameters), ("rank_agreement", pd.DataFrame(agreement)),
                        ("coupling", values), ("associations", association)]:
        frame.to_csv(out / (name+".csv"), index=False)
    print("total seconds", monotonic()-start)


if __name__ == "__main__":
    main()
