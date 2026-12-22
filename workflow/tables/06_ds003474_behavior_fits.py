"""Q-learning fits of the ds003474 learning-phase choices (one-rate and separate-rate models).

Reads the learning-phase trials (``tables.ds003474_training_trials``; its typed Parquet copy when the
path is a CSV) and the ``choice_fit`` section of config/analysis.yaml. Fits both models to every
participant with the dataset's selected procedure and every comparison procedure
(``choice_fit.datasets.ds003474``), and writes for each procedure P
  <derived>/ds003474/behavior_fits_<P>.csv (+ .parquet)    one row per participant and model
  <derived>/ds003474/behavior_fit_starts_<P>.parquet       one row per start
and copies the selected procedure's fits to ``tables.ds003474_behavior_fits`` (CSV and Parquet).
A procedure with ``stages`` (unconstrained_ml, unconstrained_ml_initial_stage) is fitted in successive Nelder-Mead
stages (``fbeeg.staged_fit``), which also writes behavior_fits_<P>_<stage>.csv and behavior_fit_grid_start.csv; its
start table has a ``stage`` column.
A hierarchical procedure (``fbeeg.hierarchical_fit``; one prior over all participants) starts from the fits of
its ``initial_procedure`` (fitted in the same run, or read from behavior_fits_<initial_procedure>.parquet) and
also writes behavior_fit_population_<P>.csv and behavior_fit_trace_<P>.csv.

--starts FILE   CSV or Parquet starts (procedure, participant_id, model, start_index and alpha, beta or
                alpha_positive, alpha_negative, beta), tried in start_index order before the generated starts

Usage: python workflow/tables/06_ds003474_behavior_fits.py [--paths config/paths.yaml] [--workers N]
       [--procedures P ...] [--starts starts.csv]
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

from fbeeg import config
from fbeeg.behavior_fit import participant_sequences
from fbeeg.choice_fit import fit_units, parameter_names
from fbeeg.hierarchical_fit import fit_groups
from fbeeg.staged_fit import staged_fits


def read_typed(path: Path) -> pd.DataFrame:
    typed = path if path.suffix == ".parquet" else path.with_suffix(".parquet")
    return pd.read_parquet(typed) if typed.exists() else pd.read_csv(path, low_memory=False)


def supplied_starts(path: Path | None) -> dict[tuple, list[list[float]]]:
    if path is None:
        return {}
    table = (pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)).sort_values(["procedure", "participant_id", "model", "start_index"], kind="stable")
    starts: dict[tuple, list[list[float]]] = {}
    for (procedure, pid, model), rows in table.groupby(["procedure", "participant_id", "model"], sort=False):
        starts[(procedure, pid, model)] = rows[parameter_names(model)].astype(float).to_numpy().tolist()
    return starts


def hierarchical_fits(units: list[dict], procedure: str, choice_fit: dict, seed: int, out: Path, workers: int) -> pd.DataFrame:
    """Hierarchical fits of both models with one prior over all units, in the column layout of ``fit_units``."""
    initial = pd.read_parquet(out / f"behavior_fits_{choice_fit['procedures'][procedure]['initial_procedure']}.parquet")
    order = [u["ids"]["participant_id"] for u in units]
    estimates = {("all", m): initial.loc[initial["model"].eq(m)].set_index("participant_id").loc[order, parameter_names(m)].to_numpy(float)
                 for m in ("one_rate", "separate_rate")}
    result = fit_groups({"all": units}, estimates, choice_fit, seed, procedure=procedure, workers=workers)
    result["population"].to_csv(out / f"behavior_fit_population_{procedure}.csv", index=False)
    result["trace"].to_csv(out / f"behavior_fit_trace_{procedure}.csv", index=False)
    fits = result["fits"].drop(columns="prior_group")
    one = fits["model"].eq("one_rate")
    fits.loc[one, "alpha_positive"] = fits.loc[one, "alpha"]
    fits.loc[one, "alpha_negative"] = fits.loc[one, "alpha"]
    return fits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--paths", type=Path, default=None, help="paths file (default config/paths.yaml)")
    parser.add_argument("--analysis", type=Path, default=None, help="analysis file (default config/analysis.yaml)")
    parser.add_argument("--workers", type=int, default=1, help="worker processes")
    parser.add_argument("--procedures", nargs="*", default=None, help="procedures to fit (default: selected and comparison procedures)")
    parser.add_argument("--starts", type=Path, default=None, help="CSV or Parquet table of supplied starts")
    args = parser.parse_args()

    paths = config.load_paths(args.paths)
    choice_fit = config.load_analysis_config(args.analysis)["choice_fit"]
    dataset = choice_fit["datasets"]["ds003474"]
    procedures = args.procedures or list(dict.fromkeys([dataset["procedure"], *dataset["compare"]]))
    # A hierarchical fit starts from its initial procedure's fits, so those are fitted first.
    procedures = sorted(procedures, key=lambda name: choice_fit["procedures"][name]["method"] == "hierarchical")
    trials = read_typed(paths["tables"]["ds003474_training_trials"])
    units = [{"ids": {"participant_id": item["participant_id"], "participant_number": item["participant_number"]},
              "number": item["participant_number"], "sequence": item["sequence"]} for item in participant_sequences(trials)]

    out = paths["derived"] / "ds003474"
    out.mkdir(parents=True, exist_ok=True)
    supplied = supplied_starts(args.starts)
    for procedure in procedures:
        t0 = time.perf_counter()
        if choice_fit["procedures"][procedure]["method"] == "hierarchical":
            fits = hierarchical_fits(units, procedure, choice_fit, int(dataset["seed"]), out, args.workers)
        elif "stages" in choice_fit["procedures"][procedure]:
            if supplied:
                raise ValueError(f"{procedure} is fitted in stages; --starts does not apply")
            fits, starts = staged_fits(units, choice_fit, procedure, out, args.workers)
            starts.to_parquet(out / f"behavior_fit_starts_{procedure}.parquet", index=False)
        else:
            fits, starts = fit_units(units, [procedure], choice_fit, int(dataset["seed"]), supplied, args.workers)
            starts.to_parquet(out / f"behavior_fit_starts_{procedure}.parquet", index=False)
        fits.to_csv(out / f"behavior_fits_{procedure}.csv", index=False)
        fits.to_parquet(out / f"behavior_fits_{procedure}.parquet", index=False)
        if procedure == dataset["procedure"]:
            target = paths["tables"]["ds003474_behavior_fits"]
            target.parent.mkdir(parents=True, exist_ok=True)
            fits.to_csv(target, index=False)
            fits.to_parquet(target.with_suffix(".parquet"), index=False)
        flagged = fits.groupby("model")["any_practical_boundary"].sum().to_dict()
        single = int(fits["single_start_optimum"].sum())
        print(f"{procedure}: {len(fits)} fits of {len(units)} participants in {time.perf_counter() - t0:.1f} s; "
              f"boundary-flagged by model {flagged}; optimum reached by one start only: {single}")


if __name__ == "__main__":
    main()
