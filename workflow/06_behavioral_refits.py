"""Simulation from the fitted Q-learning parameters, refit, and refitted-PE fidelity.

Reads ``tables.ds003474_training_trials``, ``ds003474_behavior_fits`` and
``ds003474_participants`` (config/paths.yaml) and the ``behavior`` section of
config/analysis.yaml. Writes <results>/behavior/{behavior_refits,
refit_fidelity, refit_trajectories}.csv.

--refits FILE      use an existing refit table instead of refitting (fidelity is recomputed)
--procedure P      refit procedure (default ``choice_fit.datasets.ds003474.procedure``; a hierarchical
                   procedure re-estimates one prior over all simulated participants)
--behavior-refit   refit with the ``behavior`` section's refit settings instead

Usage: python workflow/06_behavioral_refits.py [--paths config/paths.yaml] [--refits behavior_refits.csv] [--procedure P | --behavior-refit]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from fbeeg import config
from fbeeg.behavior_recovery import run_behavioral_recovery
from fbeeg.choice_fit import procedure_settings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--paths", type=Path, default=None, help="paths file (default config/paths.yaml)")
    parser.add_argument("--analysis", type=Path, default=None, help="analysis file (default config/analysis.yaml)")
    parser.add_argument("--refits", type=Path, default=None, help="existing refit table to use instead of refitting")
    parser.add_argument("--procedure", default=None, help="choice_fit procedure for the refits (default: the ds003474 choice_fit procedure)")
    parser.add_argument("--behavior-refit", action="store_true", help="refit with the behavior.recovery refit settings instead of a choice_fit procedure")
    args = parser.parse_args()

    paths = config.load_paths(args.paths)
    analysis = config.load_analysis_config(args.analysis)
    tables = paths["tables"]
    output = paths["results"] / "behavior"
    output.mkdir(parents=True, exist_ok=True)

    refits = pd.read_csv(args.refits, float_precision="round_trip") if args.refits else None
    procedure = None
    if not args.behavior_refit:
        procedure = procedure_settings(analysis["choice_fit"], args.procedure or analysis["choice_fit"]["datasets"]["ds003474"]["procedure"])
        if procedure["method"] == "hierarchical":
            procedure["initial_settings"] = procedure_settings(analysis["choice_fit"], procedure["initial_procedure"])
    result = run_behavioral_recovery(
        pd.read_csv(tables["ds003474_training_trials"], low_memory=False),
        pd.read_csv(tables["ds003474_behavior_fits"]),
        pd.read_csv(tables["ds003474_participants"]),
        analysis["behavior"],
        refits=refits,
        procedure=procedure,
    )
    result["refits"].to_csv(output / "behavior_refits.csv", index=False)
    result["refit_fidelity"].to_csv(output / "refit_fidelity.csv", index=False)
    trajectories = pd.concat(
        [pd.DataFrame({"participant_id": pid, "trial": range(len(t["valence"])), **t}) for pid, t in result["trajectories"].items()],
        ignore_index=True,
    )
    trajectories.to_csv(output / "refit_trajectories.csv", index=False)
    print(f"Wrote refits and fidelity for {len(result['refit_fidelity'])} participants to {output}")


if __name__ == "__main__":
    main()
