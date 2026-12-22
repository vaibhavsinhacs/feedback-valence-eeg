"""Population models of feedback theta in ds004532: valence, signed PE and joint models.

Reads the retained ds004532 feedback trials (``tables.ds004532_model_trials``)
and the ``models`` section of config/analysis.yaml. Writes to <results>/models/ (.csv):
fits, coefficients, comparison, pe_model_sensitivity, session_structure,
full_sample_agreement, heldout_folds, heldout_summary, heldout_pairwise, partial_r2, winners,
heldout_null and heldout_null_replicates (calibrated null of the joint minus valence-only
comparison), heldout_heterogeneity_{sessions,summary,replicates} (session fits, Cochran Q,
random-effects summaries, random-slope calibrations).

--other-visit   a separate Study 2 visit, with its own trial table and results directory
--procedure P   the fit used to construct the trial table

For reproducible sums use OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1.
Usage: python workflow/08_population_models.py [--paths config/paths.yaml]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from fbeeg import config
from fbeeg.heldout_heterogeneity import calibrate
from fbeeg.population_models import heldout_null, run_population_models

OUTPUT_NAMES = {
    "models": "fits", "coefficients": "coefficients", "comparison": "comparison",
    "pe_model_sensitivity": "pe_model_sensitivity", "session_structure": "session_structure",
    "full_sample_agreement": "full_sample_agreement", "folds": "heldout_folds", "cv_summary": "heldout_summary",
    "pairwise": "heldout_pairwise", "partial_r2": "partial_r2", "winners": "winners",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--paths", type=Path, default=None, help="paths file (default config/paths.yaml)")
    parser.add_argument("--analysis", type=Path, default=None, help="analysis file (default config/analysis.yaml)")
    parser.add_argument("--procedure", help="choice model fitting procedure used for these trials")
    parser.add_argument("--other-visit", action="store_true", help="analyse the alternate Study 2 visit separately")
    args = parser.parse_args()

    paths = config.load_paths(args.paths)
    analysis = config.load_analysis_config(args.analysis)
    method = args.procedure or analysis["choice_fit"]["datasets"]["ds004532"]["procedure"]
    if args.other_visit:
        role = analysis["models"]["other_visit"]
        analysis["models"]["cohorts"] = [role]
        analysis["models"]["holm_family"]["cohort"] = role
    output = paths["results"] / "models"
    output.mkdir(parents=True, exist_ok=True)

    trials = pd.read_csv(paths["tables"]["ds004532_model_trials"], low_memory=False)
    result = run_population_models(trials, analysis["models"])
    for key, name in OUTPUT_NAMES.items():
        result[key].to_csv(output / f"{name}.csv", index=False)
    null_summary, null_replicates = heldout_null(trials, analysis["models"])
    null_summary.to_csv(output / "heldout_null.csv", index=False)
    null_replicates.to_csv(output / "heldout_null_replicates.csv", index=False)
    for name, frame in calibrate(trials, analysis["models"], method, output).items():
        frame.to_csv(output / f"heldout_heterogeneity_{name}.csv", index=False)
    print(f"Wrote {len(result['models'])} model fits and {len(result['pairwise'])} held-out comparisons to {output}")


if __name__ == "__main__":
    main()
