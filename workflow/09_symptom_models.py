"""Symptom moderation of feedback theta in ds003474: benchmark and symptom-context models.

Reads the trial table (``tables.ds003474_trials``) and the ``symptoms`` section of
config/analysis.yaml. Writes to <results>/symptoms/: benchmark_{coefficients,
targets, within_group, diagnostics}.csv and context_{participants, descriptives, scales,
correlation, models, slopes, wild_bootstrap, statsmodels, leave_one_out,
leave_one_out_summary}.csv.

Usage: python workflow/09_symptom_models.py [--paths config/paths.yaml]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from fbeeg import config
from fbeeg.symptoms import benchmark_models, context_models, within_group_benchmark


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--paths", type=Path, default=None, help="paths file (default config/paths.yaml)")
    parser.add_argument("--analysis", type=Path, default=None, help="analysis file (default config/analysis.yaml)")
    args = parser.parse_args()

    paths = config.load_paths(args.paths)
    settings = config.load_analysis_config(args.analysis)["symptoms"]
    output = paths["results"] / "symptoms"
    output.mkdir(parents=True, exist_ok=True)

    table = pd.read_parquet(paths["tables"]["ds003474_trials"])
    benchmark = benchmark_models(table, settings)
    within = within_group_benchmark(table, settings)
    x = benchmark["targets"].query("model_id == 'M1'").iloc[0]
    y = within.iloc[0]
    np.testing.assert_allclose([y.estimate, y.cr1_se, y.t, y.p],
                               [x.estimate * y.sd_ratio, x.cr1_se * y.sd_ratio, x.t, x.p],
                               rtol=0, atol=1e-12)
    within.to_csv(output / "benchmark_within_group.csv", index=False)
    for name, frame in benchmark.items():
        frame.to_csv(output / f"benchmark_{name}.csv", index=False)
    context = context_models(table, settings)
    for name, frame in context.items():
        frame.to_csv(output / f"context_{name}.csv", index=False)
    print(f"Wrote benchmark and {len(context['models'])} context coefficients, {len(context['wild_bootstrap'])} wild-cluster tests to {output}")


if __name__ == "__main__":
    main()
