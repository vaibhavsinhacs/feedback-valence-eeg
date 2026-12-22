"""Compare diagnostics across procedures using each procedure's exact trial designs."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from fbeeg import config, diagnostic_prediction as dp


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", type=Path)
    parser.add_argument("--analysis", type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--prepared", action="store_true")
    args = parser.parse_args()
    analysis = config.load_analysis_config(args.analysis)
    spec = analysis["diagnostic_prediction"]
    root = config.load_paths(args.paths)["results"]
    out = root / "exact_design_diagnostics"
    out.mkdir(exist_ok=True, parents=True)
    if not args.prepared:
        parts = []
        for method in spec["procedures"]:
            folder = root / method
            data = dp.design_outcomes(pd.read_parquet(folder / "tables/analysis_trials.parquet"), analysis)
            previous = pd.read_csv(folder / "identifiability/recovery.csv")
            row = previous[(previous.noise_id == spec["noise"]) & (previous.mechanism == "signed_pe") &
                           (previous.estimator_id == "signed_pe_adjusted_for_valence")]
            np.testing.assert_allclose(data.recovery_check, row.recovery_median.item(), rtol=0, atol=1e-12)
            parts.append(data.assign(method=method))
            print(method, len(data), data.mae.median(), data.rate.median(), flush=True)
        pd.concat(parts, ignore_index=True).to_csv(out / "designs.csv", index=False)
    if not args.prepare_only:
        data = pd.read_csv(out / "designs.csv", float_precision="round_trip")
        for name, table in dp.evaluate(data, spec).items():
            table.to_csv(out / f"{name}.csv", index=False)


if __name__ == "__main__":
    main()
