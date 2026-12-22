"""Post hoc sensitivities to heavy-tailed MAE in workflow 22, with the same participant resamples."""
import argparse
from pathlib import Path

import pandas as pd

from fbeeg import config, diagnostic_prediction as dp


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", type=Path)
    parser.add_argument("--analysis", type=Path)
    args = parser.parse_args()
    spec = config.load_analysis_config(args.analysis)["diagnostic_prediction"]
    root = config.load_paths(args.paths)["results"]
    source = root / "exact_design_diagnostics"
    designs = pd.read_csv(source / "designs.csv", float_precision="round_trip")
    results = dp.evaluate(designs, spec, sensitivity=True)
    primary = pd.read_csv(source / "bootstrap.csv", float_precision="round_trip")
    pd.testing.assert_frame_equal(results["bootstrap"][primary.columns], primary, check_exact=True)
    results["diagnostics"] = dp.error_diagnostics(results["predictions"], spec)
    out = root / "exact_design_error_sensitivity"
    out.mkdir(exist_ok=True)
    for key, frame in results.items():
        frame.to_csv(out / f"{key}.csv", index=False)


if __name__ == "__main__":
    main()
