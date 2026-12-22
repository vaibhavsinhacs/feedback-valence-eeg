"""Re-estimate the FCz theta contrast with EOG adjustment and trimming after workflows 01 and 21."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from fbeeg import config, eog


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", type=Path)
    parser.add_argument("--analysis", type=Path)
    args = parser.parse_args()
    paths = config.load_paths(args.paths)
    spec = config.load_analysis_config(args.analysis)["external"]
    root = paths["results"]
    results = eog.theta_sensitivity(pd.read_csv(paths["tables"]["ds004532_trials"]),
                                    pd.read_csv(root / "eog/amplitudes.csv"), spec)
    full = results.loc[results.analysis == "full"].set_index("analysis_role").sort_index()
    check = pd.read_csv(root / "reliability/ds004532_fixed_effects.csv").set_index("analysis_role").sort_index()
    cols = ["estimate", "se", "n_trials", "n_sessions"]
    pd.testing.assert_frame_equal(full[cols], check[cols], rtol=0, atol=1e-12)
    np.testing.assert_allclose(results.estimate_minus_within, 0, atol=1e-12)
    results.to_csv(root / "eog/theta_sensitivity.csv", index=False)


if __name__ == "__main__":
    main()
