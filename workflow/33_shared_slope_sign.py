"""Shared-slope mixture with reinforcing and cancelling signs on the hierarchical primary design.

For each sign s in ``identifiability.shared_slope_signs`` the mixed generator uses weights
(w_v, s * w_pe): valence and signed PE share one participant slope b, with PE slope s * b. Each sign
is simulated at the three benchmark noise levels (the workflow 03 stream) and under both REML
calibrations (the workflow 27 stream), in the same mechanism order, so s = +1 reproduces the mixed
rows of workflows 03 and 27. Recovery is the correlation of each estimate with its own predictor's
generating slope (b for valence, s * b for PE). Writes identifiability/shared_slope_sign.csv.
"""
import argparse
import copy
from pathlib import Path

import numpy as np
import pandas as pd

from fbeeg import calibration as cal, config, identifiability as sim

PE_ESTIMATORS = {"signed_pe_only", "signed_pe_adjusted_for_valence"}


def own_slope(rows: pd.DataFrame, sign: int) -> pd.DataFrame:
    """Express PE recovery against the PE generating slope s * b: r(s b, x) = s r(b, x) in every replicate."""
    rows = rows.copy()
    if sign < 0:
        pe = rows["estimator_id"].isin(PE_ESTIMATORS)
        for stem in ("recovery", "spearman_recovery"):
            rows.loc[pe, [f"{stem}_mean", f"{stem}_median"]] *= -1
            lower, upper = rows.loc[pe, f"{stem}_q025"].copy(), rows.loc[pe, f"{stem}_q975"].copy()
            rows.loc[pe, f"{stem}_q025"], rows.loc[pe, f"{stem}_q975"] = -upper, -lower
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", type=Path)
    parser.add_argument("--paths", type=Path)
    args = parser.parse_args()
    paths = config.load_paths(args.paths)
    analysis = config.load_analysis_config(args.analysis)
    root = paths["results"]
    fits = pd.read_csv(root / "calibration/estimates.csv", index_col="cohort").to_dict(orient="index")
    trials = pd.read_parquet(root / "hierarchical/tables/analysis_trials.parquet")
    out = []
    for sign in analysis["identifiability"]["shared_slope_signs"]:
        settings = copy.deepcopy(analysis["identifiability"])
        settings["mixed_weights"] = [settings["mixed_weights"][0], sign * settings["mixed_weights"][1]]
        design, _, rng = sim.prepare_exact_design(trials, analysis["datasets"]["ds003474"]["symptom_sample"],
                                                  analysis["geometry"], settings)
        for level in [*settings["noise_levels"], *fits]:
            if level in fits:
                cfg, sd = cal.calibrated_settings(settings, fits[level], design["symptom"]), fits[level]["residual_sd"]
                stream = np.random.default_rng([settings["calibration"]["seed"], 0])
            else:
                cfg, sd, stream = settings, settings["noise_levels"][level], rng
            for generator in settings["mechanisms"]:
                batch = sim.simulate_exact_design(design, generator, sd, cfg["replicates"], stream, cfg)
                if generator != "mixed_valence_signed_pe":
                    continue
                selection = {k: v for k, v in batch["selection"].items() if k.startswith("selection_rate")}
                rows = own_slope(pd.DataFrame(batch["rows"]), sign)
                out.append(rows.assign(sign=sign, level=level, **selection))
    folder = root / "identifiability"
    folder.mkdir(exist_ok=True)
    pd.concat(out, ignore_index=True).to_csv(folder / "shared_slope_sign.csv", index=False)
    print(f"Wrote {folder / 'shared_slope_sign.csv'}")


if __name__ == "__main__":
    main()
