"""Single-trial FCz P3-minus-N2, RewP and delta power of ds003474.

Reads the epoch files of workflow/tables/07 (<epochs>/ds003474/), the dropout table of workflow/tables/08
(<derived>/ds003474/preprocessing/epoch_dropout.csv; dropped epochs are skipped) and the ``erp`` and ``timefreq``
sections of config/analysis.yaml. Writes
  tables.ds003474_erp_features                                 one row per retained epoch: raw features and within-participant z
  <derived>/ds003474/preprocessing/erp_delta_participants.csv  one row per participant (epochs, feature SDs)

Usage: python workflow/tables/10_ds003474_erp_delta_features.py [--paths config/paths.yaml] [--workers N]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from fbeeg.parallel import ordered_map
from fbeeg import config
from fbeeg.eeg_preprocessing import read_retained_epochs
from fbeeg.feedback_erp import erp_amplitudes, within_participant_z
from fbeeg.time_frequency import baseline_db_measures, frequency_grid, morlet_power

TRIAL_COLUMNS = ["participant_id", "trial_number_phase", "feedback_onset_sec", "feedback_valence", "feedback_negative", "event_sample", "event_code",
                 "canonical_event_index", "trial_id"]
FEATURES = {"frn_p3_n2_raw_uV": "frn_p3_n2_within_participant_z", "rewp_raw_uV": "rewp_within_participant_z",
            "delta_pooled_baseline_db": "delta_within_participant_z"}


def participant_features(task: tuple) -> tuple[pd.DataFrame, dict]:
    path, dropout, erp, timefreq = task
    epochs = read_retained_epochs(path, dropout)
    channel = epochs.copy().pick([erp["channel"]])
    rows = epochs.metadata.reset_index(drop=True)[TRIAL_COLUMNS].copy()
    for name, values in erp_amplitudes(channel, erp).items():
        rows[name] = values
    delta = timefreq["fcz_delta"]
    frequencies, cycles = frequency_grid({**timefreq["grid"], "band_hz": delta["band_hz"]})
    power = morlet_power(epochs.copy().pick([delta["channel"]]).get_data(copy=True), epochs.info["sfreq"], frequencies, cycles)
    rows["delta_pooled_baseline_db"] = baseline_db_measures(power, epochs.times.astype(float), delta["baseline_s"], delta["window_s"])["primary"]
    rows["delta_frequency_count"] = len(frequencies)
    rows["delta_frequency_min_hz"] = float(frequencies[0])
    rows["delta_frequency_max_hz"] = float(frequencies[-1])
    for name in FEATURES:
        if not np.isfinite(rows[name]).all() or float(np.std(rows[name], ddof=1)) <= 0:
            raise ValueError(f"{path.name}: {name} is not finite or has no variance")
    summary = {"participant_id": str(rows["participant_id"].iloc[0]), "epochs": len(rows), "sampling_frequency_hz": float(epochs.info["sfreq"]),
               "frn_p3_n2_sd": float(np.std(rows["frn_p3_n2_raw_uV"], ddof=1)), "rewp_sd": float(np.std(rows["rewp_raw_uV"], ddof=1)),
               "delta_sd": float(np.std(rows["delta_pooled_baseline_db"], ddof=1))}
    return rows, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--paths", type=Path, default=None, help="paths file (default config/paths.yaml)")
    parser.add_argument("--analysis", type=Path, default=None, help="analysis file (default config/analysis.yaml)")
    parser.add_argument("--workers", type=int, default=1, help="participants processed in parallel")
    args = parser.parse_args()

    paths = config.load_paths(args.paths)
    analysis = config.load_analysis_config(args.analysis)
    suffix = analysis["preprocessing"]["ds003474"]["epoch_file_suffix"]
    preprocessing = Path(paths["derived"]) / "ds003474" / "preprocessing"
    dropout = pd.read_csv(preprocessing / "epoch_dropout.csv")
    files = sorted((Path(paths["epochs"]) / "ds003474").glob(f"*{suffix}"))
    tasks = [(f, dropout[dropout["participant_id"].eq(f.name[: -len(suffix)])], analysis["erp"], analysis["timefreq"]) for f in files]
    results = ordered_map(participant_features, tasks, args.workers)
    features = pd.concat([r[0] for r in results], ignore_index=True)
    for source, output in FEATURES.items():
        features = within_participant_z(features, source, output)
    target = Path(paths["tables"]["ds003474_erp_features"])
    target.parent.mkdir(parents=True, exist_ok=True)
    features.to_parquet(target, index=False, engine="pyarrow")
    pd.DataFrame([r[1] for r in results]).to_csv(preprocessing / "erp_delta_participants.csv", index=False)
    print(f"ERP and delta features for {len(features)} trials of {len(results)} participants -> {target}")


if __name__ == "__main__":
    main()
