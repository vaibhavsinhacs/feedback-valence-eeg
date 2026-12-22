"""Single-trial FCz theta of ds003474 (pooled-baseline dB, within-trial-baseline dB, unbaselined dB).

Reads the epoch files of workflow/tables/07 (<epochs>/ds003474/), the dropout table of workflow/tables/08
(<derived>/ds003474/preprocessing/epoch_dropout.csv; dropped epochs are skipped) and the ``timefreq`` section of
config/analysis.yaml. Writes
  tables.ds003474_fcz_theta                                   one row per retained epoch (trial keys, feedback, quality flags, theta)
  <derived>/ds003474/preprocessing/fcz_theta_participants.csv  one row per participant (counts, baseline power range, theta summary)
  <derived>/ds003474/preprocessing/fcz_theta_baseline.csv      pooled baseline power per participant and frequency

Usage: python workflow/tables/09_ds003474_fcz_theta.py [--paths config/paths.yaml] [--workers N]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from fbeeg.parallel import ordered_map
from fbeeg import config
from fbeeg.eeg_preprocessing import read_retained_epochs
from fbeeg.time_frequency import baseline_db_measures, frequency_grid, morlet_power

TRIAL_COLUMNS = ["participant_id", "trial_number_phase", "feedback_onset_sec", "feedback_valence", "reward", "feedback_negative", "event_sample",
                 "event_code", "fcz_interpolated", "n_bad_scalp_channels", "n_ica_components_removed"]


def participant_theta(task: tuple) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    path, dropout, settings = task
    theta = settings["fcz_theta"]
    frequencies, cycles = frequency_grid({**settings["grid"], "band_hz": theta["band_hz"]})
    epochs = read_retained_epochs(path, dropout)
    channel = epochs.copy().pick([theta["channel"]])
    power = morlet_power(channel.get_data(copy=True), channel.info["sfreq"], frequencies, cycles)
    measures = baseline_db_measures(power, channel.times.astype(float), theta["baseline_s"], theta["window_s"])
    metadata = epochs.metadata.reset_index(drop=True)
    participant = str(metadata["participant_id"].iloc[0])
    rows = metadata[TRIAL_COLUMNS].copy()
    rows["theta_channel"] = theta["channel"]
    rows["theta_frequency_count"] = len(frequencies)
    rows["theta_frequency_min_hz"] = float(frequencies[0])
    rows["theta_frequency_max_hz"] = float(frequencies[-1])
    rows["theta_roi_start_s"], rows["theta_roi_end_s"] = (float(v) for v in theta["window_s"])
    rows["theta_baseline_start_s"], rows["theta_baseline_end_s"] = (float(v) for v in theta["baseline_s"])
    rows["fcz_theta_pooled_db"] = measures["primary"]
    rows["fcz_theta_trial_baseline_db"] = measures["within_trial"]
    rows["fcz_theta_log_power_db"] = measures["unbaselined"]
    summary = {"participant_id": participant, "n_trials": len(epochs), "sampling_frequency_hz": float(epochs.info["sfreq"]),
               "n_baseline_samples": measures["n_baseline_samples"], "n_roi_samples": measures["n_window_samples"],
               "n_theta_frequencies": len(frequencies), "pooled_baseline_power_min": float(measures["pooled_baseline"].min()),
               "pooled_baseline_power_max": float(measures["pooled_baseline"].max()), "primary_theta_mean_db": float(np.mean(measures["primary"])),
               "primary_theta_std_db": float(np.std(measures["primary"], ddof=1)), "primary_theta_min_db": float(np.min(measures["primary"])),
               "primary_theta_max_db": float(np.max(measures["primary"])), "within_trial_theta_mean_db": float(np.mean(measures["within_trial"])),
               "unbaselined_log_theta_mean_db": float(np.mean(measures["unbaselined"])),
               "fcz_interpolated": bool(metadata["fcz_interpolated"].iloc[0])}
    baseline = pd.DataFrame({"participant_id": participant, "frequency_hz": frequencies, "cycles": cycles, "pooled_baseline_power": measures["pooled_baseline"],
                             "n_trials": len(epochs), "n_baseline_samples_per_trial": measures["n_baseline_samples"]})
    return rows, summary, baseline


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
    tasks = [(f, dropout[dropout["participant_id"].eq(f.name[: -len(suffix)])], analysis["timefreq"]) for f in files]
    results = ordered_map(participant_theta, tasks, args.workers)
    trials = pd.concat([r[0] for r in results], ignore_index=True)
    if len(trials) != int(dropout["retained"].sum()):
        raise RuntimeError("Theta rows do not match the retained epochs.")
    target = Path(paths["tables"]["ds003474_fcz_theta"])
    target.parent.mkdir(parents=True, exist_ok=True)
    trials.to_parquet(target, index=False, engine="pyarrow")
    pd.DataFrame([r[1] for r in results]).to_csv(preprocessing / "fcz_theta_participants.csv", index=False)
    pd.concat([r[2] for r in results], ignore_index=True).to_csv(preprocessing / "fcz_theta_baseline.csv", index=False)
    print(f"FCz theta for {len(trials)} trials of {len(results)} participants -> {target}")


if __name__ == "__main__":
    main()
