"""Single-trial theta topography and frontocentral time-frequency features of the ds003474 elevated-BDI group.

Reads the participant table (``tables.ds003474_participants``; group ``datasets.ds003474.reliability_sample``), the
epoch files of workflow/tables/07 (<epochs>/ds003474/), the dropout table of workflow/tables/08 and the ``timefreq``
section of config/analysis.yaml (``grid``, ``topography_cluster``). Writes
  tables.ds003474_tf_features                               one row per retained epoch of the group
  <derived>/ds003474/preprocessing/tf_feature_participants.csv  one row per participant (channels, cycles capped)

Usage: python workflow/tables/11_ds003474_tf_features.py [--paths config/paths.yaml] [--workers N]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from fbeeg.parallel import ordered_map
from fbeeg import config
from fbeeg.eeg_preprocessing import read_retained_epochs
from fbeeg.time_frequency import capped_cycles, frequency_grid, topography_and_cluster_features

TRIAL_COLUMNS = ["participant_id", "trial_number_phase", "feedback_valence", "feedback_negative", "event_sample", "trial_id"]


def read_typed(path: Path) -> pd.DataFrame:
    parquet = path.with_suffix(".parquet")
    return pd.read_parquet(parquet) if parquet.exists() else (pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path))


def participant_features(task: tuple) -> tuple[pd.DataFrame, dict, list[str]]:
    import mne

    path, dropout, timefreq = task
    settings = timefreq["topography_cluster"]
    epochs = read_retained_epochs(path, dropout)
    channels = [epochs.ch_names[i] for i in mne.pick_types(epochs.info, eeg=True, eog=False, stim=False, exclude=[])]
    data = epochs.get_data(picks=channels, copy=True)
    features = topography_and_cluster_features(data, channels, epochs.times.astype(float), epochs.info["sfreq"], timefreq["grid"], settings)
    rows = pd.concat([epochs.metadata.reset_index(drop=True)[TRIAL_COLUMNS], pd.DataFrame(features)], axis=1)
    frequencies, cycles = frequency_grid({**timefreq["grid"], "band_hz": [0.0, float(settings["max_hz"])]})
    capped = capped_cycles(frequencies, cycles, data.shape[-1], epochs.info["sfreq"], float(settings["cycle_safety_factor"]))
    summary = {"participant_id": str(rows["participant_id"].iloc[0]), "epochs": len(rows), "channels": len(channels),
               "frontocentral_channels": ",".join(c for c in settings["cluster_channels"] if c in channels),
               "tf_frequency_count": len(frequencies), "tf_decimation": int(settings["decimation"]),
               "tf_requested_min_cycles": float(cycles.min()), "tf_effective_min_cycles": float(capped.min()),
               "tf_cycles_capped_count": int(np.sum(capped < cycles))}
    return rows, summary, channels


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--paths", type=Path, default=None, help="paths file (default config/paths.yaml)")
    parser.add_argument("--analysis", type=Path, default=None, help="analysis file (default config/analysis.yaml)")
    parser.add_argument("--workers", type=int, default=1, help="participants processed in parallel")
    args = parser.parse_args()

    paths = config.load_paths(args.paths)
    analysis = config.load_analysis_config(args.analysis)
    sample = analysis["datasets"]["ds003474"]["reliability_sample"]
    participants = read_typed(Path(paths["tables"]["ds003474_participants"]))
    scores = pd.to_numeric(participants[sample["score_column"]], errors="coerce")
    group = sorted(participants.loc[scores >= float(sample["minimum_score"]), "participant_id"].astype(str))
    suffix = analysis["preprocessing"]["ds003474"]["epoch_file_suffix"]
    preprocessing = Path(paths["derived"]) / "ds003474" / "preprocessing"
    dropout = pd.read_csv(preprocessing / "epoch_dropout.csv")
    epoch_dir = Path(paths["epochs"]) / "ds003474"
    tasks = [(epoch_dir / f"{p}{suffix}", dropout[dropout["participant_id"].eq(p)], analysis["timefreq"]) for p in group]
    results = ordered_map(participant_features, tasks, args.workers)
    if len({tuple(r[2]) for r in results}) != 1:
        raise RuntimeError("EEG channel order differs between participants.")
    features = pd.concat([r[0] for r in results], ignore_index=True)
    target = Path(paths["tables"]["ds003474_tf_features"])
    target.parent.mkdir(parents=True, exist_ok=True)
    features.to_parquet(target, index=False, engine="pyarrow")
    pd.DataFrame([r[1] for r in results]).to_csv(preprocessing / "tf_feature_participants.csv", index=False)
    print(f"Time-frequency features for {len(features)} trials of {len(results)} participants ({features.shape[1]} columns) -> {target}")


if __name__ == "__main__":
    main()
