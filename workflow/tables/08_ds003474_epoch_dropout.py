"""Signal-dropout screen of the preprocessed ds003474 epochs.

Reads the epoch files written by workflow/tables/07 (<epochs>/ds003474/) and the ``preprocessing.ds003474``
section of config/analysis.yaml (``dropout``). Writes
  <derived>/ds003474/preprocessing/epoch_dropout.csv           one row per preprocessed epoch (window medians, decisions, retained)
  <derived>/ds003474/preprocessing/epoch_dropout_summary.csv   one row per participant
The epoch files are not rewritten: later steps read them and skip the epochs whose ``retained`` is false
(``fbeeg.eeg_preprocessing.read_retained_epochs``).

Usage: python workflow/tables/08_ds003474_epoch_dropout.py [--paths config/paths.yaml] [--workers N]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from fbeeg.parallel import ordered_map
from fbeeg import config
from fbeeg.eeg_preprocessing import scalp_channels, window_dropout


def screen(task: tuple) -> pd.DataFrame:
    path, settings = task
    import mne

    epochs = mne.read_epochs(path, preload=True, verbose="ERROR")
    channels = scalp_channels(epochs, settings["reference_channels"])
    window = settings["dropout"]
    table = window_dropout(epochs.get_data(picks=channels, copy=True) * 1e6, epochs.times, window["baseline_s"], window["measurement_s"],
                           float(window["threshold_uv"]))
    keys = epochs.metadata.reset_index(drop=True)[["participant_id", "trial_number_phase"]]
    return pd.concat([keys, table], axis=1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--paths", type=Path, default=None, help="paths file (default config/paths.yaml)")
    parser.add_argument("--analysis", type=Path, default=None, help="analysis file (default config/analysis.yaml)")
    parser.add_argument("--workers", type=int, default=1, help="participants processed in parallel")
    args = parser.parse_args()

    paths = config.load_paths(args.paths)
    settings = config.load_analysis_config(args.analysis)["preprocessing"]["ds003474"]
    files = sorted((Path(paths["epochs"]) / "ds003474").glob(f"*{settings['epoch_file_suffix']}"))
    if not files:
        raise FileNotFoundError("No epoch files; run workflow/tables/07 first.")
    tasks = [(f, settings) for f in files]
    parts = ordered_map(screen, tasks, args.workers)
    table = pd.concat(parts, ignore_index=True)
    output = Path(paths["derived"]) / "ds003474" / "preprocessing"
    output.mkdir(parents=True, exist_ok=True)
    table.to_csv(output / "epoch_dropout.csv", index=False)
    summary = table.groupby("participant_id", sort=True).agg(
        n_input_epochs=("retained", "size"), n_dropout_by_baseline=("dropout_by_baseline", "sum"), n_dropout_by_roi=("dropout_by_roi", "sum"),
        n_dropout_union=("dropout_union", "sum"), n_retained_epochs=("retained", "sum")).reset_index()
    dropped = table.loc[table["dropout_union"]].groupby("participant_id")["trial_number_phase"].agg(lambda s: ";".join(str(int(v)) for v in sorted(s)))
    summary["dropped_trial_numbers"] = summary["participant_id"].map(dropped).fillna("")
    summary.to_csv(output / "epoch_dropout_summary.csv", index=False)
    print(f"Screened {len(table)} epochs of {len(files)} participants; {int(table['dropout_union'].sum())} dropped; {int(table['retained'].sum())} retained")


if __name__ == "__main__":
    main()
