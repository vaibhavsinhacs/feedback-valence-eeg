"""Single-trial FCz theta of the retained ds004532 feedback epochs in measurement-eligible sessions.

Reads the eligibility tables of workflow/tables/14_ds004532_eligibility.py (<derived>/ds004532/eligibility/
sessions.csv and valence_register.csv), the session epochs written by workflow/tables/13_ds004532_eeg_qc.py
(<epochs>/ds004532), and ``timefreq`` (grid, external_fcz_theta) and ``preprocessing.ds004532`` of config/analysis.yaml.
Theta: Morlet power at the grid frequencies in the theta band, dB relative to the baseline power pooled over the
session's retained epochs (per frequency), averaged over frequencies and the window; z within session (ddof 1).
Writes
  <derived>/ds004532/fcz_theta_trials.csv   keys, feedback_onset_s, theta (dB) and its within-session z
  tables.ds004532_retained_trials           keys, feedback_onset_s, feedback_marker, feedback_valence
(keys: analysis_role, participant_id, session_id, pooled_event_index; rows sorted by the keys)

Usage: python workflow/tables/15_ds004532_fcz_theta.py [--paths config/paths.yaml] [--workers N]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from fbeeg.parallel import ordered_map
from fbeeg import config
from fbeeg.external_trials import SESSION_KEYS, as_bool
from fbeeg.time_frequency import frequency_grid, pooled_band_db

KEYS = [*SESSION_KEYS, "pooled_event_index"]
THETA = "fcz_theta_4_8Hz_200_400ms_pooled_baseline_db"


def session_theta(task: tuple) -> pd.DataFrame:
    import mne

    trials, epoch_file, theta, grid = task
    epochs = mne.read_epochs(epoch_file, preload=True, verbose="ERROR")
    positions = pd.Index(epochs.metadata["pooled_event_index"].astype(int)).get_indexer(trials["pooled_event_index"].astype(int))
    if (positions < 0).any():
        raise ValueError(f"{epoch_file}: retained trials without an epoch")
    selected = epochs[positions]
    data = selected.get_data(picks=[theta["channel"]], copy=True)
    frequencies, cycles = frequency_grid({**grid, "band_hz": theta["band_hz"]})
    values = pooled_band_db(data, selected.times.astype(float), float(selected.info["sfreq"]), frequencies, cycles,
                            tuple(theta["baseline_s"]), tuple(theta["window_s"]))
    sd = np.std(values, ddof=1)
    if not np.isfinite(values).all() or not sd > 0:
        raise ValueError(f"{epoch_file}: theta not finite or constant")
    out = trials[[*KEYS, "feedback_onset_s"]].reset_index(drop=True).copy()
    out[THETA] = values
    out[f"{THETA}_within_session_z"] = (values - np.mean(values)) / sd
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--paths", type=Path, default=None, help="paths file (default config/paths.yaml)")
    parser.add_argument("--analysis", type=Path, default=None, help="analysis file (default config/analysis.yaml)")
    parser.add_argument("--workers", type=int, default=1, help="sessions processed in parallel")
    args = parser.parse_args()

    paths = config.load_paths(args.paths)
    analysis = config.load_analysis_config(args.analysis)
    timefreq, preprocessing = analysis["timefreq"], analysis["preprocessing"]["ds004532"]
    level = f"measurement_eligible_{int(preprocessing['eligibility']['measurement_min'])}_per_valence"
    derived = Path(paths["derived"]) / "ds004532"
    sessions = pd.read_csv(derived / "eligibility" / "sessions.csv", keep_default_na=False)
    register = pd.read_csv(derived / "eligibility" / "valence_register.csv", keep_default_na=False)
    eligible = sessions.loc[as_bool(sessions[level]), SESSION_KEYS].sort_values(SESSION_KEYS)
    trials = register[as_bool(register["retained"])].merge(eligible, on=SESSION_KEYS, how="inner").sort_values(KEYS).reset_index(drop=True)
    epoch_dir = Path(paths["epochs"]) / "ds004532"

    tasks = []
    for keys, frame in trials.groupby(SESSION_KEYS, sort=True):
        epoch_file = epoch_dir / f"{keys[1]}_{keys[2]}{preprocessing['epoch_file_suffix']}"
        tasks.append((frame, epoch_file, timefreq["external_fcz_theta"], timefreq["grid"]))
    frames = ordered_map(session_theta, tasks, args.workers)

    features = pd.concat(frames, ignore_index=True).sort_values(KEYS).reset_index(drop=True)
    features.to_csv(derived / "fcz_theta_trials.csv", index=False)
    labels = trials[[*KEYS, "feedback_onset_s", "feedback_marker", "feedback_valence"]]
    target = Path(paths["tables"]["ds004532_retained_trials"])
    target.parent.mkdir(parents=True, exist_ok=True)
    labels.to_csv(target, index=False)
    print(f"FCz theta for {len(features)} trials of {len(tasks)} sessions -> {derived / 'fcz_theta_trials.csv'}; labels -> {target}")


if __name__ == "__main__":
    main()
