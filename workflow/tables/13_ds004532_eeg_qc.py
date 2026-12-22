"""EEG preprocessing and epoch quality control of ds004532: bad channels, feedback epochs, epoch rejection.

Reads the event-valid sessions (``tables.ds004532_event_sessions``), each session's EEGLAB recording and events file
under <datasets.ds004532>, and the ``preprocessing.ds004532`` section of config/analysis.yaml. Writes
  <epochs>/ds004532/<participant>_<session><epoch_file_suffix>   EEG and EOG feedback epochs (double precision, volts,
                                                                  read back exactly)
  <derived>/ds004532/preprocessing/recordings.csv                one row per session: channels, bad channels, epoch counts
  <derived>/ds004532/preprocessing/channels.csv                  bad-channel statistics per session and EEG channel
  <derived>/ds004532/preprocessing/epoch_register.csv            one row per feedback epoch: peak-to-peak, rejection flags

Usage: python workflow/tables/13_ds004532_eeg_qc.py [--paths config/paths.yaml] [--workers N]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from fbeeg.parallel import ordered_map
from fbeeg import config
from fbeeg.external_preprocessing import preprocess_recording

KEYS = ["analysis_role", "participant_id", "session_id"]


def session_file(root: Path, participant: str, session: str, pattern: str) -> Path:
    matches = sorted((root / participant / session / "eeg").glob(pattern))
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected one {pattern} for {participant} {session}, found {len(matches)}")
    return matches[0]


def process(task: tuple) -> dict:
    keys, root, settings, epoch_dir = task
    role, participant, session = keys
    set_file = session_file(root, participant, session, "*_eeg.set")
    events_file = session_file(root, participant, session, "*_events.tsv")
    result = preprocess_recording(set_file, events_file, settings)
    base = dict(zip(KEYS, keys))
    epoch_file = ""
    if result["epochs"] is not None:
        epoch_file = f"{participant}_{session}{settings['epoch_file_suffix']}"
        # FIF stores channel calibration factors in single precision and rescales the data by them on reading; with a
        # factor of 1 the double-precision values (volts) are read back exactly
        for channel in result["epochs"].info["chs"]:
            channel["cal"] = 1.0
        result["epochs"].save(epoch_dir / epoch_file, fmt="double", overwrite=True, verbose="ERROR")
    summary = {**base, "recording_file": str(set_file.relative_to(root)), "sha256": config.sha256_file(set_file),
               **result["summary"], "epoch_file": epoch_file}
    channels = result["channels"].assign(**base)[[*KEYS, *result["channels"].columns]]
    register = None if result["register"] is None else result["register"].assign(**base)[[*KEYS, *result["register"].columns]]
    return {"summary": summary, "channels": channels, "register": register}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--paths", type=Path, default=None, help="paths file (default config/paths.yaml)")
    parser.add_argument("--analysis", type=Path, default=None, help="analysis file (default config/analysis.yaml)")
    parser.add_argument("--workers", type=int, default=1, help="sessions processed in parallel")
    args = parser.parse_args()

    paths = config.load_paths(args.paths)
    settings = config.load_analysis_config(args.analysis)["preprocessing"]["ds004532"]
    root = Path(paths["datasets"]["ds004532"])
    sessions = pd.read_csv(paths["tables"]["ds004532_event_sessions"], dtype=str, keep_default_na=False)
    if sessions.duplicated(KEYS).any():
        raise ValueError("Duplicate sessions.")
    epoch_dir = Path(paths["epochs"]) / "ds004532"
    epoch_dir.mkdir(parents=True, exist_ok=True)
    output = Path(paths["derived"]) / "ds004532" / "preprocessing"
    output.mkdir(parents=True, exist_ok=True)

    tasks = [(tuple(row), root, settings, epoch_dir) for row in sessions[KEYS].itertuples(index=False)]
    results = ordered_map(process, tasks, args.workers)

    summary = pd.DataFrame([r["summary"] for r in results])
    summary.to_csv(output / "recordings.csv", index=False)
    pd.concat([r["channels"] for r in results], ignore_index=True).to_csv(output / "channels.csv", index=False)
    register = pd.concat([r["register"] for r in results if r["register"] is not None], ignore_index=True)
    register.to_csv(output / "epoch_register.csv", index=False)
    print(f"Preprocessed {len(results)} sessions ({int(summary['technical_included'].sum())} included); {len(register)} epochs, "
          f"{int(register['retained'].sum())} retained; epochs in {epoch_dir}; tables in {output}")


if __name__ == "__main__":
    main()
