"""EEG epochs around feedback onsets of ds003474, with channel, epoch and ICA quality tables.

Reads the learning-phase trials (``tables.ds003474_training_trials``; its Parquet copy when present),
one EEGLAB recording per participant under <datasets.ds003474>/<participant>/eeg/ and the
``preprocessing.ds003474`` section of config/analysis.yaml. Writes
  <epochs>/ds003474/<participant><epoch_file_suffix>     preprocessed epochs (MNE, single precision)
  <derived>/ds003474/preprocessing/recordings.csv          one row per participant (counts, bad channels, flags)
  <derived>/ds003474/preprocessing/channels.csv            bad-channel metrics, one row per participant and scalp channel
  <derived>/ds003474/preprocessing/epochs.csv              one row per training trial (constructed, bad-epoch metrics, retained)
  <derived>/ds003474/preprocessing/ocular_components.csv   ICA components detected per EOG channel and removed
The ICA solution, and through it the stored epochs, depends in the last bits on the linear-algebra library and
its thread count; the quality tables and decisions do not.

Usage: python workflow/tables/07_ds003474_feedback_epochs.py [--paths config/paths.yaml] [--workers N] [--participants sub-001 ...]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from fbeeg.parallel import ordered_map
from fbeeg import config
from fbeeg.eeg_preprocessing import preprocess_participant


def read_typed(path: Path) -> pd.DataFrame:
    parquet = path.with_suffix(".parquet")
    if path.suffix == ".parquet" or parquet.exists():
        return pd.read_parquet(parquet if parquet.exists() else path)
    return pd.read_csv(path)


def recording_file(root: Path, participant: str) -> Path:
    matches = sorted((root / participant / "eeg").glob("*_eeg.set"))
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected one *_eeg.set for {participant}, found {len(matches)}")
    return matches[0]


def process(task: tuple) -> dict:
    participant, root, trials, settings, epoch_dir = task
    set_file = recording_file(root, participant)
    result = preprocess_participant(set_file, trials, settings)
    target = epoch_dir / f"{participant}{settings['epoch_file_suffix']}"
    result["epochs"].save(target, overwrite=True, verbose="ERROR")
    summary = {"participant_id": participant, "recording_file": str(set_file.relative_to(root)), "sha256": config.sha256_file(set_file),
               **{k: v for k, v in result["summary"].items() if k != "participant_id"}, "epoch_file": target.name}
    return {"summary": summary, "channels": result["channels"], "epochs": result["epochs_table"], "components": result["components"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--paths", type=Path, default=None, help="paths file (default config/paths.yaml)")
    parser.add_argument("--analysis", type=Path, default=None, help="analysis file (default config/analysis.yaml)")
    parser.add_argument("--workers", type=int, default=1, help="participants processed in parallel")
    parser.add_argument("--participants", nargs="*", default=None, help="subset of participants (default all)")
    args = parser.parse_args()

    paths = config.load_paths(args.paths)
    settings = config.load_analysis_config(args.analysis)["preprocessing"]["ds003474"]
    root = Path(paths["datasets"]["ds003474"])
    trials = read_typed(Path(paths["tables"]["ds003474_training_trials"]))
    if trials.duplicated(["participant_id", "trial_number_phase"]).any():
        raise ValueError("Duplicate participant and trial keys in the training trials.")
    participants = sorted(trials["participant_id"].astype(str).unique())
    if args.participants:
        participants = [p for p in participants if p in set(args.participants)]
    epoch_dir = Path(paths["epochs"]) / "ds003474"
    epoch_dir.mkdir(parents=True, exist_ok=True)
    output = Path(paths["derived"]) / "ds003474" / "preprocessing"
    output.mkdir(parents=True, exist_ok=True)

    by_participant = {p: frame for p, frame in trials.groupby(trials["participant_id"].astype(str), sort=True)}
    tasks = [(p, root, by_participant[p], settings, epoch_dir) for p in participants]
    results = ordered_map(process, tasks, args.workers)

    pd.DataFrame([r["summary"] for r in results]).to_csv(output / "recordings.csv", index=False)
    for name, file in (("channels", "channels.csv"), ("epochs", "epochs.csv"), ("components", "ocular_components.csv")):
        pd.concat([r[name] for r in results], ignore_index=True).to_csv(output / file, index=False)
    retained = sum(int(r["summary"]["n_epochs_retained"]) for r in results)
    print(f"Preprocessed {len(results)} participants; {retained} epochs retained; epochs in {epoch_dir}; tables in {output}")


if __name__ == "__main__":
    main()
