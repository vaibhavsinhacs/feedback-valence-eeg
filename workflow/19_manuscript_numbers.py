"""Numbers file for the manuscript: every reported number as a LaTeX definition.

Reads the analysis outputs under <results> (workflows 01-18) and writes <results>/manuscript/numbers.csv
and numbers.tex (read in LaTeX with \\input; each number is \\fbnum{key}).

For the MAP comparison, run workflow 10 with --procedure map and a paths file
whose results directory is <results>/map.

Usage: python workflow/19_manuscript_numbers.py [--paths config/paths.yaml]
"""

from __future__ import annotations

import argparse
from math import sqrt
from pathlib import Path

import pandas as pd

from fbeeg import config
from fbeeg.manuscript_numbers import collect, latex_macros
from fbeeg.time_frequency import frequency_grid


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--paths", type=Path, default=None, help="paths file (default config/paths.yaml)")
    args = parser.parse_args()
    paths = config.load_paths(args.paths)
    results = paths["results"]
    frame = collect(results)
    events = paths.get("tables", {}).get("ds004532_event_sessions")
    census = events.with_name("recording_census.csv") if events else None
    if census and census.exists():
        recordings = pd.read_csv(census)
        n = recordings.loc[recordings.Study == "Study 2", "participant_id"].nunique()
        frame.loc[len(frame)] = ["study-two-participants", str(n), "count"]
    settings = config.load_analysis_config()
    timefreq = settings["timefreq"]
    _, theta_cycles = frequency_grid({**timefreq["grid"], "band_hz": timefreq["fcz_theta"]["band_hz"]})
    for bound, cycles in (("min", theta_cycles.min()), ("max", theta_cycles.max())):
        frame.loc[len(frame)] = [f"theta-cycles-{bound}", f"{cycles:.2f}", "cycles"]
    fit = settings["choice_fit"]["procedures"]["hierarchical"]
    cv = settings["models"]["cross_validation"]
    for key, count in (("fit-starts", fit["n_generated_starts"]), ("fit-intermediate", fit["n_intermediate_starts"]),
                       ("em-iterations", fit["em"]["max_iterations"]), ("null-draws", cv["calibrated_null"]["replicates"]),
                       ("heldout-bootstrap", cv["replicates"])):
        frame.loc[len(frame)] = [key, f"{count:,}", "count"]
    reps = cv["calibrated_null"]["replicates"]
    frame.loc[len(frame)] = ["null-mc-se", f"{50 / sqrt(reps):.2f}", "decimal"]
    output = results / "manuscript"
    output.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output / "numbers.csv", index=False)
    (output / "numbers.tex").write_text(latex_macros(frame))
    print(f"Wrote {len(frame)} numbers to {output}")


if __name__ == "__main__":
    main()
