"""Controlled simulation of residual PE fidelity and coefficient attribution.

Reads the ``fidelity`` section of config/analysis.yaml (no data input) and writes
<results>/fidelity/{residual_fidelity_grid, residual_fidelity_boundaries,
residual_fidelity_mapping}.csv and residual_fidelity_verification.json.

Usage: python workflow/05_residual_fidelity.py [--paths config/paths.yaml]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from fbeeg import config
from fbeeg.fidelity import run_residual_fidelity


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--paths", type=Path, default=None, help="paths file (default config/paths.yaml)")
    parser.add_argument("--analysis", type=Path, default=None, help="analysis file (default config/analysis.yaml)")
    args = parser.parse_args()

    paths = config.load_paths(args.paths)
    analysis = config.load_analysis_config(args.analysis)
    output = paths["results"] / "fidelity"
    output.mkdir(parents=True, exist_ok=True)

    result = run_residual_fidelity(analysis["fidelity"])
    for name in ("grid", "boundaries", "mapping"):
        result[name].to_csv(output / f"residual_fidelity_{name}.csv", index=False)
    (output / "residual_fidelity_verification.json").write_text(json.dumps(result["verification"], indent=2) + "\n")
    print(f"Wrote {len(result['grid'])} grid cells to {output}")


if __name__ == "__main__":
    main()
