"""Joint-model summary table of ds004532 (valence and PE slopes, partial R^2, held-out difference).

Reads <results>/models/{coefficients, partial_r2, heldout_folds}.csv (workflow 08) and the ``models``
section of config/analysis.yaml. Writes <results>/tables/external_model_table.csv and
external_model_table.tex (a LaTeX tabular fragment with its note).

--comparisons   add the combined note; needs workflow 08 models/ outputs under <results>,
                map, other_visit/hierarchical and other_visit/map

Usage: python workflow/18_external_model_table.py [--paths config/paths.yaml] [--label TEXT]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from fbeeg import config
from fbeeg.population_models import heldout_total_intervals, joint_model_table

COHORTS = {"primary_study1_untreated": "Study~1", "confirmation_study2_placebo": "Study~2",
           "study2_second_session": "Study~2 (other)"}
MODELS = {"one_rate": "One-rate", "dual_rate": "Dual-rate"}
NOTE = (r"\textit{Note.} Coefficients are from joint participant-session fixed-effects models with CR1 SEs "
        r"(parentheses) and $t(G-1)$ p-values; the PE coefficient test is the test of PE signal beyond valence. "
        r"$R^2_{\mathrm{PE}\mid V}$ and $R^2_{V\mid\mathrm{PE}}$ are partial $R^2$. Held-out $\Delta\log L$ is the joint minus "
        r"valence-only Gaussian log likelihood summed over leave-one-session-out folds (positive favours the joint model), "
        r"with a session-bootstrap 95\% interval.")


def p_text(p: float) -> str:
    return "$<0.001$" if p < 0.001 else (f"{p:.4f}" if p < .01 else f"{p:.3f}")


def calibration_note(results: Path) -> str:
    """Check the joint claims across methods and visits before printing the calibration note."""
    folders = ["", "map", "other_visit/hierarchical", "other_visit/map"]
    data = pd.concat([pd.read_csv(results / d / "models/heldout_heterogeneity_summary.csv") for d in folders])
    cells = ["analysis_role", "latent_model", "method"]
    variants = ["baseline", "se", "center"]
    if len(data) != 96 or data.duplicated(cells + variants).any() or data.groupby(cells).size().ne(8).any():
        raise ValueError("Expected all calibration variants for twelve comparisons")
    gain = data.analysis_role.eq("primary_study1_untreated") & data.latent_model.eq("one_rate")
    losses = data.valence_only_pct.lt(5) & data.observed.lt(0)
    if (data.below.any() or not data.above.eq(gain & data.center.eq("zero")).all()
            or len(data.loc[losses, cells].drop_duplicates()) != 5 or not data.loc[losses, "p"].lt(.05).all()
            or not data.loc[~losses, "p"].ge(.05).any()):
        raise ValueError("Review held-out calibration and heterogeneity results before reporting")
    for d in folders[:2]:
        frame = pd.read_csv(results / d / "tables/external_model_table.csv")
        row = frame[(frame.analysis_role == "primary_study1_untreated") & (frame.latent_model == "one_rate")]
        if not row.pe_p.item() < .05:
            raise ValueError("Check one-rate PE tests")
    return (r" Under calibrated nulls with session-specific PE slopes at the fitted mean and between-session "
            r"variance, every held-out difference fell within the central 90\% of null replicates; the losses "
            r"are consistent with session-specific attribution between collinear predictors, not with "
            r"individual differences in PE coding (supplementary table~\ref{supp-tab:slope_calibration}).")


def latex(table: pd.DataFrame, label: str, note: str = NOTE) -> str:
    lines = [f"% {label}", r"\begin{tabular}{llrrrrrr}", r"\toprule",
             r"Cohort & PE model & Valence $\beta$ (SE) & PE $\beta$ (SE) & PE $p$ & $R^2_{\mathrm{PE}\mid V}$ & $R^2_{V\mid\mathrm{PE}}$ & Held-out $\Delta\log L$ [95\% CI] \\",
             r"\midrule"]
    for _, r in table.iterrows():
        lines.append(f"{COHORTS.get(r.analysis_role, r.analysis_role.replace('_', ' '))} & {MODELS[r.latent_model]} & {r.valence_beta:.3f} ({r.valence_se:.3f}) & {r.pe_beta:.3f} ({r.pe_se:.3f}) & "
                     f"{p_text(r.pe_p)} & {r.partial_r2_pe_given_valence:.6f} & {r.partial_r2_valence_given_pe:.6f} & "
                     f"{r.heldout_total_delta:.2f} [{r.heldout_ci_lower:.2f}, {r.heldout_ci_upper:.2f}] \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", "", note, ""]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--paths", type=Path, default=None, help="paths file (default config/paths.yaml)")
    parser.add_argument("--analysis", type=Path, default=None, help="analysis file (default config/analysis.yaml)")
    parser.add_argument("--label", default="ds004532 joint-model summary", help="comment line at the top of the LaTeX fragment")
    parser.add_argument("--comparisons", action="store_true", help="include the calibration across visits and methods")
    args = parser.parse_args()
    paths = config.load_paths(args.paths)
    settings = config.load_analysis_config(args.analysis)["models"]
    models = paths["results"] / "models"
    folds = pd.read_csv(models / "heldout_folds.csv")
    if folds.analysis_role.eq(settings.get("other_visit")).all():
        settings["cohorts"] = [settings["other_visit"]]
    totals = heldout_total_intervals(folds, settings)
    table = joint_model_table(pd.read_csv(models / "coefficients.csv"), pd.read_csv(models / "partial_r2.csv"), totals)
    output = paths["results"] / "tables"
    output.mkdir(parents=True, exist_ok=True)
    table.to_csv(output / "external_model_table.csv", index=False)
    note = NOTE
    if args.comparisons or (paths["results"] / "other_visit/map/models/heldout_heterogeneity_summary.csv").exists():
        note += calibration_note(paths["results"])
    (output / "external_model_table.tex").write_text(latex(table, args.label, note))
    print(f"Wrote {len(table)} rows to {output}")


if __name__ == "__main__":
    main()
