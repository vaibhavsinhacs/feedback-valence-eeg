"""Tables 1-3 and S1-S8 of the article as printed, built from the workflow outputs.

Each table is written to <results>/manuscript/tables/<name>.csv, one row per printed row, values as text
with the article's rounding: estimates to three decimals; p values as '<0.001', four decimals below 0.01
and three otherwise; Holm-adjusted and partial R^2 values at four and six decimals; values with more than
three decimals are then rounded half-even to three, and nonzero values that round to zero print as '<0.001'.

Reads (under <results>): reliability/, tables/external_model_table.csv and models/coefficients.csv (each
also under map/, other_visit/hierarchical/ and other_visit/map/), symptoms/, behavioral_recovery/,
calibration/, identifiability/, conditional_reliability/ and punishment_recovery/; and the preprocessing
tables <derived>/ds003474/preprocessing and <derived>/ds004532/preprocessing.

--compare PATH [PATH ...]  compare every value cell with the printed tables: a folder of printed tables as
                           CSV (numerical_supplement/tables, one <name>.csv per table, all cells as text),
                           or the LaTeX sources of the article (matched by table label); prints the
                           differences and exits non-zero on any

Usage: python workflow/36_manuscript_tables.py [--paths config/paths.yaml] [--compare numerical_supplement/tables]
"""

from __future__ import annotations

import argparse
import re
import sys
from decimal import ROUND_HALF_EVEN, Decimal
from pathlib import Path

import pandas as pd

from fbeeg import config
from fbeeg.manuscript_numbers import format_value

LONG_DECIMAL = re.compile(r"(?<![\d.])(-?\d+\.\d{4,})(?![\d.])")


def display(text: str) -> str:
    """Printed form: decimals beyond three rounded half-even; nonzero values that round to zero as '<0.001'."""
    def shorten(match):
        value = Decimal(match.group(1))
        rounded = value.quantize(Decimal("0.001"), rounding=ROUND_HALF_EVEN)
        if rounded == 0 and value != 0:
            return "<0.001" if value > 0 else ">-0.001"
        return f"{rounded:.3f}"
    return LONG_DECIMAL.sub(shorten, text.replace("$", ""))


def fmt(value, kind: str = "estimate") -> str:
    if kind == "holm":
        return display(f"{value:.4f}")
    return display(format_value(value, kind))


def interval(lower, upper) -> str:
    return f"[{fmt(lower)}, {fmt(upper)}]"


def with_ci(estimate, lower, upper) -> str:
    return f"{fmt(estimate)} {interval(lower, upper)}"


def count(value) -> str:
    return f"{int(value):,}"


def table_1(root: Path) -> pd.DataFrame:
    """Within-session split-half reliability (Spearman-Brown Pearson with bootstrap CI, Spearman-Brown Spearman)."""
    rows = []
    rel = pd.read_csv(root / "reliability/ds003474_reliability.csv")
    for measure in ("direct_theta_gain", "signed_PE_coupling", "FRN_P3_N2", "delta", "RewP"):
        cells = {}
        for scheme in ("odd_even", "first_second"):
            part = rel[(rel.measure == measure) & (rel.split_scheme == scheme)].set_index("statistic")
            x = part.loc["spearman_brown_pearson"]
            cells[scheme] = [with_ci(x.estimate, x.ci_lower, x.ci_upper), fmt(part.loc["spearman_brown_spearman"].estimate)]
            n = int(x.n_participants)
        rows.append(["Primary", measure, str(n), *cells["odd_even"], *cells["first_second"]])
    fcz = pd.read_csv(root / "reliability/ds004532_reliability.csv").assign(feature="fcz_theta")
    features = pd.read_csv(root / "reliability/ds004532_features_reliability.csv")
    external = pd.concat([fcz, features[features.feature.ne("fcz_theta")]], ignore_index=True)
    for role, label, names in (("primary_study1_untreated", "Study 1", ("fcz_theta", "frontocentral_theta", "posterior_theta", "p3_minus_n2")),
                               ("confirmation_study2_placebo", "Study 2", ("fcz_theta",))):
        for feature in names:
            part = external[(external.analysis_role == role) & (external.feature == feature)].set_index("split_scheme")
            cells = []
            for scheme in ("odd_even", "first_second"):
                x = part.loc[scheme]
                cells += [with_ci(x.spearman_brown, x.spearman_brown_ci_lower, x.spearman_brown_ci_upper), fmt(x.spearman_brown_spearman)]
            rows.append([label, feature, str(int(part.loc["odd_even"].n_sessions)), *cells])
    return pd.DataFrame(rows, columns=["cohort", "measure", "n", "odd_even_pearson_ci", "odd_even_spearman",
                                       "first_second_pearson_ci", "first_second_spearman"])


def joint_rows(folder: Path, holm: bool) -> list[list[str]]:
    """Rows of the joint-model table of one fitting method and visit."""
    table = pd.read_csv(folder / "tables/external_model_table.csv")
    coefficients = pd.read_csv(folder / "models/coefficients.csv")
    rows = []
    for x in table.itertuples(index=False):
        p = fmt(x.pe_p, "p")
        if holm and x.analysis_role == "primary_study1_untreated" and x.latent_model == "one_rate":
            c = coefficients.query("analysis_role == @x.analysis_role and latent_model == 'one_rate' and EEG_model == 'joint' and predictor == 'signed_PE'")
            p = fmt(c.Holm_adjusted_p.item(), "holm")
        rows.append([x.analysis_role, x.latent_model, f"{fmt(x.valence_beta)} ({fmt(x.valence_se)})", f"{fmt(x.pe_beta)} ({fmt(x.pe_se)})", p,
                     fmt(x.partial_r2_pe_given_valence, "partial"), fmt(x.partial_r2_valence_given_pe, "partial"),
                     f"{fmt(x.heldout_total_delta)} {interval(x.heldout_ci_lower, x.heldout_ci_upper)}"])
    return rows


JOINT_COLUMNS = ["cohort", "rates", "valence_beta_se", "pe_beta_se", "pe_p", "r2_pe_given_valence", "r2_valence_given_pe", "heldout_delta_ci"]


def table_2(root: Path) -> pd.DataFrame:
    """Independent-data joint models under hierarchical fits (Study 1 one-rate PE p Holm-adjusted)."""
    return pd.DataFrame(joint_rows(root, holm=True), columns=JOINT_COLUMNS)


def table_3(root: Path) -> pd.DataFrame:
    """Symptom and decomposition estimates in the elevated-BDI group."""
    def row(analysis, effect, x, p):
        return [analysis, effect, fmt(x.estimate), fmt(x.cr1_se), interval(x.ci_lower, x.ci_upper), p]
    benchmark = pd.read_csv(root / "symptoms/benchmark_within_group.csv").iloc[0]
    models = pd.read_csv(root / "symptoms/context_models.csv")
    pick = lambda model, term: models[(models.model == model) & (models.term == term)].iloc[0]  # noqa: E731
    direct = pick("joint_direct", "feedback_negative:stai_dep_z")
    decomposition = [("feedback_negative:stai_dep_z", "valence x STAI"),
                     ("positive_pe_within_participant_valence_centered:bdi_dep_z", "positive-feedback PE magnitude x BDI"),
                     ("negative_pe_within_participant_valence_centered:stai_dep_z", "negative-feedback PE magnitude x STAI")]
    group = pd.read_csv(root / "symptoms/context_slopes.csv").set_index("quantity").loc["group_difference"]
    rows = [row("conventional signed-PE model", "signed PE x STAI", benchmark, fmt(benchmark.p, "p")),
            row("joint symptom model", "valence x STAI", direct, fmt(direct.p, "p"))]
    for term, effect in decomposition:
        x = pick("joint_decomposition", term)
        rows.append(row("PE decomposition", effect, x, fmt(x.holm_p, "holm")))
    rows.append(row("group comparison", "elevated-BDI minus low-BDI STAI slope", group, fmt(group.p, "p")))
    return pd.DataFrame(rows, columns=["analysis", "effect", "beta", "cr1_se", "ci", "p"])


def flag(values: pd.Series) -> pd.Series:
    return values.astype(str).str.lower().eq("true")


def table_s1(derived: Path) -> pd.DataFrame:
    """Preprocessing yield and quality-control outcomes per dataset and cohort."""
    rec = pd.read_csv(derived / "ds003474/preprocessing/recordings.csv")
    dropout = int(pd.read_csv(derived / "ds003474/preprocessing/epoch_dropout_summary.csv").n_dropout_union.sum())
    final = int(rec.n_epochs_retained.sum()) - dropout
    columns = {"primary": [len(rec), rec.n_canonical_trials.sum(), rec.n_epochs_constructed.sum(), rec.n_bad_epochs.sum(), dropout, final,
                           100 * final / rec.n_canonical_trials.sum(), (rec.n_bad_scalp_channels > 0).sum(), rec.n_bad_scalp_channels.sum(),
                           flag(rec.fcz_interpolated).sum(), rec.n_ica_components_removed.sum()]}
    ext = pd.read_csv(derived / "ds004532/preprocessing/recordings.csv")
    for role, name in (("primary_study1_untreated", "study1"), ("confirmation_study2_placebo", "study2")):
        x = ext[ext.analysis_role == role]
        columns[name] = [len(x), x.feedback_events.sum(), x.epochs_created.sum(), x.rejected_epochs.sum(), None, x.retained_epochs.sum(),
                         100 * x.retained_epochs.sum() / x.feedback_events.sum(), (x.bad_channel_count > 0).sum(), x.bad_channel_count.sum(),
                         flag(x.FCz_bad).sum(), None]
    labels = ["recordings processed", "feedback events entering QC", "epochs constructed", "epochs rejected by artifact screening",
              "additional post-ICA dropout epochs", "final QC-retained epochs", "retained feedback events (%)",
              "recordings with flagged scalp channels", "total flagged scalp channels", "FCz channel-quality indicators", "ICA components removed"]
    text = {name: [("--" if v is None else f"{v:.1f}" if i == 6 else count(v)) for i, v in enumerate(values)] for name, values in columns.items()}
    return pd.DataFrame({"quantity": labels, **text})


def table_s2(root: Path) -> pd.DataFrame:
    """FCz theta-gain reliability in the full EEG sample and the low- and elevated-BDI groups."""
    rel = pd.read_csv(root / "reliability/ds003474_cohort_reliability.csv")
    rows = []
    for cohort in ("full_eeg", "low_bdi", "elevated_bdi"):
        part = rel[(rel.cohort == cohort) & (rel.measure == "direct_theta_gain")]
        cells = []
        for scheme in ("odd_even", "first_second"):
            s = part[part.split_scheme == scheme].set_index("statistic")
            x = s.loc["spearman_brown_pearson"]
            cells += [with_ci(x.estimate, x.ci_lower, x.ci_upper), fmt(s.loc["spearman_brown_spearman"].estimate)]
        first = part.iloc[0]
        rows.append([cohort, str(int(first.n_participants)), fmt(first.full_session_marker_sd), *cells])
    return pd.DataFrame(rows, columns=["sample", "n", "sd", "odd_even_pearson_ci", "odd_even_spearman", "first_second_pearson_ci", "first_second_spearman"])


def table_s3(root: Path) -> pd.DataFrame:
    """Lowest Pearson recovery over the three generators, per refitting method."""
    across = pd.read_csv(root / "behavioral_recovery/across_generators.csv").set_index(["group", "model", "method", "parameter"])
    rows = []
    for group, model, parameter in (("ds003474_elevated", "separate_rate", "alpha_positive"), ("ds003474_elevated", "separate_rate", "alpha_negative"),
                                    ("ds003474_elevated", "separate_rate", "log_beta"), ("primary_study1_untreated", "one_rate", "alpha"),
                                    ("confirmation_study2_placebo", "one_rate", "alpha")):
        rows.append([group, model, parameter, *(fmt(across.loc[(group, model, m, parameter), "pearson_worst"]) for m in ("bounded_ml", "map", "hierarchical"))])
    return pd.DataFrame(rows, columns=["group", "model", "parameter", "bounded_ml", "map", "hierarchical"])


LEVELS = ("low_noise", "moderate_noise", "high_noise", "primary", "study1")


def pair(x, pearson: str, spearman: str) -> str:
    return f"{fmt(x[pearson])}/{fmt(x[spearman])}"


def table_s4(root: Path) -> pd.DataFrame:
    """Hierarchical marginal and joint recovery of pure-generator slopes (median Pearson/Spearman)."""
    comp = pd.read_csv(root / "calibration/comparison.csv")
    comp = comp[comp.method == "hierarchical"].set_index(["level", "generator", "estimator"])
    rows = [[level, *(pair(comp.loc[(level, g, e)], "pearson", "spearman") for g in ("valence", "signed_pe") for e in ("marginal", "joint"))] for level in LEVELS]
    return pd.DataFrame(rows, columns=["level", "valence_marginal", "valence_joint", "pe_marginal", "pe_joint"])


def table_s5(root: Path) -> pd.DataFrame:
    """Shared-slope mixture by sign: BIC selection (%) and own-slope recovery (median Pearson/Spearman)."""
    frame = pd.read_csv(root / "identifiability/shared_slope_sign.csv")
    rows = []
    for sign, label in ((1, "same"), (-1, "opposite")):
        for level in LEVELS:
            part = frame[(frame.sign == sign) & (frame.level == level)].set_index("estimator_id")
            first = part.iloc[0]
            selection = [f"{100 * first[f'selection_rate__{m}']:.1f}" for m in ("joint_valence_signed_pe", "valence", "signed_pe", "null")]
            recovery = [pair(part.loc[e], "recovery_median", "spearman_recovery_median")
                        for e in ("valence_adjusted_for_pe", "signed_pe_adjusted_for_valence", "valence_direct", "signed_pe_only")]
            rows.append([label, level, *selection, *recovery])
    return pd.DataFrame(rows, columns=["signs", "level", "select_joint", "select_valence", "select_pe", "select_null",
                                       "joint_valence", "joint_pe", "single_valence", "single_pe"])


def table_s6(root: Path) -> pd.DataFrame:
    """Matched marginal and conditional split-half reliability (full-rank designs)."""
    rel = pd.read_csv(root / "conditional_reliability/conditional_reliability.csv")
    rows = []
    for scheme in ("odd_even", "first_second"):
        for measure, label in (("valence", "Valence"), ("signed_pe", "PE"), ("valence_adjusted", "Adjusted valence"), ("signed_pe_adjusted", "Adjusted PE")):
            x = rel[(rel.scheme == scheme) & (rel.subset == "full_rank") & (rel.measure == measure)].iloc[0]
            rows.append([scheme, str(int(x.n)), label, fmt(x.pearson_r), fmt(x.spearman_r), fmt(x.spearman_brown_pearson),
                         fmt(x.spearman_brown_spearman), interval(x.ci_lower, x.ci_upper)])
    return pd.DataFrame(rows, columns=["split", "n", "coefficient", "raw_pearson", "raw_spearman", "corrected_pearson", "corrected_spearman", "ci"])


def table_s7(root: Path) -> pd.DataFrame:
    """Joint models by fitting method and visit (nominal PE p)."""
    rows = []
    for method, folders in (("hierarchical", (root, root / "other_visit/hierarchical")), ("map", (root / "map", root / "other_visit/map"))):
        for folder in folders:
            rows += [[method, *r] for r in joint_rows(folder, holm=False)]
    return pd.DataFrame(rows, columns=["method", *JOINT_COLUMNS])


def table_s8(root: Path) -> pd.DataFrame:
    """Recovery of sustained within-punishment coupling at empirical noise and slope-STAI association 0.4 (mean (MC SE))."""
    s = pd.read_csv(root / "punishment_recovery/summary.csv")
    s = s[(s.association == 0.4) & (s.noise == 1) & (s.profile == "sustained")].set_index(["design", "method", "metric"])
    rows = []
    for design, method in (("exact", "hierarchical"), ("exact", "transfer"), ("trajectory", "oracle"), ("trajectory", "refit")):
        cells = []
        for metric in ("expected_observed_pearson", "expected_observed_spearman", "slope_observed_pearson", "slope_observed_spearman"):
            x = s.loc[(design, method, metric)]
            cells.append(f"{x['mean']:.3f} ({fmt(x.mcse, 'holm')})")
        rows.append([design, method, *cells])
    return pd.DataFrame(rows, columns=["design", "method", "expected_pearson", "expected_spearman", "slope_pearson", "slope_spearman"])


# table name -> (builder, label in the article, leading label columns of the printed table)
TABLES = {
    "table_1": (table_1, "tab:reliability_summary", 2), "table_2": (table_2, "tab:external_model_comparison", 2),
    "table_3": (table_3, "tab:primary_symptom_models", 2), "table_s1": (table_s1, "tab:supp_eeg_qc", 1),
    "table_s2": (table_s2, "tab:cohort_reliability", 1), "table_s3": (table_s3, "tab:behavioral_recovery", 1),
    "table_s4": (table_s4, "tab:benchmark_calibrated", 1), "table_s5": (table_s5, "tab:shared_slope", 2),
    "table_s6": (table_s6, "tab:supp_conditional_reliability", 1), "table_s7": (table_s7, "tab:visit_models", 2),
    "table_s8": (table_s8, "tab:punishment_recovery", 1),
}
# leading label columns of the built tables (identifiers, not printed values)
BUILT_LABELS = {"table_1": 2, "table_2": 2, "table_3": 2, "table_s1": 1, "table_s2": 1, "table_s3": 3, "table_s4": 1,
                "table_s5": 2, "table_s6": 1, "table_s7": 3, "table_s8": 2}


def printed_rows(sources: list[Path]) -> dict[str, list[list[str]]]:
    """Body rows of every labelled table in the LaTeX sources or CSV folders, as lists of cells in plain text."""
    out = {}
    for path in sources:
        if path.is_dir():
            for name, (_, label, _) in TABLES.items():
                if (path / f"{name}.csv").exists():
                    frame = pd.read_csv(path / f"{name}.csv", dtype=str, keep_default_na=False)
                    out[label] = frame.to_numpy().tolist()
            continue
        text = path.read_text()
        for env in re.finditer(r"\\begin\{table\}.*?\\end\{table\}", text, re.S):
            label = re.search(r"\\label\{(tab:[^}]+)\}", env.group(0))
            body = re.search(r"\\midrule(.*?)\\bottomrule", env.group(0), re.S)
            if not label or not body:
                continue
            rows = []
            for line in body.group(1).split("\\\\"):
                line = re.sub(r"\\(addlinespace|midrule)", "", line).strip()
                if not line or line.startswith("\\multicolumn"):
                    continue
                cells = [plain(c) for c in line.split("&")]
                rows.append(cells)
            out[label.group(1)] = rows
    return out


def plain(cell: str) -> str:
    cell = re.sub(r"\\textsuperscript\{[^}]*\}", "", cell)
    cell = cell.replace("$", "").replace("\\,", "").replace("~", " ").replace("\\%", "%")
    return re.sub(r"\s+", " ", cell).strip()


def compare(tables: dict[str, pd.DataFrame], sources: list[Path]) -> int:
    printed = printed_rows(sources)
    cells = differences = 0
    for name, frame in tables.items():
        _, label, skip = TABLES[name]
        if label not in printed:
            print(f"{name}: {label} not found")
            differences += 1
            continue
        built = frame.iloc[:, BUILT_LABELS[name]:].to_numpy().tolist()
        rows = [r[skip:] for r in printed[label]]
        if len(built) != len(rows):
            print(f"{name}: {len(built)} built rows, {len(rows)} printed rows")
            differences += 1
            continue
        for i, (b, p) in enumerate(zip(built, rows)):
            for j, (x, y) in enumerate(zip(b, p)):
                cells += 1
                if x != y:
                    differences += 1
                    print(f"{name} row {i + 1} column {j + 1}: built {x!r}, printed {y!r}")
            if len(b) != len(p):
                differences += 1
                print(f"{name} row {i + 1}: {len(b)} built cells, {len(p)} printed cells")
    print(f"Compared {cells} cells in {len(tables)} tables: {differences} differences")
    return differences


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--paths", type=Path, default=None, help="paths file (default config/paths.yaml)")
    parser.add_argument("--compare", type=Path, nargs="*", default=None, help="printed tables (CSV folder) or LaTeX sources to compare with")
    args = parser.parse_args()
    paths = config.load_paths(args.paths)
    root = paths["results"]
    out = root / "manuscript" / "tables"
    out.mkdir(parents=True, exist_ok=True)
    tables = {}
    for name, (build, _, _) in TABLES.items():
        tables[name] = build(paths["derived"] if name == "table_s1" else root)
        tables[name].to_csv(out / f"{name}.csv", index=False)
    print(f"Wrote {len(tables)} tables to {out}")
    if args.compare:
        sys.exit(1 if compare(tables, args.compare) else 0)


if __name__ == "__main__":
    main()
