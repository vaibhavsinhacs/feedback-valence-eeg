"""Sensitivity of the elevated-BDI symptom models to PE units and to the response-time and progression covariates.

PE units: the conventional signed-PE x STAI interaction with within-participant standardized PE and with
unstandardized PE, STAI standardized within the elevated-BDI group. Covariates: the conventional model and
the joint direct and decomposition models with and without response time and trial progression (dropped
jointly), with participant fixed effects and participant-clustered CR1 inference (Holm within the
decomposition family), and the design geometry with and without the two covariates (pooled correlation and
VIF keep their marginal definitions). The estimates with covariates are checked against workflows 02 and 09.

Reads ``tables.ds003474_trials`` and <results>/geometry/{participant_geometry,design_summary}.csv and
<results>/symptoms/{benchmark_within_group,context_models}.csv. Writes <results>/symptom_sensitivity/
pe_scale.csv, rt_progression_geometry.csv and rt_progression_effects.csv.

Usage: python workflow/35_pe_sensitivity.py [--paths config/paths.yaml]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from fbeeg import config, geometry, regression, stats, symptoms


def interaction(formula, term, sample, settings):
    """Participant fixed effects with CR1 t inference on the specified interaction."""
    fit = regression.statsmodels_cr1(formula, sample, settings["participant"], settings["confidence_level"])
    i = list(fit["terms"]).index(term)
    assert fit["clusters"] == 46 and fit["rows"] == len(sample) and fit["rank"] == fit["columns"]
    return {k: fit[k][i] for k in ("beta", "se", "p", "ci_lo", "ci_hi")}


def benchmark(formula, sample, settings, results):
    """Change only the PE units, keeping the elevated-group STAI scale."""
    rows = []
    for predictor in ["signed_pe_within_participant_z", "signed_pe_raw"]:
        f = formula.replace("signed_pe_within_participant_z", predictor)
        rows.append(dict(predictor=predictor, **interaction(f, predictor + ":stai_dep_z", sample, settings)))
    ref = pd.read_csv(results / "symptoms/benchmark_within_group.csv").iloc[0]
    np.testing.assert_allclose(list(rows[0].values())[1:], ref[["estimate","cr1_se","p","ci_lower","ci_upper"]].to_numpy(float), atol=1e-12, rtol=0)
    return pd.DataFrame(rows)


def sensitivity(trials, formula, sample, settings, analysis, results):
    """Drop RT and progression jointly. Pooled r and VIF retain their marginal definitions."""
    g = analysis["geometry"]
    design = geometry.design_trials(trials, analysis["datasets"]["ds003474"]["symptom_sample"], g["columns"])
    pooled = geometry.pooled_predictor_geometry(design.valence_z.to_numpy(), design.signed_pe_z.to_numpy(), g["vif_floor"])
    ref = pd.read_csv(results / "geometry/participant_geometry.csv")
    summary = pd.read_csv(results / "geometry/design_summary.csv").iloc[0]
    context = settings["context"]
    targets = pd.read_csv(results / "symptoms/context_models.csv").set_index(["model", "term"])
    geom, effects = [], []
    for adjusted in (True, False):
        vifs, cond = [], []
        for _, block in design.groupby("participant_id", sort=True):
            x, _ = geometry.design_matrix(block, "joint_valence_signed_pe")
            if not adjusted:
                x = x[:, [0, 3, 4]]
            r = np.corrcoef(geometry.residualize(x[:, -2:], x[:, :-2]).T)[0, 1]
            vifs.append(1 / (1 - r**2))
            cond.append(np.linalg.cond(x))
        geom.append(dict(adjusted=adjusted, r=pooled["predictor_correlation"], vif=pooled["joint_vif"],
                         median_partial=np.median(vifs), minimum=min(cond), maximum=max(cond)))
        if adjusted:
            np.testing.assert_allclose(list(geom[-1].values())[1:], [summary.predictor_correlation, summary.joint_vif,
                ref.partial_vif.median(), ref.condition_number.min(), ref.condition_number.max()], rtol=1e-10)
        def specify(f):
            controls = "response_time_within_participant_z + trial_progression_within_participant_z + "
            assert controls in f
            return f if adjusted else f.replace(controls, "")
        term = "signed_pe_within_participant_z:stai_dep_z"
        effects.append(dict(adjusted=adjusted, model="benchmark", term=term, **interaction(specify(formula), term, sample, settings)))
        for name in ["joint_direct", "joint_decomposition"]:
            model = context["models"][name]
            f = specify(symptoms.context_formula(model, context["moderated_terms"]))
            rows = [dict(adjusted=adjusted, model=name, term=t, **interaction(f, t, sample, settings))
                    for t in symptoms.reported_terms(model, context["moderated_terms"])]
            if name == "joint_decomposition":
                for row, p in zip(rows, stats.holm_adjust(np.array([r["p"] for r in rows]))):
                    row["holm"] = p
            if adjusted:
                for row in rows:
                    y = targets.loc[(name, row["term"])]
                    np.testing.assert_allclose([row["beta"], row["se"], row["p"], row.get("holm",np.nan)],
                                               [y.estimate,y.cr1_se,y.p,y.holm_p],rtol=0,atol=1e-10)
            effects.extend(rows)
    return pd.DataFrame(geom), pd.DataFrame(effects)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--paths", type=Path, default=None, help="paths file (default config/paths.yaml)")
    parser.add_argument("--analysis", type=Path, default=None, help="analysis file (default config/analysis.yaml)")
    args = parser.parse_args()
    paths = config.load_paths(args.paths)
    analysis = config.load_analysis_config(args.analysis)
    settings = analysis["symptoms"]
    results = paths["results"]
    trials = pd.read_parquet(paths["tables"]["ds003474_trials"])
    sample = symptoms.context_samples(trials, settings)["DEP"]
    model = settings["benchmark"]["models"][0]
    formula = model["formula"].replace("stai_z_complete_cases", "stai_dep_z")
    out = results / "symptom_sensitivity"
    out.mkdir(parents=True, exist_ok=True)

    table = benchmark(formula, sample, settings, results)
    print(table.to_string(index=False))
    table.to_csv(out / "pe_scale.csv", index=False)

    for name, frame in zip(["geometry","effects"], sensitivity(trials, formula, sample, settings, analysis, results)):
        print(frame.to_string(index=False))
        frame.to_csv(out / f"rt_progression_{name}.csv", index=False)


if __name__ == "__main__":
    main()
