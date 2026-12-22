"""Figure 2 from workflow 02 (both fits) and workflow 10 (independent cohorts)."""

import numpy as np
import pandas as pd

from figure_style import BLUE, ORANGE, TEAL, VERMILLION, GRAY, Line2D, grid, legend, panel, results_path, save
from fbeeg.manuscript_numbers import _at_bound


def main():
    results = results_path()
    fig, axes = grid(2, 2, 5.2)
    a, b, c, d = axes.flat
    panel(a, "A", "Signed PE by feedback valence")
    trials = pd.read_csv(results / "geometry/predictors.csv")
    bins = np.linspace(trials.signed_pe_z.min(), trials.signed_pe_z.max(), 42)
    for value, color, style, label in [(0, TEAL, "-", "Positive feedback"), (1, VERMILLION, "--", "Negative feedback")]:
        x = trials.loc[trials.feedback_negative == value, "signed_pe_z"]
        a.hist(x, bins=bins, density=True, histtype="step", color=color, ls=style, lw=1.5, label=label)
    a.set(xlabel="Within-participant standardized signed PE", ylabel="Density", ylim=(0, 2.5))
    legend(a, loc="lower center", bbox_to_anchor=(.5, 1.005), ncol=2, fontsize=9, columnspacing=.8)
    panel(b, "B", "Individual design conditioning")
    for axis in (a, b):
        axis.set_title(axis.get_title(loc="left"), loc="left", pad=24)
    panel(c, "C", "Residual PE variation and precision")
    for root, color, filled in [(results / "unconstrained_ml", ORANGE, False), (results, BLUE, True)]:
        g = pd.read_csv(root / "geometry/participant_geometry.csv").sort_values("condition_number")
        rank = np.arange(1, len(g) + 1)
        bound = _at_bound(g)
        for mask, marker in [(~bound, "o"), (bound, "^")]:
            style = dict(marker=marker, alpha=.8, edgecolors=color, facecolors=color if filled else "none", linewidths=.9)
            b.scatter(rank[mask], g.condition_number[mask], s=18, **style)
            c.scatter(g.residual_pe_sd[mask], g.pe_noise_se[mask], s=20, **style)
        if root != results:
            extreme = g.condition_number > 1000
            if extreme.any():
                edge = len(g) - extreme.sum() + .5
                b.axvline(edge, ls=":", color=GRAY, lw=.8)
                b.annotate(f"{extreme.sum()} extreme\ndesigns", (edge, 1e4), xytext=(-9, 0),
                           textcoords="offset points", ha="right", va="center", fontsize=9)
    b.set(yscale="log", xlim=(0, len(g) + 1), xlabel="Participant rank by condition number", ylabel="Joint-design condition number")
    c.set(xscale="log", yscale="log", xlabel="Residual PE standard deviation",
          ylabel=r"Theoretical PE SE ($\sigma=1.25$)")
    panel(d, "D", "Valence–PE overlap by dataset")
    external = pd.read_csv(results / "external_behavior/geometry.csv").set_index(["analysis_role", "model"])
    values = [pd.read_csv(results / "geometry/design_summary.csv").predictor_correlation.item()]
    labels = ["Primary"]
    for role, cohort in [("primary_study1_untreated", "Study 1"), ("confirmation_study2_placebo", "Study 2")]:
        for model in ["one_rate", "dual_rate"]:
            values.append(external.at[(role, model), "fixed_effects_relevant_within_session_correlation"])
            labels.append(f"{cohort}: {model.replace('_', '-')}")
    for j, value in enumerate(values):
        d.scatter(value, j, color=BLUE if j == 0 else (TEAL if j < 3 else ORANGE), s=23, zorder=3)
        d.annotate(f"${value:.3f}$", (value, j), xytext=(5, 0), textcoords="offset points", va="center", fontsize=9)
    d.set(xlim=(-1.01, -.83), yticks=range(5), yticklabels=labels, xlabel="Valence–signed-PE correlation")
    d.invert_yaxis()
    markers = [(BLUE, "o", BLUE, "Hierarchical (filled)"), (ORANGE, "o", "none", "Unconstrained (open)"),
               (GRAY, "^", GRAY, "Learning rate at a bound")]
    fig.legend(handles=[Line2D([], [], color=color, marker=mark, mfc=face, ls="", label=label)
                        for color, mark, face, label in markers],
               loc="outside lower center", ncol=3, frameon=False, title="Design markers in (b) and (c)",
               fontsize=9, title_fontsize=9)
    save(fig, results, "figure2_geometry")


if __name__ == "__main__":
    main()
