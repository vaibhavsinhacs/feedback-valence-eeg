"""Figures 3 and S6 from workflow 03 (default fit; comparison fits under <results>/<procedure>)
and workflow 27 (joint recovery under the data-calibrated noise settings)."""

import numpy as np
import pandas as pd

from figure_style import BLACK, BLUE, GRAY, VERMILLION, Line2D, grid, legend, panel, results_path, save, zero


def fitting_comparison(axis, results, sensitivity, generators):
    """Plot moderate-noise joint medians for all designs and the corresponding single-predictor medians."""
    methods = ["unconstrained_ml", "bounded_ml", "map", "hierarchical"]
    labels = ["Uncon-\nstrained\nML", "Bounded\nML", "MAP", "Hier-\narchical"]
    positions = [0, 1.2, 2.15, 3.15]
    reference = []
    for position, method in zip(positions, methods):
        table = sensitivity if method == "hierarchical" else pd.read_csv(
            results / method / "identifiability/recovery_sensitivity.csv"
        )
        rows = table[(table.noise_id == "moderate_noise") & (table["drop"] == 0)].set_index("mechanism")
        for offset, (mechanism, color, _, marker) in zip([-.16, .16], generators):
            row = rows.loc[mechanism]
            x = position + offset
            axis.scatter(x - .067, row.median_pearson, color=color, marker=marker, s=20)
            axis.scatter(x + .067, row.median_spearman, facecolors="white", edgecolors=color, marker=marker, s=20)
            reference.append((x, row.median_marginal))
    axis.plot(*zip(*reference), ls="--", color=GRAY, lw=1.15)
    zero(axis)
    axis.set(xticks=positions, xticklabels=labels, xlim=(-.62, 3.7), ylim=(-.09, 1.07),
             xlabel="Behavioral fit", ylabel="Median recovery")
    axis.tick_params(axis="x", labelsize=9)
    axis.legend(handles=[Line2D([], [], color=GRAY, ls="--", label="Single predictor"),
                         Line2D([], [], color=BLACK, ls="", marker="o", label="Pearson"),
                         Line2D([], [], color=BLACK, ls="", marker="o", mfc="white", label="Spearman")],
                loc="upper left", bbox_to_anchor=(0, .885), frameon=False, fontsize=9, labelspacing=.3)


CALIBRATED_LEVELS = [("primary", "Elev.\nBDI"), ("study1", "Study\n1")]
JOINT_ESTIMATORS = {"valence": "valence_adjusted_for_pe", "signed_pe": "signed_pe_adjusted_for_valence"}


def calibrated_joint(axis, results, generators, positions):
    """Add hierarchical joint recovery (median Pearson) under the two data-calibrated noise settings."""
    table = pd.read_csv(results / "calibration/recovery.csv")
    table = table[table.method == "hierarchical"]
    for k, (mechanism, color, _, marker) in enumerate(generators):
        for position, (level, _) in zip(positions, CALIBRATED_LEVELS):
            row = table[(table.level == level) & (table.mechanism == mechanism)
                        & (table.estimator_id == JOINT_ESTIMATORS[mechanism])]
            axis.scatter(position + [-.045, .045][k], row.recovery_median.item(), marker=marker,
                         facecolors="white", edgecolors=color, linewidths=1.2, s=26, zorder=3)
    axis.axvline(2.5, color=GRAY, ls=":", lw=.8)
    axis.text(sum(positions) / 2, 1.0, "Calibrated", ha="center", va="bottom", fontsize=9)


def omission_figure(results, generators):
    """Plot joint recovery against the number omitted from the unconstrained recovery calculation."""
    table = pd.read_csv(results / "unconstrained_ml/identifiability/recovery_sensitivity.csv")
    fig, axes = grid(1, 1, 3.15)
    axis = axes[0, 0]
    for mechanism, color, label, marker in generators:
        rows = table[(table.noise_id == "moderate_noise") & (table.mechanism == mechanism)].sort_values("drop")
        axis.plot(rows["drop"], rows.median_pearson, color=color, marker=marker, label=f"{label}, Pearson")
        axis.plot(rows["drop"], rows.median_spearman, color=color, marker=marker, ls="--",
                  mfc="white", label=f"{label}, Spearman")
    zero(axis)
    axis.set(xlabel="Designs omitted in descending order of condition number", ylabel="Median joint recovery",
             xticks=sorted(rows["drop"].unique()), ylim=(-.1, .85))
    legend(axis, loc="upper left", ncol=2, fontsize=9)
    save(fig, results, "supp_recovery_sensitivity")


def main():
    results = results_path()
    folder = results / "identifiability"
    recovery = pd.read_csv(folder / "recovery.csv")
    sensitivity = pd.read_csv(folder / "recovery_sensitivity.csv")
    selection = pd.read_csv(folder / "model_selection.csv")
    noise = ["low_noise", "moderate_noise", "high_noise"]
    names = ["Low", "Moderate", "High"]
    generators = [("valence", BLUE, "Valence", "o"), ("signed_pe", VERMILLION, "Signed PE", "s")]
    fig, axes = grid(2, 2, 5.6)
    a, b, c, d = axes.flat
    panel(a, "A", "Population BIC model selection")
    panel(b, "B", "Target slope recovery")
    panel(d, "D", "Joint recovery by fitting method")
    rates = selection.pivot(index="noise_id", columns="mechanism", values="correct_model_selection_rate").loc[noise] * 100
    for k, (mechanism, color, label, marker) in enumerate(generators):
        x = np.arange(3) + [-.045, .045][k]
        a.plot(x, rates[mechanism], marker=marker, color=color, label=label)
        subset = sensitivity[sensitivity.mechanism == mechanism]
        full = subset[subset["drop"] == 0].set_index("noise_id").loc[noise]
        b.plot(x, full.median_marginal, marker=marker, color=color, ls="--")
        b.plot(x, full.median_pearson, marker=marker, color=color)
    a.set(xticks=range(3), xticklabels=names, xlim=(-.30, 2.30), ylim=(0, 105),
          ylabel=r"Correct selections (%)", xlabel="Observation noise")
    legend(a, loc="lower left", title="Generator (a, b, d)", title_fontsize=9)
    for i, row in enumerate(rates.itertuples()):
        a.text([.10, 1, 1.90][i], 86, f"{row.valence:.1f} / {row.signed_pe:.1f}", ha="center", va="top", fontsize=9)
    a.text(.5, .67, r"Valence / signed PE (%)", transform=a.transAxes, ha="center", fontsize=9)
    zero(b)
    calibrated_positions = [3.0, 3.75]
    calibrated_joint(b, results, generators, calibrated_positions)
    b.set(xticks=[0, 1, 2, *calibrated_positions], xticklabels=[*names, *[name for _, name in CALIBRATED_LEVELS]],
          xlim=(-.25, 4.15), ylim=(-.14, 1.12), ylabel="Median Pearson recovery", xlabel="Observation noise")
    b.legend(handles=[Line2D([], [], ls="--", color=BLACK, label="Single predictor"),
                      Line2D([], [], color=BLACK, label="Joint model"),
                      Line2D([], [], ls="", marker="o", mfc="white", color=BLACK, label="Joint, calibrated")],
             loc="lower left", bbox_to_anchor=(0, .1), frameon=False, fontsize=9, handlelength=2.4, labelspacing=.25)
    panel(c, "C", "Single-predictor recovery")
    matrix = recovery.loc[recovery.noise_id == "moderate_noise"].pivot(
        index="mechanism", columns="estimator_id", values="recovery_median"
    ).loc[["valence", "signed_pe"], ["valence_direct", "signed_pe_only"]].to_numpy()
    image = c.pcolormesh(np.arange(3) - .5, np.arange(3) - .5, matrix, vmin=-1, vmax=1, cmap="RdBu", shading="flat")
    for (i, j), value in np.ndenumerate(matrix):
        c.text(j, i, f"${value:.3f}$", ha="center", va="center", color="white" if abs(value) > .7 else BLACK)
    c.set(ylim=(1.5, -.5), xticks=[0, 1], xticklabels=["Valence only", "PE only"], yticks=[0, 1],
          yticklabels=["Valence", "Signed PE"], xlabel="Fitted neural predictor", ylabel="True generator")
    bar = fig.colorbar(image, ax=c, orientation="horizontal", shrink=.83, pad=.12, aspect=25, ticks=[-1, 0, 1])
    bar.set_label("Recovery correlation", fontsize=9)
    fitting_comparison(d, results, sensitivity, generators)
    save(fig, results, "figure3_recovery")
    omission_figure(results, generators)


if __name__ == "__main__":
    main()
