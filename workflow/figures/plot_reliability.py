"""Figure 4. Odd-even coefficients and raw split-half agreement from workflow 04."""

import numpy as np
import pandas as pd

from figure_style import BLACK, BLUE, ORANGE, GRAY, Line2D, grid, legend, panel, results_path, save, zero


def main():
    results = results_path()
    folder = results / "conditional_reliability"
    half = pd.read_csv(folder / "half_coefficients.csv")
    reliability = pd.read_csv(folder / "conditional_reliability.csv")
    influence = pd.read_csv(folder / "conditional_influence.csv")
    highest = influence.loc[influence.partial_vif.idxmax(), "participant_id"]
    fig, axes = grid(2, 2, 5.6)
    a, b, c, d = axes.flat
    panel(a, "A", "Conventional PE, odd–even")
    panel(b, "B", "Conditional PE, odd–even")
    odd_even = half[half.scheme == "odd_even"]
    for axis, measure in [(a, "signed_pe"), (b, "signed_pe_adjusted")]:
        pairs = odd_even.pivot(index="participant_id", columns="half", values=measure)
        flag = pairs.index == highest
        for mask, color, mark, label in [(~flag, BLUE, "o", "Other participants"), (flag, ORANGE, "^", "Highest partial VIF")]:
            axis.scatter(pairs.odd[mask], pairs.even[mask], s=18, c=color, marker=mark, label=label, alpha=.85)
        limits = [pairs.min().min(), pairs.max().max()]
        axis.plot(limits, limits, color=GRAY, ls=":", lw=.8, zorder=0)
        axis.set(xlabel="Odd-half coefficient", ylabel="Even-half coefficient")
        zero(axis)
        zero(axis, "x")
        row = reliability.query("scheme == 'odd_even' and subset == 'full_rank' and measure == @measure").iloc[0]
        title = axis.get_title(loc="left") + f"\nPearson $r={row.pearson_r:.3f}$, Spearman $\\rho={row.spearman_r:.3f}$"
        axis.set_title(title, loc="left", fontsize=9.5, pad=7)
    handles, labels = b.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=2, frameon=False,
               title="Full-session collinearity (a, b)", title_fontsize=9, fontsize=9)
    labels = ["Valence\nonly", "PE\nonly", "Valence\ngiven PE", "PE given\nvalence"]
    keys = ["valence", "signed_pe", "valence_adjusted", "signed_pe_adjusted"]
    for axis, scheme, letter, heading in [(c, "odd_even", "C", "Odd–even agreement"),
                                          (d, "first_second", "D", "First–second agreement")]:
        panel(axis, letter, heading)
        for subset, color, offset, marker, label in [("full_rank", BLUE, -.15, "o", "Full"), ("cond_100", ORANGE, .15, "^", "Screened")]:
            rows = reliability.query("scheme == @scheme and subset == @subset").set_index("measure").loc[keys]
            x = np.arange(4) + offset
            axis.scatter(x - .035, rows.pearson_r, color=color, marker=marker, s=23, label=f"{label}: {int(rows.n.iloc[0])}")
            axis.scatter(x + .035, rows.spearman_r, edgecolors=color, facecolors="white", marker=marker, s=23)
        zero(axis)
        axis.set(xticks=range(4), xticklabels=labels, ylim=(-.43, 1.1), ylabel="Split-half correlation", xlim=(-.5, 3.5))
        axis.tick_params(axis="x", labelsize=9)
        legend(axis, loc="upper center", fontsize=9, ncol=2, columnspacing=.8)
    fig.legend(handles=[Line2D([], [], color=BLACK, ls="", marker="o", label="Pearson"),
                        Line2D([], [], color=BLACK, ls="", marker="o", mfc="white", label="Spearman")],
               loc="outside lower center", ncol=2, frameon=False, title="Raw split-half correlations (c, d)",
               title_fontsize=9, fontsize=9)
    save(fig, results, "figure4_reliability")


if __name__ == "__main__":
    main()
