"""Trial availability and stable identification at moderate noise."""
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.lines import Line2D

from figure_style import results_path, grid, panel, save, BLUE, TEAL, ORANGE, BLACK

results = results_path()
folder = results / "fidelity"
cells = pd.read_csv(folder / "residual_fidelity_grid.csv", keep_default_na=False, na_values=[""])
bounds = pd.read_csv(folder / "residual_fidelity_boundaries.csv")
fig, axes = grid(1, 2, 3.55)
a, b = axes.flat
panel(a, "A", "Trial count and attribution")
panel(b, "B", "Minimum trials per valence")
cells = cells[(cells.grid == "equal") & (cells.mechanism == "signed_pe") &
              (cells.noise_sd == 1.25) & (cells.r == -.965)]
for rho, color, marker in zip([1, .8, .5], [BLUE, TEAL, ORANGE], ["o", "^", "D"]):
    x = cells[cells.rho == rho].sort_values("trials_per_valence")
    a.plot(x.trials_per_valence, x.refit_target_recovery, marker=marker, ls="-", color=color,
           label=rf"$\rho_{{\mathrm{{res}}}}={rho:.1f}$")
    a.plot(x.trials_per_valence, x.refit_competing_detection, marker=marker, ls="--", color=color, mfc="white")
counts = sorted(cells.trials_per_valence.unique())
a.set(xlabel="Trials per valence", ylabel="Recovery correlation / detection rate", ylim=(-.03, 1.07), xticks=counts)
fig.legend(*a.get_legend_handles_labels(), loc="outside upper center", ncol=3, frameon=False,
           title="Residual fidelity (a)", title_fontsize=9, fontsize=9)
fig.legend(handles=[Line2D([], [], color=BLACK, marker="o", label="Mean target-slope recovery"),
                    Line2D([], [], color=BLACK, ls="--", marker="o", mfc="white", label="Competing valence detection rate")],
           loc="outside lower center", frameon=False, ncol=2, fontsize=9)
q = bounds[(bounds.grid == "equal") & (bounds.mechanism == "signed_pe") & (bounds.noise_sd == 1.25)]
table = q.pivot(index="rho", columns="r", values="refit_pass_stable_min").sort_index(ascending=False)
values = table.to_numpy()
codes = np.full(values.shape, len(counts))
for i, count in enumerate(counts):
    codes[values == count] = i
colors = ListedColormap(["#D2E9E3", "#85C5B4", "#389C88", "#007A65", "#E4E4E4"])
b.imshow(codes, cmap=colors, norm=BoundaryNorm(np.arange(-.5, 5.5), 5), aspect="auto")
for (i, j), v in np.ndenumerate(values):
    b.text(j, i, "NP" if np.isnan(v) else str(int(v)), ha="center", va="center",
           fontsize=9, color="white" if v == 100 else BLACK)
b.set(xticks=range(len(table.columns)), xticklabels=[f"${v:g}$" for v in table.columns],
      yticks=range(len(table)), yticklabels=[f"${v:.1f}$" for v in table.index],
      xlabel="True and fitted valence–PE correlation", ylabel="Residual PE fidelity")
b.tick_params(axis="x", labelrotation=90, labelsize=9)
b.text(.5, 1.02, "NP: criterion not met through 100 trials", transform=b.transAxes, ha="center", fontsize=9, va="bottom")
for axis in [a, b]:
    axis.set_title(axis.get_title(loc="left"), loc="left", pad=22)
save(fig, results, "supp_design_attribution")
