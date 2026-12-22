"""Analytical attribution, behavioral refits and paired trajectory recovery."""

import numpy as np
import pandas as pd

from figure_style import results_path, grid, panel, zero, legend, save, BLUE, TEAL, GRAY, ORANGE, VERMILLION

results = results_path()
fig, ax = grid(2, 2, 5.25)
a, b, c, d = ax.flat

panel(a, 'A', 'Overall versus residual fidelity')
rho = np.linspace(-1, 1, 400)
for r, col, ls in [(0, GRAY, ':'), (0.5, TEAL, '-.'), (0.8, ORANGE, '--'), (0.965, BLUE, '-')]:
    a.plot(rho, r * r + (1 - r * r) * rho, color=col, ls=ls, label=f'$|r|={r:.3g}$')
a.set(xlabel='Residual PE fidelity', ylabel='Overall PE fidelity', xlim=(-1, 1), ylim=(-1.04, 1.04))
zero(a)
legend(a, loc='lower right', fontsize=9, title='$r=g$', title_fontsize=9)

panel(b, 'B', 'Coefficient attribution ($r=g=-0.965$)')
b.plot(rho, rho, color=VERMILLION, label='Fitted PE')
b.plot(rho, -0.965 * (1 - rho), ls='--', color=BLUE, label='Fitted valence')
zero(b)
b.set(xlabel='Residual PE fidelity', ylabel='Coefficient / true PE slope', xlim=(-1, 1), ylim=(-2.04, 1.06))
legend(b, loc='lower right', fontsize=9)

panel(c, 'C', 'Behavioral-model refits')
v = pd.read_csv(results / 'behavior/refit_fidelity.csv')
dep = v.group == 'DEP'
for mask, color, label, marker in [(~dep, GRAY, 'Other cases', 'o'), (dep, BLUE, 'Elevated BDI', '^')]:
    c.scatter(v.loc[mask, 'f'], v.loc[mask, 'rho'], s=17, c=color, marker=marker, alpha=0.65, label=label, edgecolors='none')
c.axhline(0.5, color=GRAY, ls=':', lw=0.8)
c.axvline(0.93, color=GRAY, ls=':', lw=0.8)
c.set(xlabel='Overall PE fidelity', ylabel='Residual PE fidelity', xlim=(0.9, 1.004), ylim=(0.3, 1.04))
legend(c, loc='upper left', fontsize=9)

panel(d, "D", "Recovery with refitted trajectories")
q = pd.read_csv(results / 'fidelity/trajectory_summary.csv')
t = q[(q.mechanism == 'signed_pe') & q.progression & (q.subset == 'all')].sort_values('noise_sd')
for color, k, label, marker in [(BLUE, 'oracle', 'Oracle PE', 'o'), (VERMILLION, 'refit', 'Refitted PE', '^')]:
    for rank, style in [('', '-'), ('spearman_', '--')]:
        d.plot(range(len(t)), t[k + '_target_' + rank + 'recovery_mean'], color=color, ls=style, marker=marker, mfc='white' if rank else color, label=label + (', Spearman' if rank else ', Pearson'))
d.set(xticks=range(3), xticklabels=['Low', 'Moderate', 'High'], xlabel='Observation noise', ylabel='Mean PE slope recovery', ylim=(0, 1.03))
legend(d, loc='lower left', fontsize=9)
save(fig, results, 'figure5_attribution')
