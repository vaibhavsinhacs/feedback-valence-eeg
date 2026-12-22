"""Trial-count reliability and independent theta responses."""

import numpy as np
import pandas as pd

from fbeeg import config
from figure_style import results_path, grid, panel, zero, legend, save, ROLES, interval, BLUE, GRAY, ORANGE, BLACK, Line2D

results = results_path()
fig, ax = grid(1, 2, 3.25)
b, c = ax.flat

panel(b, 'A', 'Reliability versus trial count')
r = pd.read_csv(results / 'reliability/ds003474_count_summary.csv')
r = r[r.measure == 'direct_theta_gain']
for series, col, mark, label in [('full_cohort', BLUE, 'o', f'Fixed N = {r.n_participants.max()}'), ('nested_cohort', GRAY, 's', 'Varying cohort size')]:
    t = r[r.series == series].sort_values('count_per_valence')
    x = t.count_per_valence.to_numpy()
    y = t.spearman_brown_median.to_numpy()
    b.plot(x, y, color=col, marker=mark, label=label)
    b.fill_between(x, t.spearman_brown_lower, t.spearman_brown_upper, color=col, alpha=0.14)
    if series == 'nested_cohort':
        for xx, yy, n in zip(x, y, t.n_participants):
            b.annotate(f'$N={n}$', (xx, yy), xytext=(10, -14) if xx == 20 else (-5, -13) if xx == 100 else (0, -13), textcoords='offset points', ha='center', fontsize=9)
zero(b)
b.set(xlabel='Trials per valence', ylabel='Median reliability ($r_{\\mathrm{SB}}$)', ylim=(-0.5, 1.04))
legend(b, loc='lower right')

panel(c, 'B', 'Independent theta response')
r = pd.read_csv(results / 'reliability/ds004532_session_contrasts.csv')
fe = pd.read_csv(results / 'reliability/ds004532_fixed_effects.csv')
rng = np.random.default_rng(config.load_analysis_config()["figure_jitter"]["measurement"])
for j, role in enumerate(ROLES):
    x = r.loc[r.analysis_role == role, 'contrast'].to_numpy()
    color = [BLUE, ORANGE][j]
    c.scatter(j + rng.uniform(-0.16, 0.16, len(x)), x, s=10, c=color, alpha=0.55, edgecolors='none')
    row = fe[fe.analysis_role == role].iloc[0]
    interval(c, j + 0.26, row.estimate, row.ci_lower, row.ci_upper, BLACK, 'D')
zero(c)
c.set(xticks=[0, 1], xticklabels=[f"Study {j + 1}\n{int(fe.loc[fe.analysis_role == role, 'n_sessions'].item())} sessions" for j, role in enumerate(ROLES)], ylabel='Negative − positive theta (SD)', xlim=(-0.4, 1.5))
session_handle = Line2D([], [], marker='o', ls='', color=GRAY, label='Individual session')
ci_handle = c.errorbar([], [], yerr=[], fmt='D', color=BLACK, capsize=2.5, label='Fixed-effects estimate (95% CI)')
fig.legend(handles=[session_handle, ci_handle], loc='outside lower center', ncol=2, frameon=False, fontsize=9, title='Independent response (b)', title_fontsize=9)
save(fig, results, 'figure1_measurement')
