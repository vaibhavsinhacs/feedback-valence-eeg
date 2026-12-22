"""External partial variance, held-out prediction, model selection and recovery."""

import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator

from figure_style import results_path, grid, panel, zero, legend, save, ROLES, interval, BLUE, ORANGE, BLACK, VERMILLION

results = results_path()
CELLS = [(role, model) for role in ROLES for model in ('one_rate', 'dual_rate')]
CELL_LABELS = [f'Study {i}, {rate}' for i in (1, 2) for rate in ('one-rate', 'dual-rate')]
fig, ax = grid(2, 2, 5.25)
a, b, c, d = ax.flat

panel(a, 'A', 'Incremental explained variance')
r = pd.read_csv(results / 'models/partial_r2.csv').set_index(['analysis_role', 'latent_model']).loc[CELLS]
for col, off, color, mark, label in [('partial_R2_signed_PE_given_valence', -0.12, VERMILLION, 'o', '$R^2_{\\mathrm{PE}\\mid V}$'), ('partial_R2_valence_given_signed_PE', 0.12, BLUE, 's', '$R^2_{V\\mid\\mathrm{PE}}$')]:
    a.scatter(1e3 * r[col], np.arange(4) + off, color=color, marker=mark, s=23, label=label)
a.set(yticks=range(4), yticklabels=CELL_LABELS, xlabel='Partial $R^2$ ($\\times10^{-3}$)', xlim=(-0.15, 6), ylim=(4.9, -0.55))
legend(a, loc='lower right', fontsize=9, ncol=2)

panel(b, 'B', 'Held-out log-likelihood gain')
r = pd.read_csv(results / 'models/heldout_pairwise.csv')
r = r[(r.model_A == 'joint') & (r.model_B == 'valence_only')].set_index(['analysis_role', 'latent_model']).loc[CELLS]
for j, (_, row) in enumerate(r.iterrows()):
    interval(b, 1e3 * row.mean_session_delta_log_likelihood_per_trial_A_minus_B, j, 1e3 * row.bootstrap_95_CI_mean_session_delta_loglik_per_trial_lower, 1e3 * row.bootstrap_95_CI_mean_session_delta_loglik_per_trial_upper, BLUE if j < 2 else ORANGE, marker='o' if j < 2 else 's', horizontal=True)
zero(b, 'x')
b.set(yticks=range(4), yticklabels=CELL_LABELS, xlabel='Gain per trial ($\\times10^{-3}$)', ylim=(3.6, -0.6))
b.ticklabel_format(axis='x', style='plain', useOffset=False)
b.xaxis.set_major_locator(MaxNLocator(4))
b.text(0.98, 0.04, 'Positive favors joint', transform=b.transAxes, ha='right', fontsize=9)

panel(c, 'C', 'Population discrimination')
r = pd.read_csv(results / 'external_behavior/population_selection.csv')
scenarios = ['valence_only', 'signed_PE_only', 'joint_equal']
for j, role in enumerate(ROLES):
    t = r[r.analysis_role == role].set_index('scenario').loc[scenarios]
    c.bar(np.arange(3) + [-0.17, 0.17][j], 100 * t.correct_model_selection_rate, 0.32, color=[BLUE, ORANGE][j], hatch=[None, '///'][j], edgecolor='white', label=['Study 1', 'Study 2'][j])
c.set(xticks=range(3), xticklabels=['Valence', 'Signed PE', 'Joint'], ylabel='Correct selections (%)', ylim=(0, 116), yticks=np.arange(0, 101, 20), xlabel='True population model')
legend(c, loc='upper center', ncol=2)

panel(d, 'D', 'Study 1: one-rate recovery')
r = pd.read_csv(results / 'external_behavior/participant_replicates.csv')
r = r[r.analysis_role == ROLES[0]]
groups = [r[r.true_individual_difference_source == v].true_estimated_source_slope_correlation.to_numpy() for v in ['valence', 'signed_PE']]
parts = d.violinplot(groups, positions=[0, 1], showmedians=True, showextrema=False, widths=0.62)
for body, col in zip(parts['bodies'], [BLUE, VERMILLION]):
    body.set_facecolor(col)
    body.set_alpha(0.3)
    body.set_edgecolor(col)
parts['cmedians'].set_color(BLACK)
zero(d)
d.set(xticks=[0, 1], xticklabels=['Valence', 'Signed PE'], xlabel='True individual-difference source', ylabel='True–recovered slope correlation', ylim=(0, 1.05))
for j, v in enumerate(groups):
    d.text(j, 0.96, f'{np.median(v):.3f}', ha='center', fontsize=9)
d.set_xlim(-0.6, 1.6)
save(fig, results, 'figure6_external')
