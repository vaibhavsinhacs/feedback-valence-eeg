"""Independent EEG feature profiles from CR1 estimates and session contrasts."""

import numpy as np
import pandas as pd

from fbeeg import config
from figure_style import results_path, grid, panel, zero, legend, save, ROLES, interval, BLUE, ORANGE, BLACK

results = results_path()
D = results / 'reliability'
r = pd.read_csv(D / 'ds004532_features_fixed_effects.csv').set_index(['analysis_role', 'family', 'feature'])
s = pd.read_csv(D / 'ds004532_features_session_contrasts.csv')
fig, ax = grid(2, 2, 5.0)
a, b, c, d = ax.flat
cohorts = [(ROLES[0], BLUE, 'o', 'Study 1', -0.13), (ROLES[1], ORANGE, 's', 'Study 2', 0.13)]

def profile(axis, letter, heading, family, features, labels, limits):
    """Draw cohort-specific fixed effects with CR1 intervals for each feature."""
    panel(axis, letter, heading)
    for j, feature in enumerate(features):
        for role, col, mark, label, off in cohorts:
            row = r.loc[(role, family, feature), :]
            interval(axis, row.estimate, j + off, row.ci_lower, row.ci_upper, col, mark, True, label if j == 0 else None)
    zero(axis, 'x')
    axis.set(yticks=range(len(features)), yticklabels=labels, ylim=(len(features) - 0.35, -0.65), xlim=limits, xlabel='Fixed-effects feedback coefficient')
profile(a, 'A', 'Temporal profile', 'temporal', ['theta_000_200', 'theta_200_400', 'theta_400_600'], ['0–200 ms', '200–400 ms', '400–600 ms'], (-0.02, 0.48))

panel(b, 'B', 'P3-minus-N2 response')
rng = np.random.default_rng(config.load_analysis_config()["figure_jitter"]["external_features"])
for j, (role, col, mark, label, off) in enumerate(cohorts):
    t = s[(s.analysis_role == role) & (s.feature == 'p3_minus_n2')]
    b.scatter(j + rng.uniform(-0.16, 0.16, len(t)), t.contrast, s=10, c=col, alpha=0.55, edgecolors='none')
    row = r.loc[(role, 'conventional', 'p3_minus_n2'), :]
    interval(b, j, row.estimate, row.ci_lower, row.ci_upper, BLACK, 'D')
zero(b)
b.set(xticks=[0, 1], xticklabels=['Study 1', 'Study 2'], ylabel='Negative − positive P3-minus-N2', xlim=(-0.45, 1.45))
profile(c, 'C', 'Spatial profile', 'spatial', ['frontocentral_theta', 'posterior_theta', 'frontocentral_minus_posterior'], ['Frontocentral', 'Posterior', 'Frontocentral\nminus posterior'], (-0.32, 0.52))
profile(d, 'D', 'Spectral profile', 'spectral', ['delta_200_400', 'theta_200_400', 'alpha_200_400', 'beta_200_400'], ['1–4 Hz', '4–8 Hz', '8–12 Hz', '13–20 Hz'], (-0.25, 0.5))
handles, labels = a.get_legend_handles_labels()
fig.legend(handles, labels, loc='outside lower center', ncol=2, frameon=False, fontsize=9)
save(fig, results, 'supp_external_features')
