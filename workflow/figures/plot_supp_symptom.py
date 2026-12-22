"""Learning model sensitivity and symptom decomposition with CR1 intervals."""

import pandas as pd

from figure_style import results_path, panel, zero, legend, save, interval, BLUE, ORANGE, PURPLE, plt

results = results_path()
D = results
fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.05), layout='constrained')
a, b = axes
r = pd.read_csv(D / 'latent_symptom_models/coefficients.csv')
t = r[r.specification == 'chosen_value'].set_index(['latent_model', 'term'])

panel(a, 'A', 'Learning-model sensitivity')
for j, role in enumerate(['feedback_negative:stai_dep_z', 'q_chosen_participant_centered:bdi_dep_z']):
    for model, off, col, mark, label in [('separate_rate', -0.13, BLUE, 'o', 'Separate-rate'), ('one_rate', 0.13, ORANGE, 's', 'One-rate')]:
        row = t.loc[model, role]
        interval(a, row.estimate, j + off, row.ci_lower, row.ci_upper, col, mark, True, label if j == 0 else None)
zero(a, 'x')
a.set(yticks=[0, 1], yticklabels=['STAI × valence', 'BDI × positive-\nfeedback chosen value'], xlabel='Interaction coefficient', ylim=(2.0, -0.55), xlim=(-0.02, 0.47))
legend(a, loc='lower right', fontsize=9)

panel(b, 'B', 'Symptom decomposition')
r = pd.read_csv(D / 'symptoms/context_models.csv')
t = r[r.model == 'joint_decomposition'].set_index('term')
for j, prefix in enumerate(['feedback_negative', 'positive_pe_within_participant_valence_centered', 'negative_pe_within_participant_valence_centered']):
    for suffix, off, col, mark, label in [('stai_dep_z', -0.13, BLUE, 'o', 'STAI'), ('bdi_dep_z', 0.13, PURPLE, 's', 'BDI')]:
        row = t.loc[f'{prefix}:{suffix}']
        interval(b, row.estimate, j + off, row.ci_lower, row.ci_upper, col, mark, True, label if j == 0 else None)
zero(b, 'x')
b.set(yticks=range(3), yticklabels=['Valence', 'Positive-feedback\nPE magnitude', 'Negative-feedback\nPE magnitude'], xlabel='Interaction coefficient', ylim=(3.1, -0.55), xlim=(-0.55, 0.48))
legend(b, loc='lower right', fontsize=9)
save(fig, results, 'supp_symptom_sensitivity')
