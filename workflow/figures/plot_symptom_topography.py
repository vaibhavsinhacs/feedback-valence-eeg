"""Plot exploratory scalp maps of symptom by feedback-valence coefficients."""

import mne
import pandas as pd

from fbeeg import config
from figure_style import panel, plt, results_path, save


def main():
    """Read workflow 16 channel estimates and draw both maps with one coefficient scale."""
    results = results_path()
    table = pd.read_csv(results / "symptom_feature_profile/topography.csv")
    settings = config.load_analysis_config()["symptom_feature_profile"]["topography"]
    info = mne.create_info(table.channel.tolist(), sfreq=500, ch_types="eeg")
    info.set_montage(settings["montage"], match_case=False)
    symptoms = ("STAI", "BDI")
    limit = float(table[[f"estimate_{symptom}" for symptom in symptoms]].abs().max().max())
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3), layout="constrained")
    for letter, symptom, axis in zip("ab", symptoms, axes, strict=True):
        significant = table[f"q_{symptom}"].lt(settings["influence"]["q_threshold"])
        image, _ = mne.viz.plot_topomap(
            table[f"estimate_{symptom}"].to_numpy(float), info, axes=axis, show=False,
            cmap="RdBu_r", vlim=(-limit, limit), contours=0, sensors=True,
            mask=significant.to_numpy(bool),
            mask_params={"marker": "o", "markerfacecolor": "none", "markeredgecolor": "black",
                         "linewidth": 0, "markersize": 7},
        )
        label = ", ".join(table.loc[significant, "channel"]) or "none"
        panel(axis, letter, f"{symptom} (BH: {label})")
    fig.colorbar(image, ax=axes, shrink=0.7, label="Symptom by valence coefficient")
    save(fig, results, "supp_symptom_topography")


if __name__ == "__main__":
    main()
