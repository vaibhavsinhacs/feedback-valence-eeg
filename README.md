# feedback-valence-eeg: code for Reliability and Computational Identifiability in Model-Based EEG Analysis

Analysis code for *Reliability and Computational Identifiability in Model-Based EEG Analysis: Evidence from Probabilistic Learning* (Vaibhav Sinha and Vikram Ravindra, University of Cincinnati).

The code reproduces every analysis, table and figure of the article and its supplementary material from two public EEG datasets of the probabilistic selection task. It measures the within-session reliability of feedback-locked EEG measures, the geometry of the valence and prediction-error (PE) regressors, recovery of individual neural slopes in simulations on the observed designs, the reliability of coefficients conditional on the competing predictor, the effect of fitted-PE errors on attribution, held-out evaluation in an independent dataset, and symptom models in the primary dataset.

The workflows also run additional exploratory and sensitivity analyses that are not reported in the paper. These steps are marked *exploratory* in the run order below.

Group-level results underlying the reported numbers are in [`numerical_supplement/`](numerical_supplement/README.md).

## Installation

The environment pins the exact versions used for the reported results (Python 3.11.14, NumPy 2.4.6, SciPy 1.17.1, pandas 3.0.3, statsmodels 0.14.6, MNE 1.12.1 and others; see `environment.yml`). It needs [conda](https://docs.conda.io) or [mamba](https://mamba.readthedocs.io) with the conda-forge channel.

```sh
git clone https://github.com/vaibhavsinhacs/feedback-valence-eeg.git
cd feedback-valence-eeg
conda env create -f environment.yml
conda activate fbeeg
pip install -e . --no-deps
```

## Tests

```sh
python -m pytest
```

The tests use small synthetic inputs and need no data. They take under a minute.

## Data

Both datasets are on OpenNeuro:

- ds003474, version 1.1.0 (primary dataset; 122 participants): https://doi.org/10.18112/openneuro.ds003474.v1.1.0
- ds004532, version 1.2.0 (independent dataset): https://doi.org/10.18112/openneuro.ds004532.v1.2.0

Download the exact versions with [DataLad](https://www.datalad.org):

```sh
datalad install https://github.com/OpenNeuroDatasets/ds003474.git
cd ds003474 && git checkout 1.1.0 && datalad get . && cd ..
datalad install https://github.com/OpenNeuroDatasets/ds004532.git
cd ds004532 && git checkout 1.2.0 && datalad get . && cd ..
```

or with [openneuro-py](https://github.com/hoechenberger/openneuro-py) (`openneuro-py download --dataset ds003474 --tag 1.1.0 --target-dir ds003474`, and likewise for ds004532 with `--tag 1.2.0`). Neither tool is part of the analysis environment.

Then copy `config/paths.example.yaml` to `config/paths.yaml` and set the dataset roots and the output folders. All analysis parameters and random seeds are in `config/analysis.yaml`.

## Disk space

| Item | Size |
| --- | --- |
| ds003474 raw data | 17 GB |
| ds004532 raw data | 18 GB |
| Feedback epochs (MNE .fif), ds003474 | 13 GB |
| Feedback epochs, ds004532 (-2 to +2 s) | 21 GB, plus 3.4 GB for the other Study 2 visit |
| Derived trial tables and fits | 0.3 GB |
| Results (tables, simulation outputs, figures) | 0.6 GB |

## Run order

Run every step from the repository root with the environment active, `PYTHONPATH=src` and `--paths config/paths.yaml` (the default). For reproducible floating-point sums set `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`. Times are wall-clock on one Apple M4 Max workstation (16 cores, 128 GB RAM) with single-threaded linear algebra; steps with `--workers` ran with the worker count shown. Ranges span runs with different thread settings.

**1. Derived tables** (`workflow/tables/`)

| Step | Produces | Time |
| --- | --- | --- |
| 01-05 | ds003474 participants, trials, behaviour summary, ds004532 recordings, trial regressors | 10 s |
| 06 `--workers 12` | Q-learning fits of ds003474 (all fitting procedures; staged unconstrained ML 9.5 min) | 16 min |
| 07 | ds003474 preprocessing and feedback epochs; preprocessing counts for Table S1 | 6 min |
| 08-12 | ds003474 epoch screening, FCz theta, ERP and delta, time-frequency features, analysis table | 2-15 min |
| 13 | ds004532 preprocessing and feedback epochs; preprocessing counts for Table S1 | 1-2 min |
| 14-16 | ds004532 eligibility, FCz theta, feature trials | 0.5-2 min |
| `workflow/10_external_behavior.py` | ds004532 behavioural fits, predictor geometry and recovery (needed by tables/17); Figure 2(d), Figure S5(c,d) | 3-20 min |
| 17 | ds004532 model trial table | 1 s |

**2. Analyses** (`workflow/`)

| Step | Produces | Time |
| --- | --- | --- |
| 01 | Table 1, Table S2, Figure 1 | 1 min |
| 02 | Figure 2 | 2 s |
| 03 | Figure 3, Figure S1 | 10 s |
| 04 | Figure 4, Table S6 | 2 s |
| 05 | Figure 5(a,b), Figure S3 | 35 s |
| 06 | Behavioural simulation and refits for 07 | 7-19 min |
| 07 | Figure 5(d) | 10 s |
| 08 | Table 2, Table S7, Figure S5(a,b) | 20 s |
| 09 | Table 3 | 25 s |
| 11 | *exploratory*: trait association in ds004532 | 5 s |
| 12 | Figure S2(a) | 15 s |
| 13 | *exploratory*: outcome comparators | 15 s |
| 14 | *exploratory*: participant-level controls | 10 s |
| 15 | *exploratory*: covariation of participant gains | 15 s |
| 16 | Figure S2(b), supplementary symptom results; scalp maps are *exploratory* | 20 s |
| 17 | *exploratory*: symptom-behaviour associations | 30 s |
| 18 | Table 2 and Table S7 as LaTeX | 1 s |
| `run_comparisons.py --workers 8` | Comparison fits and the other ds004532 visit (see below); needed by 18 `--comparisons`, 22, 25-27, 33 and 34 | sum of the steps it runs |
| 18 `--comparisons` | Table 2 and Table S7 with all fitting procedures and both visits | 1 s |
| 20 | Repeated hierarchical refits (Results 3.5) | 2.5 h |
| 21 | EOG contrasts (supplementary results) | 5 s |
| 22 | Design-diagnostic comparison (Results 3.5) | 1.5 min |
| 23 | Supplementary diagnostic sensitivities | 1 min |
| 24 | EOG sensitivity of the theta contrast | 1 s |
| 25, 25 `--single-predictors` | Figure 3(c), mixed generators (Results 3.3) | 1 min |
| 26 | Fidelity and recovery differences (Results 3.5) | 1 s |
| 27 | Table S4, Figure 3(b), calibrated recovery | 35 s |
| 28-31 | *exploratory*: within-punishment coupling, fits and diagnostics (28 and 30 also prepare inputs for 32) | 3.5 min |
| 32 `--workers 6` | Table S8 | 40 s |
| 33 | Table S5 | 20 s |
| 34 `--stage generators --workers 14` | Generating fits for behavioural recovery | 4 min |
| 34 `--stage simulate --workers 15` | Behavioural recovery simulations (20 datasets per cell) | 2 h |
| 34 `--stage summarize` | Table S3, supplementary results 2.1 | 20 s |
| 35 | Unstandardized-PE and covariate sensitivity of the symptom models (supplementary results 2.2) | 5 s |
| 19 | Manuscript numbers file (`results/manuscript/numbers.tex`) | 1 s |
| 36 | Tables 1-3 and S1-S8 as CSV (`results/manuscript/tables/`); `--compare` checks every cell against the LaTeX sources | 2 s |

**3. Figures** (`workflow/figures/`, each under 2 s)

| Script | Figure |
| --- | --- |
| `plot_measurement.py` | Figure 1 |
| `plot_geometry.py` | Figure 2 |
| `plot_recovery.py` | Figure 3, Figure S1 |
| `plot_reliability.py` | Figure 4 |
| `plot_attribution.py` | Figure 5 |
| `plot_supp_symptom.py` | Figure S2 |
| `plot_design.py` | Figure S3 |
| `plot_supp_external_features.py` | Figure S4 |
| `plot_external.py` | Figure S5 |
| `plot_symptom_topography.py` | *exploratory* scalp maps |

The comparison fits (unconstrained ML, bounded ML and MAP; Figure 3(d), Figure S1, Table S7) and the other ds004532 visit (Table S7) are separate runs of the same steps with their own paths files and results subfolders (`results/<procedure>/`, `results/other_visit/<procedure>/`). `python workflow/run_comparisons.py` writes these paths files from `config/paths.yaml` and runs the steps in order; `--dry-run` prints the commands without running them, and `--parts ds003474 ds004532 other_visit` selects runs. [docs/workflow_notes.md](docs/workflow_notes.md) describes each step in detail.

The unconstrained maximum-likelihood fits of ds003474 run in three Nelder-Mead stages (`stages` of `unconstrained_ml` in `config/analysis.yaml`); `unconstrained_ml_initial_stage` keeps the first stage alone, which `run_comparisons.py` also runs (supplementary methods 1.2). Unconstrained estimates near a parameter bound sit on flat likelihood ridges, so they can differ slightly across platforms and library versions.

ds004532 is analysed with feedback epochs from -2 to +2 s (`config/analysis.yaml`), so the main run order gives the published ds004532 results directly.

## Citation

If you use this code, please cite the article and the software:

> Sinha, V. and Ravindra, V. Reliability and Computational Identifiability in Model-Based EEG Analysis: Evidence from Probabilistic Learning.

> Sinha, V. and Ravindra, V. (2026). feedback-valence-eeg: code for Reliability and Computational Identifiability in Model-Based EEG Analysis (version 1.0.0).

An earlier version of the study is available as a preprint: Sinha, V. and Ravindra, V. (2026). Feedback Valence, Prediction Error, and the Limits of Computational Attribution in Symptom-Related EEG. bioRxiv. https://doi.org/10.64898/2026.11.04.762513. The code for preprint version 1 is at tag `preprint-v1`.

Please also cite the datasets. Citation metadata are in `CITATION.cff`.

## Licence

MIT; see [LICENSE](LICENSE).
