# Workflow notes

Details of individual workflow steps, their inputs and outputs, and dataset-specific conventions.

## Feedback coding in ds004532


The dataset README warns that the reward and penalty descriptions of
`FB: +1` and `FB: 0` are misleading. Participants saw “Correct!” or
“Incorrect.” The task was probabilistic selection (PST). The name
`SimonConflict` in the metadata is a labelling error.

For training trials, read the last integer of the event's `value` field.
S8 gives positive feedback (1), S9 negative feedback (0) and S7 an
omission. Only responded trials with S8 or S9 enter the learning model.
For EEG epochs, the `FB:` prefix identifies feedback rows and the marker
determines valence. The response label indicates whether the participant
chose the more frequently rewarded symbol. That choice can receive
negative feedback.

## Session-specific PE slopes and prediction

Study 2 denotes the visit labelled placebo in participants.tsv. Analyze its other
visit separately. Use distinct paths files for the two visits and fitting
procedures, with separate model-trial files. For the other visit set separate
derived, epoch and table paths. Use these results directories relative to the
main results path.

| Visits | Hierarchical | MAP |
| --- | --- | --- |
| Study 1 and Study 2 | . | map |
| Other Study 2 visit | other_visit/hierarchical | other_visit/map |

For the other visit pass `--other-visit` to tables/04, workflow 10 and
workflow 08. Run tables/13–15 after tables/04, then workflow 10 and tables/17
before workflow 08. Pass the same `--procedure hierarchical` or
`--procedure map` to workflows 10 and 08. Set `OMP_NUM_THREADS=1` and
`OPENBLAS_NUM_THREADS=1` for reproducible summation.

Workflow 08 writes `models/heldout_heterogeneity_{sessions,summary,replicates}.csv`.
Each simulation adds a normally distributed session slope times centered PE to
a circularly shifted valence-only fit. The primary distribution uses the
random-effects mean and DerSimonian–Laird variance. The zero-mean check
retains that variance. The summaries include both OLS and Newey–West results.
Run workflow 18 for each comparison directory, then with `--comparisons`
on the main results path. Run workflow 19 after workflow 09 and the tables.

`workflow/run_comparisons.py` writes the paths files of all comparison runs
from the main paths file and runs their steps in this order; its docstring
lists the steps of each run. For ds003474 each procedure gets its own derived
tables under `<results>/<procedure>/derived/`, built from the fits
`behavior_fits_<procedure>.csv` written by tables/06. ds004532 unconstrained
ML is fitted with the bounded grid search (`--procedure grid_bounded_ml`).

## Staged unconstrained fits

tables/06 fits procedures with a `stages` entry (`unconstrained_ml`,
`unconstrained_ml_initial_stage`) with `fbeeg.staged_fit`. Every stage fits each
participant and model by Nelder-Mead from ten starts. The initial stage uses
the central start and nine seeded starts; each later stage starts from the
preceding stage's solution, the central start and new seeded starts. In the
later stages the dual-rate model also starts from that stage's one-rate fit
(both rates equal to the one-rate value), and in the final stage from a
separate dual-rate grid fit (L-BFGS-B from 180 grid starts,
`behavior_fit_grid_start.csv`). Seeded starts of participant n and model m come
from `default_rng(seed_base + 10 n + model_index[m])`. Each stage's fits are
written to `behavior_fits_<procedure>_<stage>.csv`; carried-over starts are
read back from these CSV files so that a rerun from the files gives the same
fits. `--starts` (fixed start tables) does not apply to staged procedures.

## Behavioural recovery and table assembly

Workflow 34 has three stages. `generators` fits the hierarchical generating
model to both datasets (from bounded-ML initial estimates) and reads the
bounded-ML and MAP fits of tables/06 and of the ds004532 comparison runs.
`simulate` writes one file per simulated dataset to
`behavioral_recovery/parts/`; reruns skip finished files, so the stage can be
interrupted and resumed. `summarize` computes recovery metrics with bootstrap
and Monte Carlo SEs, the worst case across generators (Table S3) and the
fit counts. Seeds, dataset counts and reward probabilities are in
`method_recovery` of `config/analysis.yaml`; dataset k of each cell uses
`default_rng(seed + 100000 cell + 1000 method + k)`.

Workflow 35 refits the primary symptom models with the unstandardized PE
and without the response-time and progression covariates.

Workflow 36 assembles Tables 1-3 and S1-S8 from the results tree with the
rounding used in the article. `--compare manuscript/sections/03_results.tex
manuscript/supplement.tex` compares every printed cell with the assembled
values and exits with status 1 if any differ.

## Repeated refits and diagnostic comparisons

Workflow 20 uses the hierarchical ds003474 fits. Each repetition simulates
choices, estimates the population prior across participants and runs the
trajectory analysis with separate random streams. Use `--workers` to run
repetitions concurrently. See `refit_repetitions/summary.csv` for means
and Monte Carlo SEs across independent repetitions.

For ds004532, tables/13 saves feedback epochs from −2 to +2 s. Rejection
and the ERP computation use −0.8 to +1.0 s. Rerun tables/13–17 when the
epoch settings change. The lowest-frequency wavelets can still reach the
epoch boundary. For each visit run workflow 21 after tables/15 with the
corresponding paths file. The EOG contrasts in `eog/valence.csv` use the
theta baseline and measurement windows. Peak-to-peak amplitude is invariant
to baseline subtraction. Check the channel scaling before comparing
amplitudes between recordings. For the other visit also pass `--other-visit`
to workflow 01.

Workflow 05 simulates controlled designs for the overlap pairs in
`fidelity.pairs`. Each participant's oracle and refitted regressions share
the same vector of independent Gaussian trial errors. Run
`workflow/figures/plot_design.py` with the same paths file to plot the
moderate-noise recovery curves and stable trial counts from the grid
and boundaries in `fidelity/`.

Workflow 22 reads `tables/analysis_trials.parquet` and `identifiability/recovery.csv` in each procedure directory under the results
root. Use tables/12 and workflow 03 with matching fitting procedures.
The signed PE simulation uses the first noise draw and expresses the generating
slope in units of the simulated response SD. All designs from a participant
are held out together. Each bootstrap sample repeats the training-fold rank
transforms and model fits. See `exact_design_diagnostics/summary.csv` for the
correlations, predictive scores and paired differences.

Workflow 23 uses the workflow 22 designs and checks the full set of primary
bootstrap draws. It adds post hoc log and rank sensitivities motivated by
heavy-tailed absolute errors. A rank is the fraction of training observations
below a value plus half the fraction tied, with participant multiplicities.
The same training distribution scores the held-out outcome. Results are
in `exact_design_error_sensitivity/`. Classifier AUC uses pooled held-out scores. The
training-prevalence benchmark illustrates the effect of fold-specific intercepts.

Run workflow 24 for each visit after workflows 01 and 21. The output
`eog/theta_sensitivity.csv` compares the session fixed-effects contrast
with joint adjustment for within-session standardized EOG amplitudes and
with a separate upper-tail exclusion. All estimates use the full-session
theta scale.

Workflow 25 reads the procedure-specific tables and workflow 03 summaries
used by workflow 22. It checks the pure cases against workflow 03. For mixed
cases the Gaussian slope marginals match the weighted mean and SD over
participants and simulation draws. Their correlation and the empirical
predictor covariance affect the resulting signal variance. See
`generator_comparison/{draws,selection,recovery}.csv` for all noise levels.
Read the literal model name `null` as text. The selected and matched joint
medians use only draws where the selected model contains the target slope.
The unconditional joint medians use all draws. Recovery intervals quantify
Monte Carlo uncertainty of the median by inversion of a binomial sign test.

Workflow 26 reads workflow 06 and 07 results per fitting procedure. For each
participant design, it compares refitted and oracle PE recovery across
simulations within each covariate assignment. The Spearman correlations in
`trajectory_fidelity/summary.csv` use mean differences across assignments
and bootstrap participants with their four designs together. In workflow 22
the generating and fitted PE are identical, so that comparison uses only
conditioning diagnostics.

Run workflow 25 with `--single-predictors` to write
`generator_comparison/single_recovery.csv`. Each single-predictor estimate
is compared with both generating slopes, including the omitted one.

Workflow 27 uses workflow 10 training events, Study 1 trial features and
the analysis tables and workflow 03 recovery summaries for all four fits.
It fits valence random slopes by REML on within-person standardized trials
and checks the random-intercept boundary. See `calibration/estimates.csv`
for profile intervals, `comparison.csv` for the three benchmark levels
and two calibrations on the same 46 designs, and `recovery.csv` and
`selection.csv` for all calibrated generators. Both calibrations allocate
the specified share of slope variance to symptoms. The separate Study 1
reliability simulation draws marginal Gaussian slopes on Study 1 trials.
The split-half estimates in `reliability.csv` include observed values,
simulation means and Monte Carlo SEs, and quantiles across draws.

### Punishment PE coupling at FCz

Workflow 28 reads ds003474 events and scores, the trial and hierarchical
behaviour tables, retained epoch files and dropout flags. Run from the
repository root with the configured paths and the package on the search path.

```sh
python workflow/28_punishment_coupling.py --stage fit --workers 12
python workflow/28_punishment_coupling.py --stage epochs --workers 4
python workflow/28_punishment_coupling.py --stage summary
```

Outputs are in `results/punishment_coupling/`. The feedback history follows
STEP1 of the dataset scripts. A binary key immediately before feedback
and a training stimulus within four events before that key define a choice.
Repeated markers can satisfy this rule. Their status as additional learning
trials is uncertain. The second history uses the first feedback per stimulus
and the current response rules. Both histories precede EEG rejection.
The ledger retains ambiguous sequences and zero-based feedback row numbers.

The model functions, numerical constraints and starting points from the
study are unavailable. Workflow 28 reconstructs the published ten-start
simplex procedure with the choice model in this package. It uses an
unclipped logistic likelihood, a central start and nine random starts
with the ranges and tolerances in `choice_fit`. The seed sequence includes
participant number and model code. Open logit and directly bounded rates
share natural starts and positive softplus gain. Their search geometry
differs. The best finite solution can fail to converge or fit worse than
the nested common-rate solution. See `starts.parquet`, `fits.parquet` and
`trajectory_comparisons.csv`. The STEP3 summaries use 2k − 1 as the penalty
and twice the mean likelihood gain with a one-df chi-square reference.
Conventional AIC is a separate column. Neither summary changes model
selection in the main workflow.

For Cavanagh et al. (2019), doi:10.1162/cpsy_a_00024, Figure 3C, the target
is the arithmetic mean of 51 trialwise Spearman correlations of punishment
PE magnitude with voltage at 276 through 376 ms. Zero magnitudes remain.
A constant variable invalidates the affected correlation and any mean
containing it. Midranks handle ties. The 3- and 20-trial rules describe
eligibility only. Endpoint difference coupling uses 376 minus 276 ms.
All estimates use the current artifact handling and 20 Hz low-pass after
0.5–100 Hz preprocessing. The study's 0.1 Hz high-pass, historical component
decomposition and rejection masks could not be recovered. The code and
paper baselines are −300 to −200 and −200 to 0 ms, respectively.

The matched set uses common participant and feedback marker keys.
`associations.csv` reports elevated-group Spearman tests, participant
percentile intervals and two-sided permutation tests conditional on fitted
trajectories. The total-BDI sensitivity refits the linear regression of
raw STAI on total BDI within each bootstrap before correlating residuals
with coupling. The cognitive and affective scores required for the study's
adjustment are unavailable. The sensitivity cannot establish specificity.

### Common-rate initialization sensitivity

Run `python workflow/29_nested_learning.py --workers 6` after workflow 28.
For each participant and ML variant, compare the ten-start result with the
common-rate solution embedded in the dual model and one additional simplex
from that point. Keep the minimum finite negative log likelihood. The
embedded candidate uses natural coordinates so transform rounding cannot
invalidate nesting. An inverse temperature rounded to the softplus floor
uses a finite starting coordinate that returns the same floating-point gain.
Convergence of the added search does not guarantee a global optimum.

`results/punishment_nested/` contains separate estimates and associations.
See `diagnostics.parquet` for the three objective values, extra start and
termination, selected fit, parameter changes and pre-rejection punishment
rank agreement. `selected_success` for an embedded solution refers to the
common-rate fit. The ERP analysis uses the same retained markers as workflow 28.

Workflow 30 (`python workflow/30_rate_transfer.py`) checks reciprocal
initializations for source histories whose two dual-rate NLLs after workflow
29 differ beyond the fit tolerance. Both transfers use the same incoming
fits. At exact learning-rate endpoints use the nearest interior float for
open coordinates. Retry a nonconvergent open fit once. Results go to
`results/punishment_transfer/`. A transferred candidate inherits its
donor’s convergence flag. Extra simplex termination is recorded separately.

### Within-punishment diagnostics

After workflows 28–30, run the following stages. The fidelity stage reads
the saved hierarchical behavioural repetitions without fitting new choices.

```sh
python workflow/31_punishment_diagnostics.py --stage markers --workers 4
python workflow/31_punishment_diagnostics.py --stage fidelity --workers 4
python workflow/31_punishment_diagnostics.py --stage summary --workers 4
```

In `results/punishment_diagnostics/`, `markers.csv` and `support.csv` give
whole and half values on common participant and feedback keys. The fits are
the source-history open-rate ML fit, the common-initialization and reciprocal
transfer sensitivities, and hierarchical inference on the current history.
The code baseline is primary. The paper baseline and endpoint difference
are separate comparisons. For adjusted ERP coupling, regress midranks of
both variables on midranks of training order within each portion.

`reliability.csv` gives uncorrected and Spearman–Brown estimates with
participant percentile intervals. Splits omit the last punishment trial
when the count is odd. Eligibility requires three observations per half
(four for adjusted ranks). The overall rule adds a whole-marker minimum
of 20 before splitting. The per-half rule requires 20 in each half.
Neither establishes adequate reliability. Whole and half SDs use the
same eligible participants. All includes one person without symptom scores.
`associations.csv` separates raw STAI from the total-BDI residual proxy.
Permutations of the proxy association hold symptom residuals fixed.
They do not provide a general covariate-adjusted randomization test.

STEP2 power uses the 50-point logarithmic grid and one-based bins 19–27
at FCz, including the bin above 8 Hz. Concatenate the current retained
epochs in order, cropping each to [−2, 2) s. Use the complex Gaussian
wavelet without mean subtraction or normalization and average the 909
raw-power rank correlations over 200–400 ms inclusive. The historical
epoch list is unavailable. `wavelet_bounds.csv` bounds the possible
contribution of adjacent epochs relative to the smallest observed wavelet
amplitude. The separate scalar uses the existing 4–8 Hz pooled-baseline
dB trial feature, which averages before ranking.

`fidelity.csv` uses every simulated punishment trial with its training
index. Partial Pearson removes linear trends from both Q vectors. Partial
Spearman removes ranked order from both rank vectors. `repetitions.csv`
and `fidelity_summary.csv` summarize participant medians and counts within
each repetition before computing Monte Carlo SEs across repetitions.
Ties count observations beyond the distinct values. Low and tiny SD flags
exclude constants and never exclude a nonconstant predictor from analysis.

### Recovery of waveform coupling

Run `python workflow/32_waveform_recovery.py --workers 6` with the empirical
waveforms, transferred choices and saved hierarchical repetitions available.
Use `--timing` for a complete batch of each design without writing results.
The seed sequence uses the configured seed, exact-design indicator, outer
index and first draw of the batch. Batch size therefore affects the stream.

The calibration projects code-baseline FCz voltage on a constant profile
(the 51-sample mean in µV). REML estimates a random native-Q slope and
fixed slopes for Q and linear training position. Within-person centring
removes one dimension per person. The residual degrees of freedom are
sum(n_i − 1) − 2. SD intervals use a one-parameter profile likelihood
cutoff. The fixed mean uses a normal GLS interval conditional on fitted
variance components. Separately, OLS residuals from intercept, Q and time
at each sample give equally weighted participant correlation matrices and
one RMS residual SD per participant using n_i minus design rank. Tiny
negative eigenvalues are clipped and the diagonal restored to one.

For person i and trial j the signal is beta_i times centred Q_ij times
the unit-RMS sustained or antisymmetric ramp profile. The slope in µV per
unit Q has the fitted mean and SD. Its standardized deviation is rho times
STAI (scaled to unit population variance in the 46 designs) plus an
independent standard Gaussian times sqrt(1 − rho²). The association of
0.40 is illustrative. Errors are Gaussian, independent across trials and
people, correlated across time with equal marginal variance within person.
The doubled-noise setting doubles SD. Training trends enter calibration
only. No fitted behavioural design is assumed to be empirical truth.

At a sample with means m and noise SD s, the expected rank of trial i is
1 + sum over j unequal to i of Phi((m_i − m_j)/(sqrt(2) s)).
Use fixed predictor midranks and the untied response rank norm. This yields
a finite-design expectation conditional on the generating slope. Opposite
ramp samples cancel exactly. A constant target has undefined correlation.
Sign agreement uses nonzero targets only.

In `results/punishment_recovery/`, `calibration.csv`, `scales.csv` and
`factor.npy` describe the calibration. Multiply the factor by its transpose
to recover the temporal correlation. `draws.parquet` and `summary.csv`
separate exact designs (paired noise and slopes across methods) from
trajectories (same simulated EEG scored with both predictors). Expected
denotes the oracle reference for trajectories. Own denotes expectation
using the estimation predictor under the same generating mechanism.
Bias and RMSE are within-draw participant summaries. MC SEs use independent
draws for exact designs and the 20 behavioural means for trajectories.

Workflow 01 writes primary marker reliability by BDI cohort and for the full
EEG sample to `reliability/ds003474_cohort_reliability.csv`. Use
`--cohorts-only` to generate just that table from the cached trial inputs.
The summary includes eligible participants, per-half trial counts, paired
bootstrap intervals and between-participant full-session marker SDs.

Workflow 16 adjusts scalp-channel p-values separately for STAI and BDI over
the 60 scalp electrodes. Plot the two exploratory maps with
`workflow/figures/plot_symptom_topography.py --paths config/paths.yaml`.
Workflow 17 retains both transfer scorings and skips alternate test families
when their inputs match the corresponding first-response tests.
