# Resampling and numerical reproducibility

The draw unit, integer width and order of calls are part of each analysis.
In `stats.bootstrap_indices`, passing a seed starts a stream. Passing a
generator advances it. Reuse the returned array for paired estimates.
A change in integer width changes how the generator consumes random bits.

| Analysis | Draw order |
| --- | --- |
| 01 and 04, ds003474 | One int16 replicate-by-participant array for the full sample, shared across markers and paired differences. Each smaller conditional subset restarts the subset seed with native integers. |
| 01, ds004532 | Restart the session seed for each primary split. The feature analysis advances one generator and shares the indices across paired features within each split. |
| 01, fixed counts | Draw without replacement, permute, then halve each pool. Negative precedes positive for ds003474 and positive precedes negative for ds004532. |
| 08 and 18 | Restart the session stream at the configured seed plus comparison index. Sign flips use a separate seed and replicate-by-session signs. |
| 09 | Draw signs in cluster-by-replicate blocks. The least-squares fit uses binary integers mapped to signs. The formula fit uses choice from −1 and +1. |
| 11 | Separate generators for rank-residual permutations and participant resamples. |
| 12 and 13 | Choice signs in cluster-by-replicate blocks. |
| 14 | Draw the entire replicate-by-cluster sign matrix before batching. Pairs resampling draws a participant vector per replicate. |
| 15 | Each association advances the same generator through permutations and then participant resamples. |
| 16 | Separate permutation and bootstrap streams advance across specifications in order. |
| 17 | Permutations, participant resamples and mediation draws use separate seeds with test ordinals. |

Indices use native integers unless specified. Seeds, batch sizes and counts
are in `config/analysis.yaml`. The fitted values depend on floating-point
reduction order, even when estimators are mathematically equivalent.

- Session point correlations use inner products. Participant correlations
  and replicate arrays use row sums. The study-specific denominator guards
  apply before the Spearman–Brown correction. Both scalar and batch ICC
  estimates use the same mean squares.
- Pass explicit interval probabilities for feature and conditional estimates.
  Other central intervals derive their tails from the confidence level.
  The lower tail computed by subtraction differs from literal 0.025 in
  binary arithmetic. Fixed-count summaries retain each study's median
  reduction (central quantile for ds003474 and median for ds004532).
- Within-session prediction uses grouped column means. Absorbed fits use
  array means. Session contrasts solve the normal equations with dummy
  intercepts. Absorbed models multiply by the inverse cross-product.
  Participant models use matrix least squares or the formula pseudoinverse
  with clustered covariance. Count subsampling fits valence outcomes together.
- Text identifiers and event labels preserve empty strings. Cached refits
  and trajectories use round-trip CSV parsing. Trial CSV files use the
  standard numeric parser. Numerical library threading can affect final
  interval digits, so compare runs with identical thread settings.
