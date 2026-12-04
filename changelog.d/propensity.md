* **Sequential IPW intervals propagate propensity estimation (M-estimation sandwich); Crump trimming acts on the first period only.**
  Breaking: the regime and contrast standard errors of
  `sequential.Estimator` are now the sandwich of the stacked estimating
  equations (Lunceford and Davidian 2004): every period's numerator and
  denominator logistic score, and each regime's weighted mean. The new
  module `sequential.sandwich` (`Fit`, `propagate`) gives each subject's
  influence on both means; a subject whose weight is capped has none
  through the propensities, and the cap and a trimming rule's kept subjects
  are treated as fixed. The contrast variance is now `var_t + var_c -
  2 cov` (the means share the models, so their covariance is not zero);
  the old `covariance.sum()` was only right while the covariance was zero.
  `accumulate` also returns the fitted models, `compare` takes
  `(cumulative, fits)`, `restrict` uses the new `select`, and the
  regression ridge is the named `weighting.RIDGE`. The limitations no
  longer say propensity uncertainty is not propagated.
  Over 300 `worlds.regimes` panels the mean reported standard error over
  the contrast's standard deviation was 1.23 (trimmed) and 1.19
  (untrimmed) before and is 0.95 and 0.92 now.
  Breaking: `trimming="crump"` now trims on the first period's propensity
  alone (`estimator.select(matrices, policy)`; the trimming record has one
  threshold). Trimming every period's propensity, as before, selected on
  earlier treatment, because a later propensity depends on it: the
  contrast averaged 0.80 against the truth 1.0 over those panels, a bias
  the old, too-wide interval hid (0.968 coverage). Trimming on the first
  period averages 1.02 and covers 0.933 (300 panels, clip 1e-4). Later
  periods' positivity is left to the weight cap and the clip refusal, so
  trimming no longer rescues every panel the default refuses, and the
  limitations say so.
  Calibration pilot at the planned 1786 trials (not written): refusals
  count against the product, and both scenarios are liberal.
  `sequential.trimmed` covered 0.884 (0.854 to 0.909), with 97 refusals
  for second-period positivity; 0.934 of the accepted trials.
  `sequential.contrast` covered 0.867 (0.836 to 0.894), with 120
  refusals; 0.929 of the accepted trials.
