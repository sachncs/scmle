* **Sequential regime means are cross-fitted AIPW (doubly robust); positivity refuses only beyond the propensity fit's sampling error.**
  Breaking: `sequential.Estimator` now estimates each regime mean with the
  sequential augmented inverse-probability-weighted estimator (Bang and
  Robins 2005) in the new module `sequential.augmentation`. Each period
  has a least-squares outcome model on the covariate history of the
  regime's followers, iterated backwards from the final outcome, and the
  next period's model's residuals, weighted by the inverse chance of
  following the regime, correct it. Every propensity and outcome model is
  cross-fitted over `augmentation.FOLDS = 5` folds seeded by
  `Config.seed`. The weights are normalised to mean one over the followers
  and capped at `Config.weight`. The standard errors and the 2 by 2
  covariance come from the influence function, not from the HC3 sandwich
  of the inverse-weighted mean. The estimand is unchanged: the contrast of
  the two static regimes' mean outcomes. `Estimate.weights` and
  `Estimate.ess` still report the full-sample capped stabilized weights.
  Breaking: `weighting.overlap(covariates, propensity, period, minimum,
  periods)` refuses a period only when some subject's fitted logit lies
  outside the support's logit by more than `z` standard errors. The
  standard error is `sqrt(x' H^-1 x)`, and `z` is the normal quantile of
  `weighting.SUPPORT / (2 n periods)`. `SUPPORT = 0.001` is the chance of
  a refusal when every true propensity lies inside the support. It is set
  below a fifth of one Monte Carlo standard error of the 1,786-trial
  coverage check. `overlap` returns the number of subjects outside the
  support but within that error. The earlier rule refused on any fitted
  value outside `[clip, 1 - clip]`: 120 of 1,786 `sequential.contrast`
  trials, 113 of them with every true propensity inside.
  `weighting.confound` moved from `estimator`. `accumulate` returns the
  per-period overlap counts in place of the fitted models, and `compare`
  takes `cumulative` alone. `weighting.referee` is removed;
  `augmentation.audit` recomputes the AIPW means by a scalar path.
  `sequential.sandwich` remains but the estimator no longer uses it.
  Record keys are unchanged, with these exceptions. `diagnostics.method`
  is now `cross_fitted_sequential_aipw`. `diagnostics` gains
  `outcome_model`, `cross_fitting.{folds, seed}` and
  `positivity.{clip, level, outside_within_error}`. `limitations` gains
  `positivity`, and the text of `limitations.uncertainty` and of
  `limitations.unsupported` changes. The reference record's `method` is
  now `independent_scalar_augmented_regime_means`. The regime and
  contrast values change.
  Calibration pilot at the planned 1,786 trials (not written; refusals
  count against the product). `sequential.contrast` covers 1687/1786 =
  0.945 (family-level Clopper-Pearson 0.923-0.962) with 0 refusals; it
  covered 1562/1786 = 0.875 with 120 refusals before. `sequential.trimmed`
  covers 1695/1786 = 0.949 (0.928-0.966) with 0 refusals. Over 800
  untrimmed panels the contrast is unbiased (mean 0.997 against 1.0). The
  root mean square of the reported standard errors is 0.99 of the
  estimates' spread. The correlation of the error with the standard error
  falls from -0.58 to -0.11.
