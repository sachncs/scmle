* **The bootstrap interval resamples every task type, and a series is resampled in widened circular blocks.**
  Breaking: `bootstrap.draw` draws circular blocks for a series (every row
  equally often; moving blocks under-sampled both ends) and takes an
  optional `block` length; the new module `scmle.evaluation.resampling`
  holds the blocks (`circle`, `fixed`, `length`, `influence`, `choose`,
  `widen`, `student`, `expand`, `separate`, `attempt`).
  The prediction cache (`bootstrap.Cache`) now copies the model's role
  attributes (`event_column`, `query_column`, `treatment_column`,
  `target_columns`, `value_column`), holds two-column predictions, and
  answers `predict_survival` by asking the model once per distinct row;
  `align` keeps the role columns, and a group bootstrap gives each drawn
  copy of a ranking query its own label. Before, every survival, ranking,
  uplift, multilabel, multioutput and forecast metric failed inside the
  bootstrap (the 19 C3 scenarios liberal at coverage 0); a 100-trial pilot
  of each now gives an interval in every trial (none refused, for example
  survival c_index 94 and ibs 97, multilabel hamming 94, forecast mase 94
  and smape 98 of 100).
  A series is now drawn in circular blocks of `max(sqrt(n), Politis-White
  length of the metric's jackknife influence series)` rows, and the
  interval's half-widths are scaled by `sqrt(n / (n - l))` (the circular
  block variance of a mean is `sigma^2 / n (1 - l / n)`) and by
  `t_(b-1) / z` for `b = n / l` blocks. The goal's suggestion of longer
  blocks was measured and rejected: on the C3 worlds longer blocks narrow
  the percentile interval, and Politis-White alone (median 1 to 4 rows)
  lowered rmse coverage. Paired 400-trial pilots (same trials, not
  stored): temporal_binary f1_macro 361 -> 378 (0.9025 -> 0.945),
  temporal_multiclass balanced_accuracy 373 -> 389 (0.9325 -> 0.9725,
  whose exact lower bound 0.951 is above 0.95, so conservative at this
  count), temporal_regression rmse 369 -> 377 and mae 370 -> 383. A temporal
  report adds `block_length`. The widened interval is clipped to the
  metric's range (`resampling.RANGES`, which replaces `bootstrap.RANGES`
  and also bounds the studentized interval; `expand` takes the metric
  name), so a near-perfect accuracy cannot get an upper bound above 1 nor
  an error a lower bound below 0; Qini, uplift at 30 and plug-in metrics
  have no fixed range and are not clipped. Not fixed: binary_rows f1_macro under row
  resampling covered 371 of 400 (0.9275) in the same pilot.
* **The label metrics get a studentized bootstrap interval, and a zero-width interval at a metric's bound gets the exact zero-failure bound.**
  Accuracy, balanced accuracy, F1 and macro F1, resampled by rows or
  groups, now get the bootstrap-t interval that ROC AUC and RMSE have, with
  a delta-method standard error clustered by unit (`resampling.harmonize`,
  `average`, `match`, `balance`, `apportion`). The threshold is the
  model's, fixed before the bootstrap, so given the cached labels each
  metric is a smooth function of means (a mean, a ratio of means, means of
  ratios) where the bootstrap-t is second-order accurate and the
  percentile interval only first-order (Hall, 1988). Paired 400-trial C3
  pilots (trials 0..399, not stored), percentile -> studentized:
  binary_rows f1_macro 376 -> 383 (0.94 -> 0.9575, Clopper-Pearson 95
  percent [0.933, 0.975]), f1 387 -> 387, accuracy 386 -> 388,
  balanced_accuracy 378 -> 381; multiclass_rows f1_macro 374 -> 378,
  accuracy 376 -> 378, balanced_accuracy 378 -> 378; binary_groups and
  multiclass_groups 372..389 -> 377..389. At the planned 1,786 trials every
  row-world label metric is nominal (1,686..1,713 covered, 0.944..0.959;
  binary_rows f1_macro 1,704, family bounds [0.934, 0.970]). The earlier
  pilot's 371 of 400 for binary_rows f1_macro did not reproduce on current
  code (376 with the percentile interval). Smooth probability metrics (log
  loss, PR AUC) keep the percentile interval.
  A bootstrap whose every resample scores the metric's best or worst value
  gave a zero-width interval: ranking mrr (15 queries, nearly all at
  reciprocal rank 1, true MRR 0.993) covered 35 of 200. Such an interval is
  now the exact zero-failure bound, `1 - 0.025^(1/K)` of the range for K
  independent units (`resampling.edge`), which covered 200 of 200
  (conservative). Breaking: `bootstrap.rank` and `bootstrap.square` moved
  to `resampling`; `bootstrap.expose` takes the positive class.
  Pilots of the not-yet-piloted surfaces, 200 trials each (percentile,
  Clopper-Pearson 95 percent): survival td_auc 191 [0.916, 0.979]; ranking
  ndcg 184 [0.873, 0.954], map 187, precision_at_10 183 [0.867, 0.950],
  recall_at_10 182 [0.862, 0.946]; uplift qini 188, uplift_at_30 193;
  multioutput r2_mean 188, mae_scaled 191.
