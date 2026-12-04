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
