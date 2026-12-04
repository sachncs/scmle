* **Wide-table preparation: per-column association 2-3x faster with identical scores, and the label-noise check prices the columns it bins.**
  `describe` scores each feature's target association with a small tree per
  column, and the per-group value count and the tree's per-call validation
  cost more than the fits. `determinacy` and `stump` now live in the new
  `scmle.data.profiling.purity`. They count classes in one contingency table
  and count the tree's in-sample hits from the leaf `predict` reads.
  Numeric moments call each statistic directly, without going through
  `agg`. On 29,019 columns of 12 wide C14 tables and 484 columns of 28
  narrow ones, every statistic, association and missingness association
  is equal to the old one bit for bit. The CPU time of the association
  loop fell from 78 to 36 s on arcene and from 45 to 22 s on christine
  (load average 30-40). Breaking: `columns.determinacy`, `columns.stump`
  and `columns.TREE_LEAVES` moved to `purity`.
  `label_noise.cost` gains `COLUMN_SECONDS` (2.5e-4 s per column) for the
  binning each fold does per column. Without it the model predicted 3.81 s
  for arcene's 80 x 10,000 check, which took 5.37 CPU s, so its bound did
  not hold. With it the measured-to-predicted ratio is at most 0.89 on
  arcene, Bioresponse, christine and amazon_commerce_reviews. It also
  changes the rows a narrow table checks wherever its allowance binds: 6
  of 100 (table, budget) pairs of the first-round C14 tables, by at most
  7 % of the rows (segment at 30 s, 647 to 637).
  On a wide table the per-column term alone can use up the check's
  allowance. arcene (10,000 columns, binary) affords 0 rows instead of 61
  at 60 s and 25 instead of 95 at 90 s, so between about 49 s and 112 s it
  would have been skipped where it used to run. The old runs only fit
  because the model underpriced them: 80 rows of arcene took 5.37 s
  against a 3 s allowance. Instead, when 50 rows of every column do not
  fit, the check now runs on a seeded sample of the columns. That is the
  most columns whose 50 rows fit, found by the new `label_noise.plan`.
  `profiler.noise` prices that same plan. The check is skipped only when
  50 rows of a single column do not fit. Breaking: the label-noise
  evidence's `sample_bounds` gains `input_columns` and `columns_checked`,
  and `sampled` is also true when columns were sampled. Bioresponse and
  christine still check every column, about 70 fewer rows at each budget.
