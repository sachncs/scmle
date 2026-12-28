* **Breaking: a sequential policy always records its trimming rule, so older stored sequential estimations are now refused.**
  `sequential.Config.encode` always writes `trimming` (`"none"` by
  default). Every default policy digest therefore changes, and
  `sequential.Estimation.read` refuses an estimation written before this
  change with a canonicalization mismatch; such estimations are not
  migrated. Period labels of Python `datetime` values are now ISO 8601
  with a `T`, as the longitudinal labels already were. Names that moved
  were renamed with no alias: the parameter estimation covariance options
  are `scmle.evaluation.parameter_estimation.covariance.Independent`,
  `Heteroskedastic` and `Clustered`, `estimate.Doubly` is `robust.Robust`,
  `continuous.Equations` is `continuous.Dose`,
  `shift_weights.Ratios.kish` is `sequential.weighting.Weights.kish`, and
  `sentinels.Dictionary` no longer takes `kind=`. `docs/RENAMES.md` lists
  every name the Wave B super-round 4 refactor moved.
