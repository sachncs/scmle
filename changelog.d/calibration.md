* **C3 calibration covers the sequential, online and bound surfaces it listed as not measured.**
  Twenty-one scenarios join the simulation-based calibration registry, in
  `benchmarks/evidence/worlds.py`: the bootstrap interval for
  mae, r2, log loss and accuracy; the DiD event-study coefficients and their
  joint Wald test, and the relative-magnitudes set under a linear
  differential trend; the RD effect at each bandwidth multiple; hierarchical
  and continuous-treatment parameter intervals; the sequential-IPW
  sustained-treatment contrast; e-LOND, LORD++ and SAFFRON FDR; the betting,
  mixture, confidence-sequence and comparison monitors; the anytime bound;
  the conditional leakage test; and the screen's skill and purity bounds.
  The skill bound is judged against the population skill of the fold fits
  it bootstraps, not the oracle R^2, which the cross-fitted skill falls
  short of.
  `NOT_MEASURED` keeps only bootstrap metrics beyond those four, multiclass
  log loss and block resampling. A `Rate` built with `exact=False` records
  `promise: bound` for guarantees that are one-sided by construction (Ville,
  FDR, worst-case sets, Clopper-Pearson); a conservative rate there is
  `accepted` and reported apart in the summary, while a liberal one still
  fails. The stored `calibration.json` is stale until it is rewritten.
* **C3 calibration measures every bootstrap metric of the row tasks, multiclass log loss, and rmse and binary ROC AUC under block resampling; the package is split.**
  Breaking: `benchmarks/evidence/calibration.py` is now the package
  `benchmarks/evidence/calibration/` (`checks`, `intervals`, `effects`,
  `resampling`, `scenarios`, and the package itself for running, storing and
  deciding; every module under 800 lines). `python -m
  benchmarks.evidence.calibration` and `calibration.json` are unchanged;
  the registry and judgements are no longer attributes of the package
  (`scenarios.SCENARIOS`, `scenarios.NOT_MEASURED`, `checks.Rate`, ...),
  `worlds.measure` moved to `calibration.resampling.measure`, and the
  bootstrap scenarios are named `bootstrap.<world>.<metric>`. Eleven
  pre-registered scenarios join the registry (`resampling.WORLDS`): the
  binary `pr_auc`, `f1`, `f1_macro` and `balanced_accuracy`; the multiclass
  `log_loss` (its default), `roc_auc_ovr`, `accuracy`, `balanced_accuracy`
  and `f1_macro` on a three-class softmax world; and block resampling for
  `rmse` and binary `roc_auc` on stationary AR(1) series of correlation
  0.5, where a trial whose report does not say `blocks` stops the
  measurement. `NOT_MEASURED` keeps one entry: the bootstrap metrics of the
  survival, ordinal, ranking, multilabel, multioutput, forecast and uplift
  tasks, group resampling for any metric but binary ROC AUC, and block
  resampling for any metric but rmse and binary ROC AUC (derived from the
  temporal scenarios in `scenarios.BLOCKED`), so the row stays `partial`. The family grows from 93 to 104 checks. The
  `sequential.contrast` refusals were diagnosed: 27 of trials 0..399 (6.75%)
  are refused by the product's positivity check
  (`sequential.weighting.overlap`), and in 25 of them every true propensity
  lies inside the declared `[0.01, 0.99]` support (most above 0.02); the
  fitted propensities of extreme covariates leave it. The refusals are the
  product check's, not the world's, and count against the product: the
  scenario's coverage is about 0.89 with them (356 of 400), 0.954 among the
  accepted trials (356 of 373). The stored `calibration.json` is stale until
  it is rewritten.
* **C3 calibration pre-registers a bootstrap world for every stock metric of every task and unit, and sequential IPW gains opt-in Crump trimming.**
  Breaking: `resampling.simulate` returns `(features, target, groups)`,
  `scenarios.METRICS` is derived (`resampling.METRICS`, every stock
  binary, multiclass and regression metric under rows, groups and blocks
  except `resampling.DEFAULTS`), and `scenarios.BLOCKED` is gone. Six new
  worlds join `resampling.WORLDS` (`regression_groups`,
  `multiclass_groups`, `binary_groups` for its non-default metrics, and
  `temporal_multiclass`), and the new module `targets` holds one world per
  survival, ordinal, ranking, uplift, multilabel, multioutput and forecast
  task, scored on a fixed `Predictor` and run through `suite.run` as the
  product runs it: 49 new bootstrap scenarios in all. A 400-trial pilot
  (not the planned 1,786; not stored) found every survival, ranking,
  uplift, multilabel, multioutput and forecast trial refused by the
  product: the bootstrap's prediction cache drops the role attributes
  (`event_column`, `query_column`, `treatment_column`) and cannot hold the
  two-column predictions of the multi-target and forecast tasks, so those
  19 scenarios are liberal at coverage 0. `temporal_binary.f1_macro`
  (0.890) and `temporal_multiclass.balanced_accuracy` (0.905) are liberal
  under blocks; the other 25 new row-task scenarios and the three ordinal
  ones are nominal at the pilot's power. `NOT_MEASURED` now names only the
  units the other tasks' worlds do not run. `sequential.Config` takes
  `trimming="crump"` (default `"none"`, unchanged, and not written to the
  policy record): subjects whose fitted denominator propensity in any
  period leaves that period's Crump et al. (2009) band are dropped before
  the fit (`weighting.trim`, `weighting.CRUMP`), recorded under the
  estimation's `trimming` diagnostics and limitations. The 0.968 coverage
  first measured for the new `sequential.trimmed` scenario came from a
  variance that ignored propensity estimation and hid a bias from
  trimming on later periods' propensities; trimming now acts on the first
  period only, and its pilot (0.884, liberal) is in
  changelog.d/propensity.md.
