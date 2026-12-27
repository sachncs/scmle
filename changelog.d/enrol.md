* **Breaking: the pinned metric registration and forecast backtest functions are methods.**
  `scmle.evaluation.metrics.register(name, score_function,
  greater_is_better, task_types, response_method, replace)` is
  `metrics.CATALOG.enrol(name, function, maximize, kinds, method, replace)`
  on `metrics.Repertoire`, and `scmle.evaluation.forecasting.backtest`,
  `run`, `origins`, `contenders` and `spacing` are `Backtest.roll`,
  `Backtest.run`, `Rolling.origins`, `Spec.contenders` and `Spec.spacing`.
  The old names are removed with no alias; `docs/RENAMES.md` lists every
  name the Wave B super-round 3 refactor moved.
