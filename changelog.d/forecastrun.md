* **A forecasting run backtests the forecast families from rolling origins.**
  `Project.run` with task forecast now runs the same rolling-origin
  backtest as `scmle backtest` (`scmle.evaluation.forecasting.run`) once
  the selection is frozen: seasonal naive, exponential smoothing and lag
  boosting, each refitted at `validation.folds` origins and scored
  `data.horizon` rows ahead on the raw rows (before the future-value
  targets cut the last horizon). The result is reported under the new
  `rolling` key of `evaluation.json` (null for other tasks) and written to
  `diagnostics/rolling_backtest.json`; it is evidence on the families,
  never used for selection. Breaking: a forecasting run on a panel too
  short for the origins (`forecast.origins`), or on which a family cannot
  learn before an origin (`forecast.gather`), is now blocked with
  `BlockedError` instead of completing without a backtest. The backtest
  runs at the start of the assessment stage, before the locked test set is
  opened, so a blocked run leaves the test set sealed and can be resumed.
