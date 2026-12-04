* **A forecasting run's backtest keeps the time budget and records when it stops early.**
  The rolling-origin backtest a forecasting `scmle run` takes before
  opening the test set refitted every family at each `validation.folds`
  origin without asking the governor, so it could overrun the budget
  silently. It now asks before each origin (`examination.pace`): the next
  origin is estimated as the slowest so far times `cost.FIT_MARGIN`, and it
  starts only if it ends before the run's end less the selected refit and
  the packaging reserve. When time runs out the backtest stops there, the
  stop is recorded as skipped work, and `rolling_backtest.json` says so:
  `planned` origins, the `origins` scored, `halted` (why) and
  `complete: false`; stopped before any origin, every error is null and
  `best` is null. `forecasting.backtest` and `forecasting.run` take the
  check as an optional `check` argument; `scmle backtest` passes none and
  always runs every origin. Breaking: `Backtest` has two new fields,
  `planned` and `halted`, and `Backtest.best()` returns None when no origin
  was scored.
