* **`scmle backtest` compares the forecast families on a series file, and both backtest gates have a real-data injection.**
  The new command reads a CSV or Parquet series (`--target` over `--time`,
  one series per `--group` value) and runs the rolling-origin backtest of
  `scmle.evaluation.forecasting.run`: seasonal naive, exponential smoothing
  and lag boosting, each refitted at `--folds` origins (one horizon apart,
  or `--rolling-horizon` rows of the table apart) and scored
  `--horizon` rows ahead. It logs each family's MASE and its one-sided
  Wilcoxon p-value against the baseline, and writes the whole backtest as
  JSON with `--output` (`Backtest.serialize`, undefined errors as null). A
  series too short for the origins (`forecast.origins`), or a family that
  cannot learn before an origin (`forecast.gather`), exits 2. The C1
  real-data part now plants both on the daily mean price of the OpenML
  42731 house sales through the command: 93 origins four days apart
  (374 days needed, 372 held) and five origins 85 days apart (the oldest
  leaves the boosted family 27 rows for its first step, below the 40 of
  two leaves). A forecasting `scmle run` now backtests too; see
  changelog.d/forecastrun.md.
