* **The characterization goldens record the `rolling` key of `evaluation.json`.**
  `tests/fixtures/run_goldens.json` is regenerated for the binary,
  multiclass and regression runs: each `evaluation.json` now carries
  `rolling` (null outside a forecast), the rolling-origin backtest added by
  9e1178d7 (`feat(forecast): run the rolling-origin family backtest in a
  forecasting run`). No other file, key, type or headline metric changed.
