* **A run starved of time names the budget that fits, and a dead trial names its exit code.**
  The first-chunk refusal (`scmle.pipeline.stages.training.starved`) now
  also fires when every first trial failed for want of time (the trial
  window closed, or the hard time ceiling killed it), not only when every
  one was skipped, so a loaded run ends with the `BlockedError` naming the
  smallest budget that fits instead of "all trials failed". The markers
  are `scmle.runtime.limits.CLOSED` and `CEILING`, the texts the runtime
  writes. `budget.Reserve.smallest(prepared)` scales measured preparation
  to each budget it searches by the estimate's growth from the run's
  budget (never below what was measured): preparation's share-capped parts
  grow with the budget, so holding it fixed named a budget the retry did
  not fit (gina at 30 s with preparation twice the estimate named 64 s,
  where preparation grows to 50.1 s and the run is refused again). A trial
  process whose result pipe closes as it dies now reports
  `trial process died (exit code N)`, as the polling branch did, so an
  outside kill (-9) and a crash (-11) can be told apart. The SOTA
  diagnostics read the leaderboard's `seconds` column.
