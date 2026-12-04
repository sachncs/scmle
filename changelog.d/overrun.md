* **Diagnostics after the final evaluation run under a hard deadline, so one stuck unit of work can no longer overrun the budget.**
  The diagnostic suite read its deadlines cooperatively, between units of
  work, so one unit that ran long was never interrupted. Under CPU
  contention (24 busy processes on 12 cores) a single gradient-boosting
  fold of adversarial validation ran 161-184 s past a 3-10 s share. That
  made semeion take 190.9 s against a 30 s budget, and philippine 213.8 s,
  194.8 s of it in `FinalEvaluationStage`. Under hard enforcement (the
  default) the evaluation data and the diagnostics are now sent once to a
  served process (the new `scmle.runtime.deadline.Server`). Each
  diagnostic's `compute` runs there (`summary.Remote`), and is killed once
  it has run `diagnostics.MARGIN` times its share plus `STALL_SECONDS`
  (0.65 s, about three times the largest such overrun over 45 diagnostics
  that ended by themselves), and never later than the suite's end. A cut
  diagnostic reports `skipped` with the reason, recorded as `budget.skipped`;
  the diagnostics before and after it still report. Under the same load
  semeion now ends at 29.8-29.9 s and philippine at 30.0-30.1 s, and the
  suite ends within 0.07 s of its end (the slack is `limits.SLACK_SECONDS`,
  0.2 s). The served process is started in the background, with the
  state sent after it starts, so its start-up (about 3 s under that load)
  is bounded by the same deadline. If the data cannot be pickled, the suite
  runs in-process as before, under cooperative deadlines only, and says
  so. Cooperative enforcement keeps the in-process suite. The served
  process adds about 0.6 s to the suite at idle, inside its own allowance.
  `limits.prepare` now builds the multiprocessing context both supervisors
  start from.
