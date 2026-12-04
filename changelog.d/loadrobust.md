* **End-to-end tests that train with a small time budget survive a loaded
  machine without checking less.**
  `tests/budget.py` (`attempt`) runs a project with the budget the test
  states. Only when the product refuses because preparation left no room
  ("the smallest budget that fits is about N s") does it check that the
  refusal is correct and informative (the figure is in the text and the
  details, which agree, and exceeds the refused budget) and retry once with
  `HEADROOM` (2) times the figure. A run whose first trials all started and
  then found their trial window closed ends "all trials failed" with no
  figure; when every trial error says so, it is retried once with
  `HEADROOM` times the seconds the refused run took. A second refusal, a
  refusal without a figure or with one that would have fit, any other trial
  error and every other exception still fail the test. The SOTA
  diagnostics, stage-sequence, preparer-parity and project-job tests use it
  and assert against the budget the run actually had; the native demo's
  hang guard grows with the machine's load (`stretch`, at most
  `WORST_LOAD` = 7.5 times).
