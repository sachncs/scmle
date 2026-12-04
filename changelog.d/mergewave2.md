* **A suggested retry budget now shifts measured preparation by the estimate's growth instead of scaling it, and the profiler's sure-decline floor for the leakage screen is `screen.undercut`.**
  `Reserve.smallest` used to multiply measured preparation by the ratio
  between the estimate at each budget it tried and the estimate at the
  current budget. On christine (4000 x 1636, binary), which prepared in
  308 s at 120 s, that pointed a retry at about 1,005,311 s. It now adds
  only the seconds the estimate gains, times `RETRY_MARGIN`, so the same
  case suggests 927 s. The estimate rises at most 0.25 s per budget second
  and 0.25 x `RETRY_MARGIN` is under one, so the search still ends.
  `profiler.sift` used to put the screen's lower bound at one fitted way
  for each kept column. That came out above `planning.foresee`'s own
  prediction on Internet-Advertisements (3.61 s against 2.72 s), so the
  profiler priced a sure decline at 20-24 s while the screen ran the whole
  scan. The bound is now `screen.undercut`, and those budgets price the
  screen's share (3.0, 3.3 and 3.6 s). The label-noise goldens gain
  `columns_checked` and `input_columns`. The README and ARCHITECTURE now
  say that diagnostics run in served processes, each killed once it is
  stuck past its share.
