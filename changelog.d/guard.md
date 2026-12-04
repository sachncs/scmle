* **Packaging's per-column work is held back before it, a late stage writes a note, and the time limit is read after packaging.**
  Building, saving and certifying the bundle always run to completion,
  and their cost grows with the feature columns. The drift reference fits
  every column, and the round trip validates every column on four
  predictions. On amazon_commerce_reviews (1,500 rows, 10,000 columns,
  240 s budget) packaging took 27.2 s on an idle machine and 35.4 s at
  load average ~30, against a 12 s package share. The final evaluation
  and the packaging fits held back only that share and a 1 s tail, so
  packaging ran past the run's end. `within_limit` was read before
  packaging and still said True. Now `stages.cost.hold` leaves packaging
  at least `seal`: `TAIL_SECONDS` plus `BUILD_COLUMN` (6e-4 s) and
  `SEAL_COLUMN` (2.2e-3 s) per column. Each per-column cost is the
  largest measured under load, rounded up, and the measurements were
  linear between 5,000 and 10,000 columns. The diagnostics' end, their
  ration, the serving measurement, the decision-threshold search and
  pseudo-labelling all use `hold`. The packaging fits (`cost.halt`) keep
  `seal` of the bundle already built. Measuring interval coverage on the
  test rows also validates every column, so it is now skipped on record
  ("coverage measurement") when it would not end before certification.
  A new `stages.pacing.Watch` times every step of `FinalEvaluationStage`
  and `PackageStage`. A stage that ends more than `limits.SLACK_SECONDS`
  past its end (the packaging reserve, then the run's end) records a
  "`<stage>` time" note naming each step's seconds. The leaderboard and
  report are now written before `evaluation.json`. `limits` and
  `skipped` are read again at the end of packaging, so a packaging
  overrun shows as `within_limit` False in `evaluation.json` and the
  result. Under the same idle conditions, amazon now ends at 212.8 s
  instead of 228.0 s, with packaging at 18.7 s instead of 27.2 s. A
  synthetic 2,000 x 5,000 table ends at 225.4 s instead of 233.9 s.
  breast_cancer at a 30 s budget is unchanged (packaging 0.65 s).
