* **The C1 real faults read credit-approval, not the sealed credit-g; every gate is classified for C3.**
  The real binary table of the fault injections (`faults.common.TABLES`)
  was OpenML 31 credit-g, a copy of the sealed TabArena hold-out whose pin
  C14's rule 5 dropped, so `refusal.fetch` refused it and every real
  binary fault (among them `split.test_support`, `split.resident.*`,
  `split.enrolled` and `task.regression`) failed before reaching its gate.
  It is now OpenML 29 credit-approval, the table that already replaces
  credit-g in the leakage set; the monotonic fault and its override use
  its columns `A6` (categorical) and `A8` (numeric). The twelve gates
  registered since the C3 inventory (`export.onnx.rows`, the forecast,
  geospatial, cohort, spatial, succession and journal gates and
  `split.enrolled`) are classified as predicates in
  `statistics.PREDICATES`. The supply test reads the leak scanner's floor
  from `artifacts.FLOOR`. The stored `faults.json` and `statistics.json`
  are stale until regenerated.
