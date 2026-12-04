* **Calibration is no longer skipped for want of time the suite had already granted it.**
  When the time left was shorter than the remaining diagnostics' estimates
  together, `suite.run` granted a diagnostic exactly its `least` cost, and
  `Calibration` and `Reliability` then rechecked that same cost against a
  later clock reading, so any delay at all refused them with "the deadline
  leaves no time for one prediction". On philippine (4,000 x 308, binary)
  with a 15 s suite allowance every other diagnostic ran and calibration,
  needing 0.02 s, was skipped. The new `Diagnostic.starts` forgives
  `diagnostics.DISPATCH_SECONDS = 0.035` of delay between admission and
  start: three times the largest delay measured on a served diagnostic
  (0.0117 s over 40 runs under 24 busy processes on 12 cores; 0.00012 s
  idle). A deadline that has passed, or one leaving less than the
  prediction's cost less that allowance, still skips the report with the
  same note.
