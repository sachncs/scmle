* **Slice performance starts whenever the suite admitted it, and the reserve holds packaging's per-column work.**
  `Slices.compute` rechecked the exact `least` cost that `suite.run` had
  granted against a later clock reading, so any delay between admission
  and start skipped `slice_performance` with "the deadline leaves no time
  for the overall score". It now uses `Diagnostic.starts`, which forgives
  `diagnostics.DISPATCH_SECONDS` of that delay, as calibration does. The
  reserve's `package` part in `budget.reservation` now adds
  `budget.BUILD_COLUMN` (6e-4 s) and `budget.SEAL_COLUMN` (2.2e-3 s) per
  feature column, the constants of `stages.cost` with the same derivation,
  so on wide tables the trial window closes early enough for packaging
  whenever the budget has room. Example: amazon_commerce_reviews at 240 s
  now reserves 40 s for packaging instead of 12 s. `budget.floor`, which
  decides admission, leaves this part out. Adding it there would refuse
  internet_advertisements at 30 s, a table the C14 wide-table envelope
  admits; `stages.cost.hold` still holds the per-column time back from
  the diagnostics when the reserve has been shrunk below it.
