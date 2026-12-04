* **The pairwise interaction diagnostic accepts integer features whose median is fractional.**
  `interaction.Pairwise.interact` wrote each feature's median into a copy
  of the evaluation rows with `.loc[:, column] = median`. Under pandas 3 an
  int64 column refuses a fractional value, so the diagnostic failed with
  `TypeError: Invalid value '112894.5' for dtype 'int64'` on OpenML
  philippine. The replaced column is now rebuilt whole, as partial
  dependence already does, so it becomes float64 holding the exact median
  rather than a truncated one. Record keys are unchanged; interaction
  strengths on tables where the write used to succeed are unchanged.
  Partial dependence and occlusion were checked for the same pattern: both
  replace whole columns and already accepted fractional probes on int64
  features, and now have regression tests.
