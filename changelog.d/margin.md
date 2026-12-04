* **A refusal after preparation suggests a budget a slower retry still fits.**
  When a run is refused because preparation left no time for a first
  trial, the suggested "smallest budget that fits" now assumes the retry
  prepares up to `budget.RETRY_MARGIN` (1.58) times slower than the
  measured preparation: the one-sided 95 % upper prediction bound on the
  ratio of two preparations, from the spread of measured to fitted
  preparation on the 35 tables `profiler.rest` was fitted on. Admission is
  unchanged, and a suggestion made from the estimate (already a 95 %
  prediction bound) takes no extra margin. Suggested budgets after a
  measured overrun are larger than before.
