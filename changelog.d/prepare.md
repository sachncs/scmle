* **Preparation runs single-threaded, as its cost models were fitted.**
  `Profiler.profile` now caps the math-library threads at
  `profiler.THREADS` (1), lowered further by `resources.cpu` and never raised
  by it (`profiler.cap`). Before, a run with no `cpu` set profiled under all
  cores, while every preparation cost model (`profiler.rest`,
  `label_noise.cost`, `fingerprint.cost`, `screen.bound`) was fitted at
  OMP_NUM_THREADS=1. On the wide C14 tables the boosted models' per-feature
  binning then spent more on thread dispatch and contention than it gained:
  the label-noise check on 572 x 500 took a median 4.2 s at one thread and
  7.8 s at twelve, and 0.57 s against 9.6 s on 4,000 x 30 at four threads
  (load average 24-67). The prepared profile and the label-noise evidence of
  madelon and philippine are byte-identical at 1 and 64 threads. The
  label-noise check runs outside `profile`; it gets the same cap only once
  `stages.surveying` passes `profiler.cap(spec.resources.cpu)` as its
  `threads`.
