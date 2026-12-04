* **The final evaluation bounds the steps whose time grows with the data, or says it cannot.**
  The final evaluation ran its steps in the main process; `pacing.Watch`
  timed them and noted a late stage, but nothing stopped a step that
  overran. Under hard enforcement the refit on every row now runs in a
  served process (`deadline.Server`, through `assessment.dispatch`) that
  is killed at the stage's end, the run's end less the packaging reserve.
  A refit cut off there ships the development refit instead, and
  `shipped.reason` says so. A refit that cannot be sent to another
  process runs in this process, bounded only by its price, and is
  recorded. Pseudo-labelling is now priced whole: k folds of a plain and
  a self-trained fit, then the self-trained refit (`cost.labelcost`, fits
  linear in their rows, no margin beyond `FIT_MARGIN`). When that price
  does not fit what is left of the stage, pseudo-labelling is refused
  before it starts and recorded (`pacing.Watch.admit`); before, it could
  start its final self-training with no check at all. The streamed pass
  now checks the clock before each batch and stops within one batch of
  the stage's end, on record. Two steps cannot be bounded, because the
  evaluation needs them: the development refit (when selection made
  none) and scoring the test rows. Each still runs to completion. One that starts priced past the
  stage's end, or after the end has passed, is now noted before it
  starts, and the docstrings say so. The skipped-refit reasons in
  `shipped.reason` now end with "; the development refit is shipped
  instead".
