"""Behavioural and metamorphic tests of a fitted model and its learner.

The tests of plan/research/ml_testing.md section 2.2 and the program tests
A5 and A7 of section 2.1, each a `holistic.probe.Probe` that ends in a
`holistic.verdict.Verdict`:

- `invariance.Invariance` (B1): predictions must not move when ID-like or
  declared irrelevant fields are permuted, or when the rows or columns are
  reordered.
- `directional.Monotonicity` (B2): the score must move in each declared
  monotone direction along an ICE sweep.
- `functionality.Functionality` (B3): templated capability cases with
  known outcomes must come out right.
- `metamorphic.Metamorphic` (A5): refitting the learner on transformed
  development data (row or column order, a constant column, class
  relabelling, an affine rescale for a scale-invariant learner, duplicated
  rows) must give the same predictions, and so must refitting it again.
- `invariance.Differential` (A7): the model read back from its stored
  bytes, and scored one row at a time as a server does, must predict what
  the native model predicts.
"""

import logging

logger = logging.getLogger(__name__)
