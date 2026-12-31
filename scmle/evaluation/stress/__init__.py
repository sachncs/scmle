"""Stress tests: drift, corruption and novelty, each as one verdict.

The holistic tests of plan/research/ml_testing.md section 2.9 that ask how
a fitted model meets data unlike its development rows:

* `drift`: per-feature and multivariate covariate drift (I1) and drift
  and training-serving skew in a serving log (I11);
* `corruption`: every corruption type at severities 1, 3 and 5, with
  silent mis-prediction failing outright (I6);
* `novelty`: the out-of-distribution flag calibrated at fit (I8), label
  shift estimation (I2), label-free performance estimation under shift
  with its caveat (I10) and calibration under input noise (J5).

And the opt-in group `shift` of section 3.3:

* `concept`: the shift's loss split into a covariate and a concept part
  (I3, needs the target labels);
* `domains`: the domain-held-out gap and the worst domain (I5);
* `spurious`: a decayed shortcut column the model relies on (I7);
* `spread`: seed refits whose scores spread under stress (I12);
* `deferred`: the natural-shift benchmarks (I4) and benchmark placement
  (M5), reported skipped: benchmark timings wait for the baseline-last
  phase.

Each test is a `scmle.evaluation.holistic.probe.Probe` registered under
its catalogue id.
"""

import logging

logger = logging.getLogger(__name__)
