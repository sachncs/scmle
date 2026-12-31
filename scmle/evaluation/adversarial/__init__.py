"""Adversarial evaluation of a fitted model: evasion, certificates, noise.

The evasion tests of plan/research/ml_testing.md section 2.4 (D0-D19) run
on ART 1.20 without torch or TensorFlow:

- `constraints`: the scaled attack space and the D8 feasibility filter.
- `decisions`: what an attack changes (a class, or a thresholded score
  for regression, ranking, survival, ordinal and forecasting models).
- `estimator`: the ART bridge routed by capability, and the D0 check.
- `noise`: D17, the in-house random-noise flip rate.
- `evasion`: the attack base, HopSkipJump, the decision-tree attack, the
  default-suite `Excess` test and the transfer attack.
- `blackbox`: the opt-in Boundary, ZOO and Sign-OPT attacks.
- `hardening`: D19, whether Gaussian data augmentation hardens the model.
- `gradient`: the attacks that need a differentiable model.
- `certify`: clique verification, CLEVER and randomized smoothing.

Every test is a `scmle.evaluation.holistic.probe.Probe` ending in a
holistic verdict. ART is imported only through
`scmle.evaluation.holistic.library.Library`, lazily, so torch never
enters the framework process.
"""

import logging

logger = logging.getLogger(__name__)
