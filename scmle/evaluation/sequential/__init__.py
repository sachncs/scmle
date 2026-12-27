"""Bounded sequential causal estimation for binary treatment histories.

This package estimates a static sustained-treatment contrast from a balanced
long-format panel.  At each period it fits a denominator propensity model
conditioned on treatment history, baseline covariates, and declared
pre-treatment time-varying covariates.  A numerator model conditioned only on
treatment history stabilizes the cumulative inverse-probability weight.

The contract is deliberately bounded: it does not claim support for dynamic
regimes, intermittent missing visits or continuous treatment. The regime
means are cross-fitted doubly robust (AIPW) means whose intervals come
from the influence function (`augmentation`); a period is refused for
positivity only beyond the propensity fit's sampling error
(`weighting.Logit.overlap`).

The package exports the public surface: the declaration (`Estimand`,
`Config`), the `Estimator` and its report (`Estimation`, `Estimate`,
`Diagnostics`); everything else is imported from its defining module.
"""

import logging

from scmle.evaluation.sequential.declaration import Config
from scmle.evaluation.sequential.declaration import Estimand
from scmle.evaluation.sequential.estimator import Estimator
from scmle.evaluation.sequential.report import Diagnostics
from scmle.evaluation.sequential.report import Estimate
from scmle.evaluation.sequential.report import Estimation

logger = logging.getLogger(__name__)

__all__ = [
    "Config",
    "Diagnostics",
    "Estimand",
    "Estimate",
    "Estimation",
    "Estimator",
]
