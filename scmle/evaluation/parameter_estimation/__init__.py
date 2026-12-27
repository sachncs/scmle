"""Reproducible frequentist parameter estimation with uncertainty evidence.

This package answers a different question from model selection: what is the
estimated value of a declared population parameter, and how uncertain is that
estimate under an explicit likelihood and covariance policy?  It provides
transparent frequentist linear and logistic likelihoods plus a bounded,
conjugate Bayesian Gaussian estimator.  More specialised estimators can
implement the same result contract without changing the artifact or review
surface.

The names below are the package's public surface; everything else is
imported from the module that defines it. `Estimator.infer` is the entry
point, and importing it registers every estimator class.
"""

import logging

from scmle.evaluation.parameter_estimation.config import Config
from scmle.evaluation.parameter_estimation.declaration import Estimand
from scmle.evaluation.parameter_estimation.declaration import Estimate
from scmle.evaluation.parameter_estimation.declaration import Prior
from scmle.evaluation.parameter_estimation.estimate import Estimator
from scmle.evaluation.parameter_estimation.report import Estimation

logger = logging.getLogger(__name__)

__all__ = [
    "Config",
    "Estimand",
    "Estimate",
    "Estimation",
    "Estimator",
    "Prior",
]
