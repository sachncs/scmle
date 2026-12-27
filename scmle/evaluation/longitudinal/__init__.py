"""Bounded period-specific causal estimation for longitudinal data.

The estimator in this package treats each time period as a cross-sectional
binary-treatment study.  It does not estimate a sequential g-formula,
marginal structural model, or other longitudinal intervention estimand.
Longitudinal structure is used for identity, ordering, and influence-function
covariance only; the propensity model is refit independently in each period.

Import each name from the module that defines it: `declaration` (`Config`,
`Estimand`, `Period`), `estimator` (`Estimator`), `report` (`Estimation`),
`panel` (`Panel`) and `weighting` (`Weighting`, `Periods`).
"""

import logging

logger = logging.getLogger(__name__)
