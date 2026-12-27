"""The numerical and uncertainty policy of an estimation run."""

import dataclasses
import logging
from typing import Any
from typing import ClassVar

from scmle.contracts import records
from scmle.evaluation.parameter_estimation.declaration import CausalAssumption
from scmle.evaluation.parameter_estimation.declaration import (
    ContinuousTreatmentAssumption,
)
from scmle.evaluation.parameter_estimation.declaration import CovarianceKind
from scmle.evaluation.parameter_estimation.declaration import (
    DEFAULT_CONTINUOUS_WEIGHT_CAP,
)
from scmle.evaluation.parameter_estimation.declaration import (
    DEFAULT_PROPENSITY_CLIP,
)
from scmle.evaluation.parameter_estimation.declaration import (
    DEFAULT_REML_VARIANCE_BOUNDS,
)
from scmle.evaluation.parameter_estimation.declaration import EstimatorKind
from scmle.evaluation.parameter_estimation.declaration import (
    HierarchicalAssumption,
)
from scmle.evaluation.parameter_estimation.declaration import HierarchicalMethod
from scmle.evaluation.parameter_estimation.declaration import MissingPolicy
from scmle.evaluation.parameter_estimation.declaration import Prior
from scmle.evaluation.parameter_estimation.method import Method
from scmle.evaluation.parameter_estimation.method import OPTIONAL
from scmle.evaluation.parameter_estimation.rules import Rules

logger = logging.getLogger(__name__)

ASSUMPTIONS = {
    "assumptions": {
        "causal_assumptions": "causal",
        "continuous_treatment_assumptions": "continuous",
        "hierarchical_assumptions": "hierarchical",
    }
}


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Config(Rules):
    """Numerical and uncertainty policy for an estimation run.

    Attributes:
        estimator: Estimator to run.
        covariance: Covariance estimator for the coefficients.
        confidence: Confidence level of the reported intervals, strictly
            between 0 and 1.
        missing: Whether missing values are rejected or rows with them are
            dropped.
        cluster: Name of the cluster column, or None when the data are
            not clustered.
        replicates: Number of bootstrap replicates for the
            sensitivity report; 0 disables the bootstrap.
        seed: Seed of the random number generator.
        iterations: Iteration limit of iterative fits.
        tolerance: Convergence tolerance of iterative fits.
        reference: Tolerance for agreement with the independent
            reference computation.
        prior: Conjugate prior for the Bayesian estimators, else None.
        treatment: Index of the treatment column among the features
            for the causal estimators, else None.
        clip: Propensity scores are clipped to
            ``[propensity_clip, 1 - propensity_clip]``; strictly between 0
            and 0.5.
        causal_assumptions: Declared assumptions for the binary-treatment
            causal estimators.
        continuous_treatment_assumptions: Declared assumptions for
            ``continuous_ipw_ate`` and ``continuous_aipw_ate``.
        cap: Upper cap on the continuous-treatment weights;
            greater than 1.
        hierarchical_assumptions: Declared assumptions for
            ``hierarchical_linear``.
        folds: Number of cross-fitting folds for ``aipw_ate``;
            a positive integer.
        hierarchy: Variance-component method for
            ``hierarchical_linear``.
        bounds: Lower and upper bound of the variance
            components in the REML search.
        slope: Index of the feature carrying a random slope
            in ``hierarchical_linear``, or None for a random intercept only.
        current: The one schema version the kind reads and writes.
        spelling: The assumption lists, stored under `assumptions` (left
            out when the estimator declares none).
    """

    current: ClassVar[int] = 2
    spelling: ClassVar[records.Spelling] = records.Spelling(groups=ASSUMPTIONS)

    estimator: EstimatorKind
    covariance: CovarianceKind = "hc3"
    confidence: float = 0.95
    missing: MissingPolicy = "reject"
    cluster: str | None = None
    replicates: int = 0
    seed: int = 0
    iterations: int = 100
    tolerance: float = 1e-8
    reference: float = 1e-6
    prior: Prior | None = None
    treatment: int | None = None
    clip: float = DEFAULT_PROPENSITY_CLIP
    causal_assumptions: tuple[CausalAssumption, ...] = ()
    continuous_treatment_assumptions: tuple[
        ContinuousTreatmentAssumption, ...
    ] = ()
    cap: float = DEFAULT_CONTINUOUS_WEIGHT_CAP
    hierarchical_assumptions: tuple[HierarchicalAssumption, ...] = ()
    folds: int = 1
    hierarchy: HierarchicalMethod = "moment_gls"
    bounds: tuple[float, float] = DEFAULT_REML_VARIANCE_BOUNDS
    slope: int | None = None

    def __post_init__(self) -> None:
        """Validates the policy before data is touched.

        Raises:
            ValueError: If a field is outside its range, or if a field is
                set for an estimator that does not support it, or if the
                estimator's required prior, treatment position, cluster name,
                covariance kind or exact assumption set is missing or wrong.
        """
        self.vet()
        self.check()
        self.fence()
        self.relevant()
        Method.named(self.estimator).validate(self)

    def encode(self) -> dict[str, Any]:
        """Returns JSON-compatible policy metadata, in the current layout."""
        values = dataclasses.asdict(self)
        if self.prior is None:
            values.pop("prior")
        keeps = Method.named(self.estimator).keeps
        for name in OPTIONAL:
            if name not in keeps:
                values.pop(name)
        if self.prior is not None:
            values["prior"] = self.prior.encode()
        layout = self.spelling.write(values)
        if not layout["assumptions"]:
            del layout["assumptions"]
        return layout
