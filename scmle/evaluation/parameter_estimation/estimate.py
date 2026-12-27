"""The estimation entry point and the doubly robust dose response.

`Estimator.infer` checks the inputs, fits the estimator class the policy
names (`method.Method`) and reports the result with its covariance,
sensitivity and reference evidence.
"""

from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
import logging
from typing import Any

import numpy

from scmle.contracts import errors
from scmle.evaluation.envelope import Counts
from scmle.evaluation.parameter_estimation.bayesian import Bayesian
from scmle.evaluation.parameter_estimation.bayesian import Effect
from scmle.evaluation.parameter_estimation.causal import Augmented
from scmle.evaluation.parameter_estimation.causal import Inverse
from scmle.evaluation.parameter_estimation.config import Config
from scmle.evaluation.parameter_estimation.continuous import Continuous
from scmle.evaluation.parameter_estimation.declaration import (
    COVARIANCE_CONDITION_THRESHOLD,
)
from scmle.evaluation.parameter_estimation.declaration import Estimand
from scmle.evaluation.parameter_estimation.declaration import Estimate
from scmle.evaluation.parameter_estimation.hierarchical import Moments
from scmle.evaluation.parameter_estimation.hierarchical import Restricted
from scmle.evaluation.parameter_estimation.inputs import Sample
from scmle.evaluation.parameter_estimation.linear import Linear
from scmle.evaluation.parameter_estimation.linear import Logistic
from scmle.evaluation.parameter_estimation.method import Method
from scmle.evaluation.parameter_estimation.report import Estimation
from scmle.evaluation.parameter_estimation.report import Fit
from scmle.evaluation.parameter_estimation.robust import Robust
from scmle.evaluation.parameter_estimation.sensitivity import Perturbation

logger = logging.getLogger(__name__)


class Doubly(Continuous, kind="continuous_aipw_ate"):
    """The doubly robust continuous-treatment dose response of `Robust`.

    It accepts the policy and inputs of `Continuous` and fits Kennedy et
    al.'s pseudo-outcome regression instead of the weighted one.
    """

    def fit(self, sample: Sample) -> Fit:
        """Fits the doubly robust intercept and dose-response slope.

        Args:
            sample: The checked rows.

        Returns:
            The fitted quantities of `Robust.fit`.
        """
        return Robust.fit(
            sample.matrix,
            sample.values,
            self.policy,
            sample.estimand,
            sample.clusters,
        )


# Every estimator class, by the estimator name that selects it; importing
# them here registers each with `Method` before a policy is checked.
ESTIMATORS = (
    Linear,
    Logistic,
    Bayesian,
    Effect,
    Inverse,
    Augmented,
    Continuous,
    Doubly,
    Moments,
    Restricted,
)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Estimator:
    """Estimates one declared estimand under one policy.

    Attributes:
        estimand: Scientific definition and identification assumptions.
        policy: Estimator, covariance, missingness, and uncertainty policy.
    """

    estimand: Estimand
    policy: Config

    @classmethod
    def infer(
        cls,
        features: Any,
        outcome: Any,
        estimand: Estimand,
        policy: Config,
        clusters: Sequence[Any] | None = None,
        shift_reference: Any | None = None,
    ) -> Estimation:
        """Estimates declared parameters with auditable uncertainty evidence.

        Args:
            features: Numeric matrix with one column per estimand feature.
            outcome: Numeric response, or binary labels for logistic
                estimation.
            estimand: Scientific definition and identification assumptions.
            policy: Estimator, covariance, missingness, and uncertainty
                policy. ``bayesian_linear`` and ``bayesian_ate`` require an
                explicit ``Prior`` and report posterior credible intervals.
            clusters: Optional cluster labels, one per input row. Required
                for clustered covariance and ``hierarchical_linear``;
                rejected by the Bayesian estimators; for ``ipw_ate``,
                ``aipw_ate`` and the continuous-treatment estimators allowed
                only with clustered covariance.
            shift_reference: Optional feature matrix from the target
                population, with the same columns as `features`, for
                standardized mean-shift diagnostics.

        Returns:
            A result containing estimates, covariance, intervals,
            diagnostics, sensitivity records, and an independent reference
            calculation.

        Raises:
            ValueError: If the data, policy, or estimator assumptions are
                invalid.
        """
        estimator = cls(estimand=estimand, policy=policy)
        method = Method.create(policy)
        sample = Sample.ingest(features, outcome, estimand, method, clusters)
        logger.info(
            "estimating %s with %s on %d rows",
            estimand.name,
            policy.estimator,
            len(sample.values),
        )
        fit = method.fit(sample)
        diagnostics, parameters = estimator.summarise(fit, sample.clusters)
        sensitivity = Perturbation(
            matrix=sample.matrix,
            values=sample.values,
            design=sample.design,
            coefficients=fit.coefficients,
            policy=policy,
            estimand=estimand,
            clusters=sample.clusters,
        ).perturb(shift_reference, prior=method.prior)
        return Estimation(
            estimand=dataclasses.replace(estimand, likelihood=fit.likelihood),
            policy=policy,
            parameters=parameters,
            covariance=tuple(
                tuple(float(value) for value in row) for row in fit.covariance
            ),
            rows=Counts(
                received=sample.received,
                used=len(sample.values),
                dropped=sample.dropped,
            ),
            diagnostics=diagnostics,
            sensitivity=sensitivity,
            reference=fit.reference,
            digests={"frame": sample.fingerprint},
        )

    def summarise(
        self, fit: Fit, clusters: numpy.ndarray | None
    ) -> tuple[Mapping[str, Any], tuple[Estimate, ...]]:
        """Adds the covariance evidence to a fit and builds its coefficients.

        Args:
            fit: The fitted quantities of the chosen estimator.
            clusters: Cluster labels of the kept rows, or None.

        Returns:
            The diagnostics with covariance conditioning (and cluster
            uncertainty for clustered covariance) and one estimate per
            parameter, with intervals scaled by the fit's pivot.

        Raises:
            ValueError: If clustered covariance has no cluster labels; the
                covariance and cluster checks raise their own errors.
        """
        diagnostics = {
            **fit.diagnostics,
            "covariance_conditioning": self.condition(
                fit.covariance, len(fit.names)
            ),
        }
        if self.policy.covariance == "clustered":
            if clusters is None:
                raise errors.InputError(
                    "cluster labels are required for cluster diagnostics"
                )
            diagnostics["cluster_uncertainty"] = Sample.clustering(clusters)
        if fit.standard_errors is None:
            standard_errors = numpy.sqrt(
                numpy.maximum(numpy.diag(fit.covariance), 0.0)
            )
            interval_errors = standard_errors
        else:
            standard_errors = fit.standard_errors
            interval_errors = (
                standard_errors
                if fit.interval_errors is None
                else fit.interval_errors
            )
        parameters = tuple(
            Estimate(
                name=name,
                estimate=float(value),
                standard_error=float(error),
                interval=(
                    float(value - fit.pivot * interval_error),
                    float(value + fit.pivot * interval_error),
                ),
                p_value=float(p_value),
            )
            for name, value, error, interval_error, p_value in zip(
                fit.names,
                fit.coefficients,
                standard_errors,
                interval_errors,
                fit.p_values,
                strict=True,
            )
        )
        return diagnostics, parameters

    @staticmethod
    def condition(covariance: numpy.ndarray, dimension: int) -> dict[str, Any]:
        """Validates covariance shape and reports rank and conditioning.

        Args:
            covariance: Coefficient covariance matrix.
            dimension: Required number of rows and columns.

        Returns:
            A dictionary with the identification ``status``
            (``identified``, ``ill_conditioned`` or ``rank_deficient``),
            ``dimension``, numerical ``rank``, ``condition_number`` (None
            when the smallest singular value is zero) and the
            ``condition_number_threshold`` used.

        Raises:
            ValueError: If the matrix is not `dimension` by `dimension`, has a
                non-finite entry, or is not symmetric.
        """
        matrix = numpy.asarray(covariance, dtype=float)
        expected_shape = (dimension, dimension)
        if matrix.shape != expected_shape:
            raise errors.InputError(
                f"covariance must have shape ({dimension}, {dimension})"
            )
        if not numpy.isfinite(matrix).all():
            raise errors.InputError("covariance must contain finite values")
        if not numpy.allclose(matrix, matrix.T, rtol=1e-10, atol=1e-12):
            raise errors.InputError("covariance must be symmetric")
        singular_values = numpy.linalg.svd(matrix, compute_uv=False)
        scale = float(singular_values[0]) if singular_values.size else 0.0
        rank_tolerance = numpy.finfo(float).eps * max(expected_shape) * scale
        rank = int(numpy.sum(singular_values > rank_tolerance))
        smallest_singular_value = (
            float(singular_values[-1]) if singular_values.size else 0.0
        )
        condition_number = (
            float(scale / smallest_singular_value)
            if smallest_singular_value > 0.0
            else None
        )
        if rank < dimension:
            status = "rank_deficient"
        elif (
            condition_number is None
            or condition_number > COVARIANCE_CONDITION_THRESHOLD
        ):
            status = "ill_conditioned"
        else:
            status = "identified"
        return {
            "status": status,
            "dimension": dimension,
            "rank": rank,
            "condition_number": condition_number,
            "condition_number_threshold": COVARIANCE_CONDITION_THRESHOLD,
        }
