"""Prior, missingness, shift and sampling sensitivity records."""

import dataclasses
import logging
from typing import Any
from typing import TypedDict

import numpy

from scmle.contracts import errors
from scmle.evaluation.parameter_estimation.config import Config
from scmle.evaluation.parameter_estimation.declaration import Estimand
from scmle.evaluation.parameter_estimation.declaration import Prior
from scmle.evaluation.parameter_estimation.inputs import Sample
from scmle.evaluation.parameter_estimation.method import Method
from scmle.evaluation.parameter_estimation.resampling import Bootstrap

logger = logging.getLogger(__name__)


class Reprior(TypedDict):
    """A Bayesian fit's sensitivity to the prior precision.

    Attributes:
        status: `evaluated`.
        method: The sensitivity method's name.
        alternatives: The coefficient change under each alternative precision.
    """

    status: str
    method: str
    alternatives: list[dict[str, Any]]


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Perturbation:
    """The sensitivity evidence of one fitted model.

    Attributes:
        matrix: Complete feature rows used by the fit.
        values: Complete outcomes used by the fit.
        design: Design matrix including the intercept column.
        coefficients: Point-estimate coefficient vector.
        policy: Supplies the estimator, missing policy, seed, confidence
            level, bootstrap replicate count and treatment position.
        estimand: Scientific definition of the estimand.
        clusters: Optional cluster labels of the rows used.
    """

    matrix: numpy.ndarray
    values: numpy.ndarray
    design: numpy.ndarray
    coefficients: numpy.ndarray
    policy: Config
    estimand: Estimand
    clusters: numpy.ndarray | None = None

    def reprior(self, prior: Prior) -> Reprior:
        """Refits a Bayesian model under weaker and stronger prior precision.

        Args:
            prior: Bayesian prior of the fit.

        Returns:
            The evaluated prior section with the coefficient change under
            each alternative precision.

        Raises:
            InputError: If the estimator's `Method.change` refuses the
                policy (the Bayesian causal estimator without a treatment
                position).
        """
        design = self.design
        policy = self.policy
        method = Method.named(policy.estimator)
        prior.conform(design.shape[1])
        baseline = numpy.asarray(self.coefficients, dtype=float)
        alternatives = []
        mean = numpy.asarray(prior.mean, dtype=float)
        precision = numpy.asarray(prior.precision, dtype=float)
        for label, factor in (
            ("weakened_precision", 0.01),
            ("strengthened_precision", 100.0),
        ):
            scaled = precision * factor
            alternative = numpy.linalg.solve(
                scaled + design.T @ design,
                scaled @ mean + design.T @ self.values,
            )
            alternatives.append(
                {
                    "name": label,
                    "max_absolute_coefficient_change": float(
                        numpy.max(numpy.abs(alternative - baseline))
                    ),
                    **method.change(policy, alternative, baseline),
                }
            )
        return {
            "status": "evaluated",
            "method": "precision_scale_sensitivity",
            "alternatives": alternatives,
        }

    def transport(self, shift: Any) -> dict[str, Any]:
        """Compares the fitted rows with a target-population feature matrix.

        Args:
            shift: Feature matrix from the target population.

        Returns:
            The evaluated distribution-shift section with standardized mean
            differences.

        Raises:
            ValueError: If `shift` has the wrong shape or holds non-finite
                values.
        """
        matrix = self.matrix
        reference = numpy.asarray(shift, dtype=float)
        Sample.check(reference, matrix.shape[1], "shift_reference")
        if not numpy.isfinite(reference).all():
            raise errors.InputError(
                "shift_reference must contain only finite values"
            )
        pooled = numpy.sqrt((matrix.var(axis=0) + reference.var(axis=0)) / 2.0)
        difference = numpy.abs(reference.mean(axis=0) - matrix.mean(axis=0)) / (
            numpy.maximum(pooled, 1e-12)
        )
        return {
            "status": "evaluated",
            "standardized_mean_difference": [
                float(item) for item in difference
            ],
            "max_standardized_mean_difference": float(numpy.max(difference)),
        }

    def perturb(
        self, shift: Any | None, prior: Prior | None = None
    ) -> dict[str, Any]:
        """Records declared sensitivity coverage without causal claims.

        Args:
            shift: Optional feature matrix from a target population.
            prior: Bayesian prior, when the estimator is Bayesian.

        Returns:
            A dictionary with the sections ``prior``, ``missingness``,
            ``sampling`` and ``distribution_shift``, each recording whether
            it was evaluated and its evidence.

        Raises:
            ValueError: If the Bayesian causal estimator has no treatment
                position, if `shift` has the wrong shape or holds non-finite
                values, if a hierarchical bootstrap is requested without
                cluster labels, or if a causal or hierarchical bootstrap
                yields fewer than two valid replicates.
        """
        policy = self.policy
        report: dict[str, Any] = {
            "prior": {
                "status": "not_applicable",
                "reason": "current estimators are frequentist and use no prior",
            },
            "missingness": {
                "status": "evaluated",
                "policy": policy.missing,
                "rows": len(self.values),
            },
            "sampling": {
                "status": (
                    "available" if policy.replicates else "not_requested"
                ),
                "bootstrap_replicates": policy.replicates,
            },
            "distribution_shift": {
                "status": "not_available" if shift is None else "evaluated"
            },
        }
        if prior is not None:
            report["prior"] = self.reprior(prior)
        if shift is not None:
            report["distribution_shift"] = self.transport(shift)
        report["sampling"] = self.sample(report["sampling"])
        return report

    def sample(self, section: dict[str, Any]) -> dict[str, Any]:
        """Runs the estimator's bootstrap for the sampling section.

        Causal and hierarchical estimators get their reference-checked
        bootstraps; the linear and logistic estimators get a row bootstrap.

        Args:
            section: The sampling section recorded before the bootstrap.

        Returns:
            The sampling section, unchanged when no replicates are requested.

        Raises:
            ValueError: If a hierarchical bootstrap is requested without
                cluster labels, or a causal or hierarchical bootstrap yields
                fewer than two valid replicates.
        """
        if not self.policy.replicates:
            return section
        return Bootstrap.build(
            matrix=self.matrix,
            values=self.values,
            design=self.design,
            estimand=self.estimand,
            policy=self.policy,
            coefficients=self.coefficients,
            clusters=self.clusters,
        ).sensitivity(section)
