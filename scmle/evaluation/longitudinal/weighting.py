"""Propensity fits, weights, covariance and the independent recomputation."""

from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
import logging
from typing import Any
from typing import ClassVar

import numpy
from scipy import special

from scmle.contracts import errors
from scmle.evaluation.longitudinal.declaration import Config
from scmle.evaluation.longitudinal.declaration import MATRIX_NDIM

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Weighting:
    """Fits the period propensity model and weighs one period's contrast.

    Attributes:
        policy: Supplies the iteration limit, convergence tolerance and
            effective-sample-size floor.
        ridge: Fixed ridge penalty of the propensity fit.
        floor: Smallest Bernoulli variance used in the Newton Hessian.
    """

    ridge: ClassVar[float] = 1e-8
    floor: ClassVar[float] = 1e-12

    policy: Config

    def regress(
        self, covariates: numpy.ndarray, treatment: numpy.ndarray
    ) -> tuple[numpy.ndarray, int]:
        """Fits a deterministic ridge-logistic propensity model by Newton.

        The ridge penalty is fixed at `ridge` and the starting coefficients
        are zero.

        Args:
            covariates: Two-dimensional matrix, rows by features, without an
                intercept column; one is added.
            treatment: Treatment indicator per row (0 or 1).

        Returns:
            A tuple of the fitted treatment probability for each row and the
            number of iterations used.

        Raises:
            ValueError: If `covariates` is not two-dimensional, the Hessian
                is singular, a step is not finite, or the fit does not
                converge within `policy.iterations`.
        """
        policy = self.policy
        if covariates.ndim != MATRIX_NDIM:
            raise errors.InputError(
                "covariates must be a two-dimensional matrix"
            )
        design = numpy.column_stack((numpy.ones(len(treatment)), covariates))
        coefficients = numpy.zeros(design.shape[1], dtype=float)
        ridge = self.ridge
        penalty = ridge * numpy.eye(design.shape[1])
        for iteration in range(1, policy.iterations + 1):
            probabilities = special.expit(design @ coefficients)
            variance = numpy.maximum(
                probabilities * (1.0 - probabilities), self.floor
            )
            gradient = (
                design.T @ (probabilities - treatment) + ridge * coefficients
            )
            hessian = design.T @ (variance[:, None] * design) + penalty
            try:
                step = numpy.linalg.solve(hessian, gradient)
            except numpy.linalg.LinAlgError as error:
                raise errors.InputError(
                    "propensity model is not identifiable"
                ) from error
            if not numpy.isfinite(step).all():
                raise errors.InputError(
                    "propensity model produced non-finite coefficients"
                )
            coefficients -= step
            if float(numpy.max(numpy.abs(step))) <= policy.tolerance:
                probabilities = special.expit(design @ coefficients)
                logger.debug("propensity fit converged in %d steps", iteration)
                return probabilities, iteration
        raise errors.InputError(
            "propensity model did not converge within the policy bound"
        )

    @staticmethod
    def kish(weights: numpy.ndarray) -> float:
        """Returns the Kish effective sample size for positive arm weights.

        Args:
            weights: Non-negative weights of one arm.

        Returns:
            The squared sum of the weights divided by the sum of their
            squares, or 0.0 when the sum of squares is not positive.
        """
        total = float(numpy.sum(weights))
        squared = float(numpy.sum(weights**2))
        if squared <= 0.0:
            return 0.0
        return total**2 / squared

    def weigh(
        self,
        propensity: numpy.ndarray,
        clipped: numpy.ndarray,
        treatment: numpy.ndarray,
        outcome: numpy.ndarray,
        period: Any,
    ) -> Mapping[str, Any]:
        """Computes one period's Hajek contrast and its influence values.

        Args:
            propensity: Fitted propensities of the period, before clipping.
            clipped: The propensities clipped to the policy bound.
            treatment: Treatment indicator per row (0 or 1).
            outcome: Outcome per row.
            period: The period's time value, used in error messages.

        Returns:
            The estimate, the common-support bounds, the effective sample
            size of each arm, the per-row influence values and the weighted
            mean of each arm (as `reference_treated_mean` and
            `reference_control_mean`).

        Raises:
            ValueError: If the treated and control propensity ranges do not
                overlap, an arm has no weighted support, or an arm's
                effective sample size is below the policy minimum.
        """
        treated_propensity = propensity[treatment == 1.0]
        control_propensity = propensity[treatment == 0.0]
        common_support_lower = float(
            max(numpy.min(treated_propensity), numpy.min(control_propensity))
        )
        common_support_upper = float(
            min(numpy.max(treated_propensity), numpy.max(control_propensity))
        )
        if common_support_lower >= common_support_upper:
            raise errors.InputError(
                f"period {period!r} has insufficient propensity overlap"
            )
        treated_weights = treatment / clipped
        control_weights = (1.0 - treatment) / (1.0 - clipped)
        treated_weight_sum = float(numpy.sum(treated_weights))
        control_weight_sum = float(numpy.sum(control_weights))
        if treated_weight_sum <= 0.0 or control_weight_sum <= 0.0:
            raise errors.InputError(
                f"period {period!r} has no weighted support"
            )
        treated_mean = float(
            numpy.sum(treated_weights * outcome) / treated_weight_sum
        )
        control_mean = float(
            numpy.sum(control_weights * outcome) / control_weight_sum
        )
        estimate = treated_mean - control_mean
        influence = treated_weights * (outcome - treated_mean) / (
            treated_weight_sum / len(outcome)
        ) - control_weights * (outcome - control_mean) / (
            control_weight_sum / len(outcome)
        )
        ess_treated = Weighting.kish(treated_weights)
        ess_control = Weighting.kish(control_weights)
        minimum = self.policy.minimum_effective_sample_size
        if ess_treated < minimum or ess_control < minimum:
            raise errors.InputError(
                f"period {period!r} has insufficient effective sample size"
            )
        return {
            "estimate": estimate,
            "common_support_lower": common_support_lower,
            "common_support_upper": common_support_upper,
            "effective_sample_size_treated": ess_treated,
            "effective_sample_size_control": ess_control,
            "influence": influence,
            "reference_treated_mean": treated_mean,
            "reference_control_mean": control_mean,
        }


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Periods:
    """The fitted period records of one run, in period order.

    Attributes:
        fitted: One `Estimator.wave` record per period.
    """

    fitted: Sequence[Mapping[str, Any]]

    def sandwich(self) -> numpy.ndarray:
        """Estimates covariance from subject-aligned influence values.

        Returns:
            A symmetric matrix with one row and column per period.  Each
            entry sums, over subjects present in both periods, the product
            of their influence values, each divided by its period's row
            count and centred on the period mean; a diagonal entry with more
            than one subject is scaled by `n / (n - 1)`.  Entries are 0.0
            when no subject is shared.
        """
        fitted = self.fitted
        periods = len(fitted)
        covariance = numpy.zeros((periods, periods), dtype=float)
        influence_by_period: list[dict[Any, float]] = []
        for item in fitted:
            subjects = item["subjects"]
            influence = numpy.asarray(item["influence"], dtype=float)
            count = int(item["rows"])
            values = {
                subject: float(value / count)
                for subject, value in zip(subjects, influence, strict=True)
            }
            mean = float(numpy.mean(list(values.values())))
            influence_by_period.append(
                {subject: value - mean for subject, value in values.items()}
            )
        for first in range(periods):
            for second in range(first, periods):
                first_values = influence_by_period[first]
                second_values = influence_by_period[second]
                shared = set(first_values).intersection(second_values)
                if not shared:
                    value = 0.0
                else:
                    value = sum(
                        first_values[subject] * second_values[subject]
                        for subject in shared
                    )
                    if first == second and len(shared) > 1:
                        value *= len(shared) / (len(shared) - 1)
                covariance[first, second] = value
                covariance[second, first] = value
        return (covariance + covariance.T) / 2.0

    def referee(self, tolerance: float) -> dict[str, Any]:
        """Recalculates normalized weighted means through an independent path.

        Args:
            tolerance: Largest absolute difference counted as agreement.

        Returns:
            A dictionary with the method name, the tolerance, an overall
            "passed" flag, and one record per period (period label,
            recomputed estimate, primary estimate, absolute difference, pass
            flag, arm row counts, propensity range, the method name, and the
            recomputed arm means).
        """
        records = []
        for item in self.fitted:
            propensity = numpy.asarray(item["propensity"], dtype=float)
            clipped = numpy.asarray(item["clipped_propensity"], dtype=float)
            treatment = numpy.asarray(item["treatment"], dtype=float)
            outcome = numpy.asarray(item["outcome"], dtype=float)
            treated_count = int(item["treated_rows"])
            control_count = int(item["control_rows"])
            treated_weights = numpy.where(treatment == 1.0, 1.0 / clipped, 0.0)
            control_weights = numpy.where(
                treatment == 0.0, 1.0 / (1.0 - clipped), 0.0
            )
            treated_mean = float(
                numpy.sum(treated_weights * outcome)
                / numpy.sum(treated_weights)
            )
            control_mean = float(
                numpy.sum(control_weights * outcome)
                / numpy.sum(control_weights)
            )
            primary = float(item["estimate"])
            reference_estimate = treated_mean - control_mean
            difference = abs(primary - reference_estimate)
            records.append(
                {
                    "period": str(item["period"]),
                    "estimate": reference_estimate,
                    "primary_estimate": primary,
                    "absolute_difference": difference,
                    "passed": difference <= tolerance,
                    "treated_rows": treated_count,
                    "control_rows": control_count,
                    "propensity_range": [
                        float(numpy.min(propensity)),
                        float(numpy.max(propensity)),
                    ],
                    "independent_method": "direct_normalized_weighted_means",
                    "treated_mean": treated_mean,
                    "control_mean": control_mean,
                }
            )
        passed = all(bool(record["passed"]) for record in records)
        if not passed:
            logger.warning(
                "independent recomputation disagrees beyond tolerance %g",
                tolerance,
            )
        return {
            "method": "independent_direct_hajek_recalculation",
            "tolerance": tolerance,
            "passed": passed,
            "periods": records,
        }
