"""Period contrasts and weights, covariance and the independent recomputation.

The propensity of each period is fitted by `sequential.weighting.Logit`
and the effective sample sizes are `sequential.weighting.Weights.kish`,
so the two panel estimators share one fit and one Kish size.
"""

from collections.abc import Sequence
import dataclasses
import logging
import math
from typing import Any
from typing import ClassVar

import numpy

from scmle.contracts import errors
from scmle.evaluation.longitudinal.declaration import Config
from scmle.evaluation.longitudinal.declaration import Period
from scmle.evaluation.sequential.weighting import Weights

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Contrast:
    """One period's Hajek contrast and its influence values.

    Attributes:
        estimate: The treated weighted mean minus the control weighted mean.
        lower: The lower bound of the common propensity support.
        upper: The upper bound of the common propensity support.
        treated: Kish effective sample size of the treated weights.
        control: Kish effective sample size of the control weights.
        influence: The influence value of every row.
        means: The treated and the control weighted means.
    """

    estimate: float
    lower: float
    upper: float
    treated: float
    control: float
    influence: numpy.ndarray
    means: tuple[float, float]


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Wave:
    """One fitted period, kept until the covariance is known.

    Attributes:
        period: The period's label.
        rows: Number of rows in the period.
        treated: Number of treated rows.
        control: Number of control rows.
        propensity: Fitted propensity of every row, before clipping.
        clipped: The propensities clipped to the policy bound.
        treatment: Treatment indicator of every row (0 or 1).
        outcome: Outcome of every row.
        subjects: Subject identity of every row, in row order.
        iterations: Newton iterations the propensity fit used.
        contrast: The period's Hajek contrast.
    """

    period: str
    rows: int
    treated: int
    control: int
    propensity: numpy.ndarray
    clipped: numpy.ndarray
    treatment: numpy.ndarray
    outcome: numpy.ndarray
    subjects: tuple[Any, ...]
    iterations: int
    contrast: Contrast

    @property
    def fraction(self) -> float:
        """The share of rows whose propensity the clip changed.

        Returns:
            A value in [0, 1].
        """
        return float(numpy.mean(self.propensity != self.clipped))

    @property
    def low(self) -> float:
        """The smallest fitted propensity before clipping.

        Returns:
            The minimum propensity.
        """
        return float(numpy.min(self.propensity))

    @property
    def high(self) -> float:
        """The largest fitted propensity before clipping.

        Returns:
            The maximum propensity.
        """
        return float(numpy.max(self.propensity))

    def assemble(self, variance: float, critical: float) -> Period:
        """Builds the serializable period result once covariance is known.

        Args:
            variance: Variance of the period estimate; negative values are
                treated as zero.
            critical: Normal quantile that scales the standard error into
                the interval half-width.

        Returns:
            The period estimate with its standard error, interval, and fit
            diagnostics, marked as converged.
        """
        deviation = math.sqrt(max(float(variance), 0.0))
        estimate = float(self.contrast.estimate)
        return Period(
            period=self.period,
            estimate=estimate,
            standard_error=deviation,
            interval=(
                estimate - critical * deviation,
                estimate + critical * deviation,
            ),
            rows=self.rows,
            treated=self.treated,
            control=self.control,
            propensity_min=self.low,
            propensity_max=self.high,
            clipped=self.fraction,
            effective_sample_size_treated=float(self.contrast.treated),
            effective_sample_size_control=float(self.contrast.control),
            converged=True,
            iterations=self.iterations,
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Weighting:
    """Weighs one period's contrast under the policy's support checks.

    Attributes:
        policy: Supplies the effective-sample-size floor.
    """

    policy: Config

    def weigh(
        self,
        propensity: numpy.ndarray,
        clipped: numpy.ndarray,
        treatment: numpy.ndarray,
        outcome: numpy.ndarray,
        period: Any,
    ) -> Contrast:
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
            mean of each arm.

        Raises:
            InputError: If the treated and control propensity ranges do not
                overlap, an arm has no weighted support, or an arm's
                effective sample size is below the policy minimum.
        """
        treated = propensity[treatment == 1.0]
        control = propensity[treatment == 0.0]
        lower = float(max(numpy.min(treated), numpy.min(control)))
        upper = float(min(numpy.max(treated), numpy.max(control)))
        if lower >= upper:
            raise errors.InputError(
                f"period {period!r} has insufficient propensity overlap"
            )
        treated_weights = treatment / clipped
        control_weights = (1.0 - treatment) / (1.0 - clipped)
        treated_sum = float(numpy.sum(treated_weights))
        control_sum = float(numpy.sum(control_weights))
        if treated_sum <= 0.0 or control_sum <= 0.0:
            raise errors.InputError(
                f"period {period!r} has no weighted support"
            )
        treated_mean = float(numpy.sum(treated_weights * outcome) / treated_sum)
        control_mean = float(numpy.sum(control_weights * outcome) / control_sum)
        influence = treated_weights * (outcome - treated_mean) / (
            treated_sum / len(outcome)
        ) - control_weights * (outcome - control_mean) / (
            control_sum / len(outcome)
        )
        treated_size = Weights(values=treated_weights).kish()
        control_size = Weights(values=control_weights).kish()
        minimum = self.policy.minimum_effective_sample_size
        if treated_size < minimum or control_size < minimum:
            logger.debug(
                "period %r refused: effective sizes %.2f and %.2f below %.2f",
                period,
                treated_size,
                control_size,
                minimum,
            )
            raise errors.InputError(
                f"period {period!r} has insufficient effective sample size"
            )
        return Contrast(
            estimate=treated_mean - control_mean,
            lower=lower,
            upper=upper,
            treated=treated_size,
            control=control_size,
            influence=influence,
            means=(treated_mean, control_mean),
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Check:
    """The independent recomputation of one period's estimate.

    Attributes:
        period: The period's label.
        estimate: The recomputed estimate.
        primary: The primary estimate.
        tolerance: Largest absolute difference counted as agreement.
        treated: Number of treated rows.
        control: Number of control rows.
        bounds: The smallest and largest fitted propensity.
        means: The recomputed treated and control weighted means.
        method: The name of the independent calculation.
    """

    method: ClassVar[str] = "direct_normalized_weighted_means"

    period: str
    estimate: float
    primary: float
    tolerance: float
    treated: int
    control: int
    bounds: tuple[float, float]
    means: tuple[float, float]

    @classmethod
    def recompute(cls, wave: Wave, tolerance: float) -> "Check":
        """Recomputes a period's normalized weighted means directly.

        Args:
            wave: The fitted period.
            tolerance: Largest absolute difference counted as agreement.

        Returns:
            The recomputed estimate beside the primary one.
        """
        treatment = numpy.asarray(wave.treatment, dtype=float)
        clipped = numpy.asarray(wave.clipped, dtype=float)
        outcome = numpy.asarray(wave.outcome, dtype=float)
        treated = numpy.where(treatment == 1.0, 1.0 / clipped, 0.0)
        control = numpy.where(treatment == 0.0, 1.0 / (1.0 - clipped), 0.0)
        treated_mean = float(numpy.sum(treated * outcome) / numpy.sum(treated))
        control_mean = float(numpy.sum(control * outcome) / numpy.sum(control))
        return cls(
            period=str(wave.period),
            estimate=treated_mean - control_mean,
            primary=float(wave.contrast.estimate),
            tolerance=tolerance,
            treated=int(wave.treated),
            control=int(wave.control),
            bounds=(wave.low, wave.high),
            means=(treated_mean, control_mean),
        )

    @property
    def difference(self) -> float:
        """The absolute difference of the primary and recomputed estimates.

        Returns:
            A non-negative value.
        """
        return abs(self.primary - self.estimate)

    @property
    def passed(self) -> bool:
        """Whether the two estimates agree within the tolerance.

        Returns:
            True when `difference` is at most `tolerance`.
        """
        return self.difference <= self.tolerance

    def encode(self) -> dict[str, Any]:
        """Returns the period record as the reference stores it.

        Returns:
            The period label, both estimates, their difference, the pass
            flag, the arm row counts, the propensity range, the method name
            and the recomputed arm means.
        """
        return {
            "period": self.period,
            "estimate": self.estimate,
            "primary_estimate": self.primary,
            "absolute_difference": self.difference,
            "passed": self.passed,
            "treated_rows": self.treated,
            "control_rows": self.control,
            "propensity_range": list(self.bounds),
            "independent_method": self.method,
            "treated_mean": self.means[0],
            "control_mean": self.means[1],
        }


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Reference:
    """The independent recomputation of every period's estimate.

    Attributes:
        tolerance: Largest absolute difference counted as agreement.
        checks: One recomputation per period, in period order.
        method: The name of the recomputation.
    """

    method: ClassVar[str] = "independent_direct_hajek_recalculation"

    tolerance: float
    checks: tuple[Check, ...]

    @property
    def passed(self) -> bool:
        """Whether every period agrees within the tolerance.

        Returns:
            True when every check passed.
        """
        return all(check.passed for check in self.checks)

    def encode(self) -> dict[str, Any]:
        """Returns the reference record as the estimation stores it.

        Returns:
            The method name, the tolerance, the overall pass flag and one
            record per period.
        """
        return {
            "method": self.method,
            "tolerance": self.tolerance,
            "passed": self.passed,
            "periods": [check.encode() for check in self.checks],
        }


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Periods:
    """The fitted periods of one run, in period order.

    Attributes:
        fitted: One `Wave` per period.
    """

    fitted: Sequence[Wave]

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
        aligned: list[dict[Any, float]] = []
        for item in fitted:
            influence = numpy.asarray(item.contrast.influence, dtype=float)
            values = {
                subject: float(value / item.rows)
                for subject, value in zip(item.subjects, influence, strict=True)
            }
            mean = float(numpy.mean(list(values.values())))
            aligned.append(
                {subject: value - mean for subject, value in values.items()}
            )
        for first in range(periods):
            for second in range(first, periods):
                shared = set(aligned[first]).intersection(aligned[second])
                if not shared:
                    value = 0.0
                else:
                    value = sum(
                        aligned[first][subject] * aligned[second][subject]
                        for subject in shared
                    )
                    if first == second and len(shared) > 1:
                        value *= len(shared) / (len(shared) - 1)
                covariance[first, second] = value
                covariance[second, first] = value
        return (covariance + covariance.T) / 2.0

    def referee(self, tolerance: float) -> Reference:
        """Recalculates normalized weighted means through an independent path.

        Args:
            tolerance: Largest absolute difference counted as agreement.

        Returns:
            One recomputation per period and the overall verdict.
        """
        reference = Reference(
            tolerance=tolerance,
            checks=tuple(
                Check.recompute(item, tolerance) for item in self.fitted
            ),
        )
        if not reference.passed:
            logger.warning(
                "independent recomputation disagrees beyond tolerance %g",
                tolerance,
            )
        return reference
