"""The ridge-logistic propensity fits, their support check and weights."""

import dataclasses
import logging
from typing import Any
from typing import TYPE_CHECKING

import numpy
from scipy import special
from scipy import stats

from scmle.contracts import errors
from scmle.evaluation.sequential.declaration import Config
from scmle.evaluation.sequential.declaration import MATRIX_NDIM

if TYPE_CHECKING:
    import scmle.evaluation.longitudinal.declaration

logger = logging.getLogger(__name__)

# The ridge on the logistic propensity fit's Hessian. It only keeps the
# Newton solve defined when a design is nearly collinear: against the
# information of n subjects (each row adding about e (1 - e) <= 1/4), a
# penalty of 1e-8 moves the coefficients by a relative 1e-8 / (n / 4), far
# below `Config.tolerance`, so the fit is the maximum-likelihood one.
# `sandwich.Stack.propagate` adds it to the same information.
RIDGE = 1e-8


# The chance, when every true propensity of a period lies inside the
# declared support `[clip, 1 - clip]`, that `Logit.overlap` refuses the
# period anyway. It is spent across the subjects, both tails and the periods
# (Bonferroni), so a refusal means some subject's propensity lies outside
# the support beyond its simultaneous sampling error. 0.001 keeps the false
# refusals below a fifth of one Monte Carlo standard error of the
# calibration's 1,786-trial coverage check (sqrt(0.95 * 0.05 / 1786) =
# 0.0052, a fifth of it 0.00103): they cannot move the measured coverage.
SUPPORT = 0.001


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Logit:
    """A deterministic ridge-logistic propensity model of one period.

    Attributes:
        covariates: Subjects by features the model was fitted on, without
            the intercept column the fit adds.
        coefficients: The intercept followed by one coefficient per
            feature.
        probability: The fitted chance of treatment of each subject.
        iterations: The Newton iterations the fit used.
    """

    covariates: numpy.ndarray
    coefficients: numpy.ndarray
    probability: numpy.ndarray
    iterations: int = 0

    @classmethod
    def fit(
        cls,
        covariates: numpy.ndarray,
        treatment: numpy.ndarray,
        policy: "Config | scmle.evaluation.longitudinal.declaration.Config",
    ) -> "Logit":
        """Fits the ridge-logistic propensity by bounded Newton steps.

        The sequential and the longitudinal estimators both fit their
        propensities here, each under its own policy.

        Args:
            covariates: Two-dimensional matrix, subjects by features,
                without an intercept column; one is added.
            treatment: Treatment indicator per subject (0 or 1).
            policy: A sequential or longitudinal policy; supplies the
                iteration limit and convergence tolerance.

        Returns:
            The fitted model, with each subject's fitted probability and
            the iterations used.

        Raises:
            InputError: If `covariates` is not two-dimensional, its rows do
                not match `treatment`, the Hessian is singular, a step is not
                finite, or the fit does not converge within
                `policy.iterations`.
        """
        if covariates.ndim != MATRIX_NDIM:
            raise errors.InputError(
                "covariates must be a two-dimensional matrix"
            )
        if len(covariates) != len(treatment):
            raise errors.InputError(
                "covariates and treatment must have matching rows"
            )
        design = numpy.column_stack((numpy.ones(len(treatment)), covariates))
        coefficients = numpy.zeros(design.shape[1], dtype=float)
        ridge = RIDGE * numpy.eye(design.shape[1])
        for iteration in range(1, policy.iterations + 1):
            probabilities = special.expit(design @ coefficients)
            variance = numpy.maximum(
                probabilities * (1.0 - probabilities), 1e-12
            )
            gradient = (
                design.T @ (probabilities - treatment) + RIDGE * coefficients
            )
            hessian = design.T @ (variance[:, None] * design) + ridge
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
                return cls(
                    covariates=covariates,
                    coefficients=coefficients,
                    probability=special.expit(design @ coefficients),
                    iterations=iteration,
                )
        raise errors.InputError(
            "propensity model did not converge within policy bound"
        )

    def predict(self, covariates: numpy.ndarray) -> numpy.ndarray:
        """The chance of treatment the fitted model gives each row.

        Args:
            covariates: Subjects by features, without the intercept column.

        Returns:
            The fitted probability per subject.
        """
        design = numpy.column_stack((numpy.ones(len(covariates)), covariates))
        return special.expit(design @ self.coefficients)

    def overlap(self, period: Any, minimum: float, periods: int) -> int:
        """Refuses a period whose propensities leave the support beyond error.

        A fitted propensity outside `[minimum, 1 - minimum]` is not by
        itself evidence that the true one is: at the extreme covariates the
        logistic fit's own sampling error carries it out (on
        `worlds.regimes` panels, 113 of the 120 refusals of the earlier
        rule, which refused on any fitted value outside, had every true
        propensity inside). The period is refused only when some subject's
        logit lies outside the support's logits by more than `z` of its
        standard errors, `z` the normal quantile of
        `SUPPORT / (2 n periods)`; the standard error is `sqrt(x' H^-1 x)`,
        `H` the fit's information. A handful of fitted extremes within
        their error stays: the doubly robust mean (`augmentation`) caps
        their weight and corrects with the outcome model.

        Args:
            period: Period value, used in the error message.
            minimum: Smallest allowed probability; the largest allowed is
                `1 - minimum`.
            periods: Periods judged, among which `SUPPORT` is spent.

        Returns:
            The subjects whose fitted propensity lies outside the support
            but within its sampling error of it.

        Raises:
            InputError: If some subject's propensity lies outside the
                support beyond its simultaneous sampling error, or the
                information is singular.
        """
        propensity = self.probability
        design = numpy.column_stack(
            (numpy.ones(len(self.covariates)), self.covariates)
        )
        information = design.T @ (
            (propensity * (1.0 - propensity))[:, None] * design
        ) + RIDGE * numpy.eye(design.shape[1])
        try:
            inverse = numpy.linalg.inv(information)
        except numpy.linalg.LinAlgError as error:
            raise errors.InputError(
                "propensity information is singular"
            ) from error
        spread = numpy.sqrt(
            numpy.einsum("ij,jk,ik->i", design, inverse, design)
        )
        critical = float(
            stats.norm.isf(SUPPORT / (2.0 * len(design) * periods))
        )
        logit = special.logit(propensity)
        bound = float(special.logit(minimum))
        beyond = (logit + critical * spread < bound) | (
            logit - critical * spread > -bound
        )
        if beyond.any():
            logger.debug(
                "positivity refused: %d subjects beyond the support's error",
                int(numpy.sum(beyond)),
            )
            raise errors.InputError(
                f"period {period!r} violates declared positivity support "
                f"[{minimum}, {1.0 - minimum}] beyond the propensity fit's "
                "sampling error"
            )
        return int(
            numpy.sum((propensity < minimum) | (propensity > 1 - minimum))
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Weights:
    """Non-negative weights of a set of subjects.

    Attributes:
        values: The weight of each subject.
    """

    values: numpy.ndarray

    def kish(self) -> float:
        """Returns the Kish effective sample size of the weights.

        The weights are read as floats first, so integer weights neither
        overflow nor round. Every estimator that reports an effective
        sample size (sequential, longitudinal, the shift weights, the causal
        and decision estimators) calls this one.

        Returns:
            The squared sum of the weights divided by the sum of their
            squares, or 0.0 when the sum of squares is not positive.
        """
        values = numpy.asarray(self.values, dtype=float)
        total = float(numpy.sum(values))
        squared = float(numpy.sum(values**2))
        if squared <= 0.0:
            return 0.0
        return total**2 / squared
