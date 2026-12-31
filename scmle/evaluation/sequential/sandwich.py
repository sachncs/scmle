"""Propagates propensity-estimation uncertainty into the regime means.

The regime means, the numerator and the denominator propensity models of
every period are one stack of estimating equations (an M-estimator): the
logistic score `x (a - e(x; theta))` of each model and, per regime r, the
normalized weighted mean `sum 1_r W(theta) (Y - mu_r) = 0`. The sandwich
variance of the stack (Lunceford and Davidian 2004, section 3.2; Stefanski
and Boos 2002) gives each subject the influence on mu_r

    (1_r W (Y - mu_r) + G_r' H^-1 x (a - e)) / S_r,

summed over the models, where `S_r` is the regime's weight sum, `H` a
model's information `sum e (1 - e) x x'`, and `G_r = sum 1_r (Y - mu_r)
dW / dtheta` the derivative of the mean equation in the model's
coefficients. Ignoring the second term, as the influence of the weighted
mean alone does, treats the fitted propensities as known; with a correctly
specified propensity model fitted by maximum likelihood, that overstates
the variance of the inverse-probability-weighted mean (their section 3.2:
the estimated propensity is at least as efficient as the true one).

The weights are those `estimator.Estimator.compare` averages: capped at
`Config.weight`. A capped subject's weight does not move with the
coefficients, so its derivative is zero; the cap and a trimming rule's
kept set are treated as fixed, as Crump et al. (2009) treat theirs.
"""

import dataclasses
import logging

import numpy

from scmle.contracts import errors
from scmle.evaluation.sequential.weighting import RIDGE

logger = logging.getLogger(__name__)

# Subjects whose per-subject Jacobians `Stack.jackknife` holds in memory at
# once: each takes d * d floats for a stack of d parameters, so a block of
# 2,048 subjects of a 50-parameter stack takes 41 MB. It bounds memory only;
# the result does not depend on it.
BLOCK = 2048


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Fit:
    """One fitted propensity model of one period.

    Attributes:
        covariates: Subjects by features, without the intercept column the
            fit adds (`weighting.Logit.fit`).
        treatment: Treatment indicator per subject (0 or 1).
        probability: Fitted chance of treatment per subject.
        sign: +1 for a numerator model (the weight rises with its fitted
            chance of the observed treatment) and -1 for a denominator
            model (the weight falls).
    """

    covariates: numpy.ndarray
    treatment: numpy.ndarray
    probability: numpy.ndarray
    sign: float


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Stack:
    """The weighted regime means and the models their weights multiply.

    Attributes:
        fits: Every propensity model the weights multiply, any order.
        masks: Subjects following the target and the comparator regime.
        cumulative: Untruncated cumulative weight per subject.
        cap: The weight cap; `cumulative` above it is held at it.
        outcome: Final-period outcome per subject.
        means: The target and comparator weighted means.
    """

    fits: list[Fit]
    masks: tuple[numpy.ndarray, numpy.ndarray]
    cumulative: numpy.ndarray
    cap: float
    outcome: numpy.ndarray
    means: tuple[float, float]

    def propagate(self) -> numpy.ndarray:
        """The influence of every subject on both regime means.

        Returns:
            Subjects by 2 (target, comparator): each subject's influence on
            each mean, so that the transposed product with itself is the
            sandwich covariance of the two means.

        Raises:
            InputError: If a model's information matrix is singular.
        """
        outcome = self.outcome
        weights = numpy.minimum(self.cumulative, self.cap)
        moving = (self.cumulative <= self.cap).astype(float)
        influence = numpy.zeros((len(outcome), len(self.masks)), dtype=float)
        for column, (mask, mean) in enumerate(
            zip(self.masks, self.means, strict=True)
        ):
            selected = mask.astype(float)
            residual = selected * (outcome - mean)
            total = float(numpy.sum(selected * weights))
            influence[:, column] = residual * weights
            for fit in self.fits:
                design = numpy.column_stack(
                    (numpy.ones(len(outcome)), fit.covariates)
                )
                gap = fit.treatment - fit.probability
                # dW / dtheta per subject: W * sign * (a - e) * x.
                slope = (weights * moving * fit.sign * gap)[:, None] * design
                gradient = residual @ slope
                information = design.T @ (
                    (fit.probability * (1.0 - fit.probability))[:, None]
                    * design
                ) + RIDGE * numpy.eye(design.shape[1])
                try:
                    direction = numpy.linalg.solve(information, gradient)
                except numpy.linalg.LinAlgError as error:
                    raise errors.InputError(
                        "propensity information is singular"
                    ) from error
                influence[:, column] += (design @ direction) * gap
            influence[:, column] /= total
        return influence

    def differentiate(self, part: slice) -> tuple[numpy.ndarray, numpy.ndarray]:
        """The estimating functions of some subjects and their Jacobians.

        The parameters are every model's coefficients in `fits` order, then
        the target and comparator means. A model's function is its logistic
        score `x (a - e)`; a mean's is `1_r W (Y - mu_r)`, `W` the capped
        weight, whose derivative in a model's coefficients is
        `W sign (a - e) x` below the cap and zero above it (`propagate`).

        Args:
            part: The subjects, a slice of the rows.

        Returns:
            Subjects by parameters: each subject's estimating functions; and
            subjects by parameters by parameters: the derivative of each
            subject's functions (rows) in the parameters (columns).
        """
        outcome = self.outcome[part]
        cumulative = self.cumulative[part]
        weights = numpy.minimum(cumulative, self.cap)
        moving = (cumulative <= self.cap).astype(float)
        selected = [mask[part].astype(float) for mask in self.masks]
        residuals = [
            chosen * (outcome - mean)
            for chosen, mean in zip(selected, self.means, strict=True)
        ]
        sizes = [1 + fit.covariates.shape[1] for fit in self.fits]
        total = sum(sizes)
        count = total + len(selected)
        functions = numpy.zeros((len(outcome), count), dtype=float)
        jacobians = numpy.zeros((len(outcome), count, count), dtype=float)
        start = 0
        for fit, size in zip(self.fits, sizes, strict=True):
            block = slice(start, start + size)
            design = numpy.column_stack(
                (numpy.ones(len(outcome)), fit.covariates[part])
            )
            probability = fit.probability[part]
            gap = fit.treatment[part] - probability
            functions[:, block] = design * gap[:, None]
            jacobians[:, block, block] = -(
                (probability * (1.0 - probability))[:, None, None]
                * design[:, :, None]
                * design[:, None, :]
            )
            slope = (weights * moving * fit.sign * gap)[:, None] * design
            for column, residual in enumerate(residuals):
                jacobians[:, total + column, block] = residual[:, None] * slope
            start += size
        for column, (chosen, residual) in enumerate(
            zip(selected, residuals, strict=True)
        ):
            functions[:, total + column] = residual * weights
            jacobians[:, total + column, total + column] = -(chosen * weights)
        return functions, jacobians

    def jackknife(self) -> numpy.ndarray:
        """Each subject's leave-one-out change of both regime means, one step.

        The small-sample correction of the sandwich: the approximate
        jackknife of the whole stack, the HC3 variance of MacKinnon and
        White (1985) carried to M-estimators. Deleting subject i moves the
        estimates by `(A - A_i)^-1 psi_i`, one Newton step from the full
        fit, where `A` is the Jacobian of the summed estimating functions
        and `A_i`, `psi_i` are the subject's own; `propagate` is
        `-A^-1 psi_i`, the limit in which no subject has leverage. The sum
        of squares of these changes is the jackknife variance without its
        centring, the HC3 form, which Long and Ervin (2000) found the most
        reliable of the heteroskedasticity-consistent variances in samples
        below 250. It is used rather than a degrees-of-freedom factor (HC1,
        `n / (n - p)`): with 400 subjects and the dozen parameters of two
        periods HC1 widens the variance by 3%, while the shortfall (about
        12% on `worlds.regimes` panels) comes from the heavily weighted
        subjects, whose leverage `w_i / S_r` on a weighted mean HC3
        measures and HC1 averages away. For a weighted mean alone it is the
        exact leave-one-out change `w_i (Y_i - mu_r) / (S_r - w_i)`.

        Returns:
            Subjects by 2 (target, comparator): each subject's full-sample
            mean minus its leave-one-out mean, so that the transposed
            product with itself is the corrected covariance of the two
            means.

        Raises:
            InputError: If the Jacobian without some subject is singular,
                as when that subject alone follows a regime.
        """
        rows = len(self.outcome)
        parts = [slice(start, start + BLOCK) for start in range(0, rows, BLOCK)]
        summed = self.differentiate(parts[0])[1].sum(axis=0)
        for part in parts[1:]:
            summed = summed + self.differentiate(part)[1].sum(axis=0)
        total = summed.shape[0] - len(self.masks)
        summed[numpy.arange(total), numpy.arange(total)] -= RIDGE
        changes = []
        for part in parts:
            functions, jacobians = self.differentiate(part)
            try:
                moved = numpy.linalg.solve(
                    summed[None, :, :] - jacobians, functions[:, :, None]
                )
            except numpy.linalg.LinAlgError as error:
                raise errors.InputError(
                    "a subject's deletion leaves the estimating equations "
                    "singular"
                ) from error
            changes.append(-moved[:, total:, 0])
        return numpy.concatenate(changes, axis=0)
