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

The weights are those `compare` averages: capped at `Config.weight`. A
capped subject's weight does not move with the coefficients, so its
derivative is zero; the cap and a trimming rule's kept set are treated as
fixed, as Crump et al. (2009) treat theirs.
"""

import dataclasses

import numpy

from scmle.contracts import errors
from scmle.evaluation.sequential.weighting import RIDGE


@dataclasses.dataclass(frozen=True, slots=True)
class Fit:
    """One fitted propensity model of one period.

    Attributes:
        covariates: Subjects by features, without the intercept column the
            fit adds (`weighting.regress`).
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


def propagate(
    fits: list[Fit],
    masks: tuple[numpy.ndarray, numpy.ndarray],
    cumulative: numpy.ndarray,
    cap: float,
    outcome: numpy.ndarray,
    means: tuple[float, float],
) -> numpy.ndarray:
    """The influence of every subject on both regime means.

    Args:
        fits: Every propensity model the weights multiply, any order.
        masks: Subjects following the target and the comparator regime.
        cumulative: Untruncated cumulative weight per subject.
        cap: The weight cap; `cumulative` above it is held at it.
        outcome: Final-period outcome per subject.
        means: The target and comparator weighted means.

    Returns:
        Subjects by 2 (target, comparator): each subject's influence on
        each mean, so that the transposed product with itself is the
        sandwich covariance of the two means.

    Raises:
        InputError: If a model's information matrix is singular.
    """
    weights = numpy.minimum(cumulative, cap)
    moving = (cumulative <= cap).astype(float)
    influence = numpy.zeros((len(outcome), len(masks)), dtype=float)
    for column, (mask, mean) in enumerate(zip(masks, means, strict=True)):
        selected = mask.astype(float)
        residual = selected * (outcome - mean)
        total = float(numpy.sum(selected * weights))
        influence[:, column] = residual * weights
        for fit in fits:
            design = numpy.column_stack(
                (numpy.ones(len(outcome)), fit.covariates)
            )
            gap = fit.treatment - fit.probability
            # dW / dtheta per subject: W * sign * (a - e) * x.
            slope = (weights * moving * fit.sign * gap)[:, None] * design
            gradient = residual @ slope
            information = design.T @ (
                (fit.probability * (1.0 - fit.probability))[:, None] * design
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
