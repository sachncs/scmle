"""Propensity fits, regime means, covariance and the recomputation."""

import hashlib
import json
import math
from typing import Any

import numpy
import pandas
from scipy import special
from scipy import stats

from scmle.contracts import errors
from scmle.evaluation.sequential.declaration import Config
from scmle.evaluation.sequential.declaration import MATRIX_NDIM
from scmle.evaluation.sequential.report import Estimate

# The ridge on the logistic propensity fit's Hessian. It only keeps the
# Newton solve defined when a design is nearly collinear: against the
# information of n subjects (each row adding about e (1 - e) <= 1/4), a
# penalty of 1e-8 moves the coefficients by a relative 1e-8 / (n / 4), far
# below `Config.tolerance`, so the fit is the maximum-likelihood one.
# `sandwich.propagate` adds it to the same information.
RIDGE = 1e-8


def regress(
    covariates: numpy.ndarray,
    treatment: numpy.ndarray,
    policy: Config,
) -> tuple[numpy.ndarray, int]:
    """Fits a deterministic ridge-logistic propensity by bounded Newton steps.

    Args:
        covariates: Two-dimensional matrix, subjects by features, without an
            intercept column; one is added.
        treatment: Treatment indicator per subject (0 or 1).
        policy: Supplies the iteration limit and convergence tolerance.

    Returns:
        A tuple of the fitted treatment probability for each subject and
        the number of iterations used.

    Raises:
        InputError: As `solve` raises.
    """
    coefficients, iterations = solve(covariates, treatment, policy)
    return predict(covariates, coefficients), iterations


def predict(
    covariates: numpy.ndarray, coefficients: numpy.ndarray
) -> numpy.ndarray:
    """The chance of treatment a fitted propensity model gives each row.

    Args:
        covariates: Subjects by features, without the intercept column.
        coefficients: The intercept followed by one coefficient per
            feature, from `solve`.

    Returns:
        The fitted probability per subject.
    """
    design = numpy.column_stack((numpy.ones(len(covariates)), covariates))
    return special.expit(design @ coefficients)


def solve(
    covariates: numpy.ndarray,
    treatment: numpy.ndarray,
    policy: Config,
) -> tuple[numpy.ndarray, int]:
    """The coefficients of the ridge-logistic propensity, by Newton steps.

    Args:
        covariates: Two-dimensional matrix, subjects by features, without an
            intercept column; one is added.
        treatment: Treatment indicator per subject (0 or 1).
        policy: Supplies the iteration limit and convergence tolerance.

    Returns:
        The intercept and feature coefficients, and the iterations used.

    Raises:
        InputError: If `covariates` is not two-dimensional, its rows do not
            match `treatment`, the Hessian is singular, a step is not
            finite, or the fit does not converge within
            `policy.iterations`.
    """
    if covariates.ndim != MATRIX_NDIM:
        raise errors.InputError("covariates must be a two-dimensional matrix")
    if len(covariates) != len(treatment):
        raise errors.InputError(
            "covariates and treatment must have matching rows"
        )
    design = numpy.column_stack((numpy.ones(len(treatment)), covariates))
    coefficients = numpy.zeros(design.shape[1], dtype=float)
    ridge_matrix = RIDGE * numpy.eye(design.shape[1])
    for iteration in range(1, policy.iterations + 1):
        probabilities = special.expit(design @ coefficients)
        variance = numpy.maximum(probabilities * (1.0 - probabilities), 1e-12)
        gradient = design.T @ (probabilities - treatment) + RIDGE * coefficients
        hessian = design.T @ (variance[:, None] * design) + ridge_matrix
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
            return coefficients, iteration
    raise errors.InputError(
        "propensity model did not converge within policy bound"
    )


# The chance, when every true propensity of a period lies inside the
# declared support `[clip, 1 - clip]`, that `overlap` refuses the period
# anyway. It is spent across the subjects, both tails and the periods
# (Bonferroni), so a refusal means some subject's propensity lies outside
# the support beyond its simultaneous sampling error. 0.001 keeps the false
# refusals below a fifth of one Monte Carlo standard error of the
# calibration's 1,786-trial coverage check (sqrt(0.95 * 0.05 / 1786) =
# 0.0052, a fifth of it 0.00103): they cannot move the measured coverage.
SUPPORT = 0.001


def confound(matrices: dict[str, numpy.ndarray], index: int) -> numpy.ndarray:
    """The covariates of a period's denominator propensity model.

    Args:
        matrices: The panel as arrays, from `tabulate`.
        index: Position of the period.

    Returns:
        Subjects by features: the treatment history before the period, the
        baseline covariates and the period's time-varying covariates.
    """
    return numpy.column_stack(
        (
            matrices["treatment"][:, :index],
            matrices["baseline"],
            matrices["time_varying"][:, index, :],
        )
    )


def overlap(
    covariates: numpy.ndarray,
    propensity: numpy.ndarray,
    period: Any,
    minimum: float,
    periods: int,
) -> int:
    """Refuses a period whose propensities leave the support beyond error.

    A fitted propensity outside `[minimum, 1 - minimum]` is not by itself
    evidence that the true one is: at the extreme covariates the logistic
    fit's own sampling error carries it out (on `worlds.regimes` panels,
    113 of the 120 refusals of the earlier rule, which refused on any
    fitted value outside, had every true propensity inside). The period
    is refused only when some subject's logit lies outside the support's
    logits by more than `z` of its standard errors, `z` the normal
    quantile of `SUPPORT / (2 n periods)`; the standard error is
    `sqrt(x' H^-1 x)`, `H` the fit's information. A handful of fitted
    extremes within their error stays: the doubly robust mean
    (`augmentation`) caps their weight and corrects with the outcome
    model.

    Args:
        covariates: Subjects by features of the period's denominator model,
            without the intercept.
        propensity: Its fitted probabilities.
        period: Period value, used in the error message.
        minimum: Smallest allowed probability; the largest allowed is
            `1 - minimum`.
        periods: Periods judged, among which `SUPPORT` is spent.

    Returns:
        The subjects whose fitted propensity lies outside the support but
        within its sampling error of it.

    Raises:
        InputError: If some subject's propensity lies outside the support
            beyond its simultaneous sampling error, or the information is
            singular.
    """
    design = numpy.column_stack((numpy.ones(len(covariates)), covariates))
    information = design.T @ (
        (propensity * (1.0 - propensity))[:, None] * design
    ) + RIDGE * numpy.eye(design.shape[1])
    try:
        inverse = numpy.linalg.inv(information)
    except numpy.linalg.LinAlgError as error:
        raise errors.InputError("propensity information is singular") from error
    spread = numpy.sqrt(numpy.einsum("ij,jk,ik->i", design, inverse, design))
    critical = float(stats.norm.isf(SUPPORT / (2.0 * len(design) * periods)))
    logit = special.logit(propensity)
    bound = float(special.logit(minimum))
    beyond = (logit + critical * spread < bound) | (
        logit - critical * spread > -bound
    )
    if beyond.any():
        raise errors.InputError(
            f"period {period!r} violates declared positivity support "
            f"[{minimum}, {1.0 - minimum}] beyond the propensity fit's "
            "sampling error"
        )
    return int(numpy.sum((propensity < minimum) | (propensity > 1 - minimum)))


# The factor of Crump, Hotz, Imbens and Mitnik (2009, Theorem 1). Under
# homoskedastic outcomes the asymptotic variance of the weighted contrast on
# the subpopulation A is proportional to E[g | A] / P(A), g = 1 / (e (1 -
# e)); among the sets {g <= gamma}, it is least when gamma = 2 E[g | g <=
# gamma], so the optimal set keeps the propensities in [a, 1 - a] with
# 1 / (a (1 - a)) = gamma. For a wide spread of propensities a is near 0.1,
# their rule of thumb.
CRUMP = 2.0


def trim(propensity: numpy.ndarray) -> float:
    """The Crump et al. (2009) optimal trimming threshold of propensities.

    Args:
        propensity: Fitted probabilities, strictly inside (0, 1).

    Returns:
        The `a` of the band `[a, 1 - a]` to keep: 0.0 when the largest
        `g = 1 / (e (1 - e))` is at most `CRUMP` times its mean (nothing
        to trim); otherwise `1/2 - sqrt(1/4 - 1 / gamma)`, gamma being
        `CRUMP` times the mean of the smallest k values of g, for the
        largest k whose k-th value is at most that product.
    """
    values = numpy.sort(1.0 / (propensity * (1.0 - propensity)))
    if values[-1] <= CRUMP * float(numpy.mean(values)):
        return 0.0
    means = numpy.cumsum(values) / numpy.arange(1, len(values) + 1)
    kept = numpy.flatnonzero(values <= CRUMP * means)
    gamma = CRUMP * float(means[kept[-1]])
    return 0.5 - math.sqrt(max(0.25 - 1.0 / gamma, 0.0))


def kish(weights: numpy.ndarray) -> float:
    """Returns the Kish effective sample size for positive weights.

    Args:
        weights: Non-negative weights.

    Returns:
        The squared sum of the weights divided by the sum of their squares,
        or 0.0 when the sum of squares is not positive.
    """
    total = float(numpy.sum(weights))
    squared = float(numpy.sum(weights**2))
    if squared <= 0.0:
        return 0.0
    return total**2 / squared


def average(
    regime: str,
    treatment: int,
    mask: numpy.ndarray,
    weights: numpy.ndarray,
    outcome: numpy.ndarray,
    policy: Config,
    critical_value: float,
) -> Estimate:
    """Builds a normalized weighted regime mean and influence standard error.

    Args:
        regime: Name of the regime.
        treatment: Treatment value held in every period.
        mask: Boolean flag per subject for following the regime.
        weights: Capped cumulative weight per subject.
        outcome: Final-period outcome per subject.
        policy: Supplies the support and effective-sample-size minimums.
        critical_value: Normal quantile that scales the standard error into
            the interval half-width.

    Returns:
        The weighted mean over the selected subjects with its standard
        error, interval, row count, weight sum, and effective sample size.

    Raises:
        ValueError: If fewer than `policy.minimum_arm_rows` subjects follow
            the regime, their weights sum to zero or less, or their
            effective sample size is below the policy minimum.
    """
    selected_weights = weights[mask]
    selected_outcome = outcome[mask]
    if len(selected_weights) < policy.minimum_arm_rows:
        raise errors.InputError(
            f"regime {regime!r} has insufficient treatment-history support"
        )
    weight_sum = float(numpy.sum(selected_weights))
    if weight_sum <= 0.0:
        raise errors.InputError(f"regime {regime!r} has no weighted support")
    ess = kish(selected_weights)
    if ess < policy.minimum_effective_sample_size:
        raise errors.InputError(
            f"regime {regime!r} has insufficient effective sample size"
        )
    estimate = float(
        numpy.sum(selected_weights * selected_outcome) / weight_sum
    )
    influence = selected_weights * (selected_outcome - estimate) / weight_sum
    standard_error = math.sqrt(max(float(numpy.sum(influence**2)), 0.0))
    return Estimate(
        regime=regime,
        treatment=treatment,
        estimate=estimate,
        standard_error=standard_error,
        interval=(
            estimate - critical_value * standard_error,
            estimate + critical_value * standard_error,
        ),
        rows=len(selected_weights),
        weights=weight_sum,
        ess=ess,
    )


def covary(
    target_mask: numpy.ndarray,
    comparator_mask: numpy.ndarray,
    weights: numpy.ndarray,
    outcome: numpy.ndarray,
    target: Estimate,
    comparator: Estimate,
) -> numpy.ndarray:
    """Estimates subject-level covariance of two normalized regime means.

    Args:
        target_mask: Boolean flag per subject for following the target
            regime.
        comparator_mask: Boolean flag per subject for following the
            comparator regime.
        weights: Capped cumulative weight per subject.
        outcome: Final-period outcome per subject.
        target: Target regime estimate.
        comparator: Comparator regime estimate.

    Returns:
        A symmetric 2 by 2 array ordered target then comparator, holding
        sums over subjects of the products of the influence values.
    """
    target_influence = numpy.zeros(len(outcome), dtype=float)
    comparator_influence = numpy.zeros(len(outcome), dtype=float)
    target_influence[target_mask] = (
        weights[target_mask]
        * (outcome[target_mask] - target.estimate)
        / target.weights
    )
    comparator_influence[comparator_mask] = (
        weights[comparator_mask]
        * (outcome[comparator_mask] - comparator.estimate)
        / comparator.weights
    )
    return numpy.asarray(
        [
            [
                numpy.sum(target_influence**2),
                numpy.sum(target_influence * comparator_influence),
            ],
            [
                numpy.sum(target_influence * comparator_influence),
                numpy.sum(comparator_influence**2),
            ],
        ],
        dtype=float,
    )


def periodize(value: Any) -> str:
    """Converts a period value into a stable report label.

    Args:
        value: A period value from the time column.

    Returns:
        The ISO 8601 text for a timestamp, otherwise `str` of the value
        with NumPy scalars unwrapped first.
    """
    if isinstance(value, pandas.Timestamp):
        return value.isoformat()
    if isinstance(value, numpy.generic):
        value = value.item()
    return str(value)


def imprint(frame: pandas.DataFrame) -> str:
    """Returns a deterministic SHA-256 digest of the supplied frame.

    Args:
        frame: Frame to fingerprint.

    Returns:
        The hexadecimal digest covering the column names, dtypes, shape,
        and hashed row values including the index.

    Raises:
        ValueError: If the frame values cannot be hashed.
    """
    try:
        values = (
            pandas.util.hash_pandas_object(frame, index=True)
            .to_numpy()
            .tobytes()
        )
    except (TypeError, ValueError) as error:
        raise errors.InputError(
            "frame values must be hashable for fingerprinting"
        ) from error
    descriptor = json.dumps(
        {
            "columns": [str(column) for column in frame.columns],
            "dtypes": [str(dtype) for dtype in frame.dtypes],
            "shape": list(frame.shape),
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    digest = hashlib.sha256()
    digest.update(len(descriptor).to_bytes(8, "big"))
    digest.update(descriptor)
    digest.update(values)
    return digest.hexdigest()
