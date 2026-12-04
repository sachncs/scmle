"""The cross-fitted, outcome-augmented (doubly robust) regime means.

For a static regime that holds treatment `a` in every period, the mean
outcome under the regime is, by the iterated conditional expectations of
the g-formula (Bang and Robins 2005),

    Q_K = Y,   Q_t(H_t) = E[Q_{t+1} | A_0..A_t = a, H_t],   mu = E[Q_0],

with `H_t` the baseline covariates and the time-varying covariates up to
period t. Its efficient influence function (Robins 2000; van der Laan and
Gruber 2012) is

    Q_0 - mu + sum_t (C_t / pi_t) (Q_{t+1} - Q_t),

where `C_t` flags subjects whose treatment follows the regime through t
and `pi_t` is the product of their chances of doing so. The estimator is
the sample mean of that function: the outcome model's prediction plus,
period by period, the weighted residual of the next period's outcome
model. It is consistent when either the propensity models or the outcome
models are correct, and when both are its variance is the variance of the
influence function, the semiparametric bound. Because each weighted term
multiplies a residual `Q_{t+1} - Q_t` rather than the outcome itself, a
heavily weighted subject moves the mean by its residual, not by its
outcome, and the interval leans far less on the few subjects with the
largest weights than the inverse-weighted mean does.

Every nuisance model is cross-fitted (Chernozhukov et al. 2018): the
subjects are split into `FOLDS` folds and the propensity and outcome models
that a fold's subjects are evaluated with are fitted on the other folds
only. The estimate is then a sample mean of functions fitted
independently of the subject, its influence function carries no
own-observation fitting bias, and the variance is the plain variance of the
influence values, with no correction for the nuisance fits needed (their
error enters only through a product of the two models' errors).

The per-period weights are normalised to mean one over the subjects
following the regime through that period (Hajek's ratio form), the scale
of the stabilized weights, and capped at `Config.weight` as the stabilized
weights are; the cap is treated as fixed, as the inverse-weighted
estimator treats it.
"""

from collections.abc import Mapping
import dataclasses
from typing import Any

import numpy

from scmle.contracts import errors
from scmle.evaluation.sequential.declaration import Config
from scmle.evaluation.sequential.report import Estimate
from scmle.evaluation.sequential.weighting import confound
from scmle.evaluation.sequential.weighting import predict
from scmle.evaluation.sequential.weighting import solve

# The number of cross-fitting folds. Each nuisance model is fitted on a
# share (K - 1) / K of the subjects, so its variance is K / (K - 1) times the
# full-sample fit's: 1.25 at K = 5, and the estimator's error from it is a
# product of two such errors, second order. Chernozhukov et al. (2018,
# section 3) report that 4 or 5 folds already give the full-sample
# behaviour, while more folds only add fits; 5 is also the largest K that
# keeps a training set of 4/5 of the smallest panel `Config` admits (30
# subjects) above the 20 subjects a two-period history model needs.
FOLDS = 5


@dataclasses.dataclass(frozen=True, slots=True)
class Augmentation:
    """The cross-fitted pieces of one regime's doubly robust mean.

    Attributes:
        prediction: Subjects by periods + 1: the out-of-fold outcome model
            `Q_t` of each period, then the observed outcome `Q_K`.
        weights: Subjects by periods: the normalised, capped weight
            `C_t / pi_t` of each period, zero off the regime.
        estimate: The regime mean.
        influence: Each subject's influence value divided by the number of
            subjects, so its sum of squares is the variance of the mean.
    """

    prediction: numpy.ndarray
    weights: numpy.ndarray
    estimate: float
    influence: numpy.ndarray


def partition(subjects: int, policy: Config) -> numpy.ndarray:
    """Assigns each subject to a cross-fitting fold.

    Args:
        subjects: Number of subjects, in the estimator's subject order.
        policy: Supplies the seed, so the split is reproducible.

    Returns:
        A fold label in `0..FOLDS - 1` per subject, in sizes differing by at
        most one.
    """
    rng = numpy.random.default_rng(policy.seed)
    return rng.permutation(subjects) % FOLDS


def recall(matrices: dict[str, numpy.ndarray], index: int) -> numpy.ndarray:
    """The covariate history of a period's outcome model.

    Args:
        matrices: The panel as arrays, from `panel.tabulate`.
        index: Position of the period.

    Returns:
        Subjects by features: the baseline covariates and the time-varying
        covariates of every period up to and including this one. The
        treatment history is left out: the model is fitted only on the
        subjects whose treatment followed the regime, for whom it is fixed.
    """
    varying = matrices["time_varying"][:, : index + 1, :]
    return numpy.column_stack(
        (matrices["baseline"], varying.reshape(len(varying), -1))
    )


def project(
    covariates: numpy.ndarray,
    response: numpy.ndarray,
    evaluated: numpy.ndarray,
) -> numpy.ndarray:
    """Fits a least-squares outcome model and predicts with it.

    Args:
        covariates: Training subjects by features, without an intercept.
        response: The training subjects' response.
        evaluated: Subjects to predict for, by the same features.

    Returns:
        The fitted linear prediction per evaluated subject.

    Raises:
        InputError: If there are no more training subjects than
            coefficients, so the model's residual is not estimable.
    """
    design = numpy.column_stack((numpy.ones(len(covariates)), covariates))
    if len(design) <= design.shape[1]:
        raise errors.InputError(
            "an outcome model has no more training subjects than coefficients"
        )
    coefficients = numpy.linalg.lstsq(design, response, rcond=None)[0]
    return numpy.column_stack((numpy.ones(len(evaluated)), evaluated)) @ (
        coefficients
    )


def crossfit(
    matrices: dict[str, numpy.ndarray],
    policy: Config,
    value: int,
    folds: numpy.ndarray,
) -> tuple[numpy.ndarray, numpy.ndarray]:
    """Out-of-fold outcome models and regime chances of one regime.

    Args:
        matrices: The panel as arrays, from `panel.tabulate`.
        policy: Supplies the propensity fit bounds.
        value: Treatment the regime holds in every period.
        folds: Each subject's fold, from `partition`.

    Returns:
        Subjects by periods + 1, the outcome models `Q_0..Q_{K-1}` then
        the outcome; and subjects by periods, the cumulative chance
        `pi_t` of following the regime through each period at the
        subject's own covariates. Each subject's values come from models
        fitted without its fold.

    Raises:
        InputError: From the propensity fit (`weighting.solve`) or the
            outcome fit (`project`) of some fold.
    """
    treatment = matrices["treatment"]
    periods = treatment.shape[1]
    outcome = matrices["outcome"][:, -1]
    follows = numpy.cumprod(treatment == float(value), axis=1).astype(bool)
    prediction = numpy.zeros((len(outcome), periods + 1), dtype=float)
    prediction[:, periods] = outcome
    chance = numpy.ones((len(outcome), periods), dtype=float)
    for fold in range(FOLDS):
        held = folds == fold
        train = ~held
        response = outcome[train]
        for index in reversed(range(periods)):
            features = recall(matrices, index)
            kept = follows[train, index]
            fitted = project(features[train][kept], response[kept], features)
            prediction[held, index] = fitted[held]
            response = fitted[train]
        running = numpy.ones(int(held.sum()), dtype=float)
        for index in range(periods):
            covariates = confound(matrices, index)
            coefficients, ignored = solve(
                covariates[train], treatment[train, index], policy
            )
            treated = predict(covariates[held], coefficients)
            running = running * (treated if value == 1 else 1.0 - treated)
            chance[held, index] = running
    return prediction, chance


def augment(
    matrices: dict[str, numpy.ndarray],
    policy: Config,
    value: int,
    folds: numpy.ndarray,
) -> Augmentation:
    """The cross-fitted doubly robust mean of one regime.

    Args:
        matrices: The panel as arrays, from `panel.tabulate`.
        policy: Supplies the weight cap and the fit bounds.
        value: Treatment the regime holds in every period.
        folds: Each subject's fold, from `partition`.

    Returns:
        The pieces, the mean and each subject's influence on it.

    Raises:
        InputError: If no subject follows the regime through some period;
            the fits raise their own.
    """
    prediction, chance = crossfit(matrices, policy, value, folds)
    treatment = matrices["treatment"]
    follows = numpy.cumprod(treatment == float(value), axis=1).astype(bool)
    rows = len(prediction)
    weights = numpy.zeros(chance.shape, dtype=float)
    influence = (prediction[:, 0] - numpy.mean(prediction[:, 0])) / rows
    estimate = float(numpy.mean(prediction[:, 0]))
    for index in range(chance.shape[1]):
        kept = follows[:, index]
        if not kept.any():
            raise errors.InputError(
                f"no subject follows the regime {value} through period {index}"
            )
        raw = 1.0 / chance[kept, index]
        weights[kept, index] = numpy.minimum(
            raw / float(numpy.mean(raw)), policy.weight
        )
        residual = prediction[:, index + 1] - prediction[:, index]
        total = float(numpy.sum(weights[:, index]))
        term = float(numpy.sum(weights[:, index] * residual)) / total
        estimate += term
        influence = influence + weights[:, index] * (residual - term) / total
    return Augmentation(prediction, weights, estimate, influence)


def recompute(part: Augmentation) -> float:
    """A regime's doubly robust mean by an independent scalar path.

    Args:
        part: The regime's cross-fitted pieces.

    Returns:
        The mean of the first outcome model plus, period by period, the
        weighted mean residual of the next period's model, summed subject
        by subject in Python floats rather than by array reductions.
    """
    rows = part.prediction.tolist()
    weights = part.weights.tolist()
    total = sum(row[0] for row in rows) / len(rows)
    for index in range(part.weights.shape[1]):
        mass = sum(weight[index] for weight in weights)
        moved = sum(
            weight[index] * (row[index + 1] - row[index])
            for weight, row in zip(weights, rows, strict=True)
        )
        total += moved / mass
    return total


def audit(
    parts: tuple[Augmentation, Augmentation],
    regimes: tuple[Estimate, Estimate],
    tolerance: float,
) -> Mapping[str, Any]:
    """Recalculates both doubly robust regime means through `recompute`.

    Args:
        parts: The target and comparator regimes' cross-fitted pieces.
        regimes: The target and comparator estimates to compare against.
        tolerance: Largest absolute difference counted as agreement.

    Returns:
        A dictionary with the method name, the tolerance, an overall
        "passed" flag (true when every regime is within `tolerance`), one
        record per regime in target then comparator order (regime name,
        recomputed estimate, primary estimate, absolute difference, pass
        flag, rows following the regime, method name), and the recomputed
        contrast of target minus comparator.
    """
    records: list[Mapping[str, Any]] = []
    for part, primary in zip(parts, regimes, strict=True):
        estimate = recompute(part)
        difference = abs(primary.estimate - estimate)
        records.append(
            {
                "regime": primary.regime,
                "estimate": estimate,
                "primary_estimate": primary.estimate,
                "absolute_difference": difference,
                "passed": difference <= tolerance,
                "rows": primary.rows,
                "independent_method": "scalar_augmented_regime_mean",
            }
        )
    return {
        "method": "independent_scalar_augmented_regime_means",
        "tolerance": tolerance,
        "passed": all(bool(record["passed"]) for record in records),
        "regimes": records,
        "contrast": float(records[0]["estimate"])
        - float(records[1]["estimate"]),
    }
