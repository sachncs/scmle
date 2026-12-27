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
subjects are split into `declaration.FOLDS` folds and the propensity and
outcome models that a fold's subjects are evaluated with are fitted on the
other folds only. The estimate is then a sample mean of functions fitted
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
import logging
from typing import Any

import numpy

from scmle.contracts import errors
from scmle.evaluation.sequential.declaration import Config
from scmle.evaluation.sequential.declaration import FOLDS
from scmle.evaluation.sequential.panel import Matrices
from scmle.evaluation.sequential.report import Estimate
from scmle.evaluation.sequential.weighting import Logit

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Regime:
    """One static regime of a panel, with the folds that cross-fit it.

    Attributes:
        matrices: The panel as arrays.
        policy: Supplies the weight cap and the propensity fit bounds.
        value: Treatment the regime holds in every period.
        folds: Each subject's fold, from `Config.partition`.
    """

    matrices: Matrices
    policy: Config
    value: int
    folds: numpy.ndarray

    def name(self) -> str:
        """Names the regime in the report.

        Returns:
            "always_treated" when the regime holds treatment 1, otherwise
            "always_control".
        """
        return "always_treated" if self.value == 1 else "always_control"

    @staticmethod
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
                "an outcome model has no more training subjects than "
                "coefficients"
            )
        coefficients = numpy.linalg.lstsq(design, response, rcond=None)[0]
        return numpy.column_stack((numpy.ones(len(evaluated)), evaluated)) @ (
            coefficients
        )

    def crossfit(self) -> tuple[numpy.ndarray, numpy.ndarray]:
        """Out-of-fold outcome models and regime chances of the regime.

        Returns:
            Subjects by periods + 1, the outcome models `Q_0..Q_{K-1}` then
            the outcome; and subjects by periods, the cumulative chance
            `pi_t` of following the regime through each period at the
            subject's own covariates. Each subject's values come from
            models fitted without its fold.

        Raises:
            InputError: From the propensity fit (`weighting.Logit.fit`) or
                the outcome fit (`project`) of some fold.
        """
        matrices = self.matrices
        treatment = matrices.treatment
        periods = treatment.shape[1]
        outcome = matrices.outcome[:, -1]
        follows = matrices.follows(self.value)
        prediction = numpy.zeros((len(outcome), periods + 1), dtype=float)
        prediction[:, periods] = outcome
        chance = numpy.ones((len(outcome), periods), dtype=float)
        for fold in range(FOLDS):
            held = self.folds == fold
            train = ~held
            response = outcome[train]
            for index in reversed(range(periods)):
                features = matrices.recall(index)
                kept = follows[train, index]
                fitted = Regime.project(
                    features[train][kept], response[kept], features
                )
                prediction[held, index] = fitted[held]
                response = fitted[train]
            running = numpy.ones(int(held.sum()), dtype=float)
            for index in range(periods):
                covariates = matrices.confound(index)
                model = Logit.fit(
                    covariates[train], treatment[train, index], self.policy
                )
                treated = model.predict(covariates[held])
                running = running * (
                    treated if self.value == 1 else 1.0 - treated
                )
                chance[held, index] = running
        return prediction, chance


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True, eq=False)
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

    @classmethod
    def augment(cls, regime: Regime) -> "Augmentation":
        """The cross-fitted doubly robust mean of one regime.

        Args:
            regime: The regime, its panel, policy and folds.

        Returns:
            The pieces, the mean and each subject's influence on it.

        Raises:
            InputError: If no subject follows the regime through some
                period; the fits raise their own.
        """
        prediction, chance = regime.crossfit()
        follows = regime.matrices.follows(regime.value)
        rows = len(prediction)
        weights = numpy.zeros(chance.shape, dtype=float)
        influence = (prediction[:, 0] - numpy.mean(prediction[:, 0])) / rows
        estimate = float(numpy.mean(prediction[:, 0]))
        for index in range(chance.shape[1]):
            kept = follows[:, index]
            if not kept.any():
                raise errors.InputError(
                    f"no subject follows the regime {regime.value} through "
                    f"period {index}"
                )
            raw = 1.0 / chance[kept, index]
            weights[kept, index] = numpy.minimum(
                raw / float(numpy.mean(raw)), regime.policy.weight
            )
            residual = prediction[:, index + 1] - prediction[:, index]
            total = float(numpy.sum(weights[:, index]))
            term = float(numpy.sum(weights[:, index] * residual)) / total
            estimate += term
            influence = (
                influence + weights[:, index] * (residual - term) / total
            )
        return cls(
            prediction=prediction,
            weights=weights,
            estimate=estimate,
            influence=influence,
        )

    def recompute(self) -> float:
        """The regime's doubly robust mean by an independent scalar path.

        Returns:
            The mean of the first outcome model plus, period by period, the
            weighted mean residual of the next period's model, summed
            subject by subject in Python floats rather than by array
            reductions.
        """
        rows = self.prediction.tolist()
        weights = self.weights.tolist()
        total = sum(row[0] for row in rows) / len(rows)
        for index in range(self.weights.shape[1]):
            mass = sum(weight[index] for weight in weights)
            moved = sum(
                weight[index] * (row[index + 1] - row[index])
                for weight, row in zip(weights, rows, strict=True)
            )
            total += moved / mass
        return total

    @staticmethod
    def audit(
        parts: tuple["Augmentation", "Augmentation"],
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
            "passed" flag (true when every regime is within `tolerance`),
            one record per regime in target then comparator order (regime
            name, recomputed estimate, primary estimate, absolute
            difference, pass flag, rows following the regime, method name),
            and the recomputed contrast of target minus comparator.
        """
        records: list[Mapping[str, Any]] = []
        for part, primary in zip(parts, regimes, strict=True):
            estimate = part.recompute()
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
        passed = all(bool(record["passed"]) for record in records)
        if not passed:
            logger.warning(
                "the independent recomputation disagrees beyond %g", tolerance
            )
        return {
            "method": "independent_scalar_augmented_regime_means",
            "tolerance": tolerance,
            "passed": passed,
            "regimes": records,
            "contrast": float(records[0]["estimate"])
            - float(records[1]["estimate"]),
        }
