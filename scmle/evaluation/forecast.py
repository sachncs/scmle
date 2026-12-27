"""Forecast metrics: error per horizon step, scaled by the no-change forecast.

The baseline every forecast must beat is "tomorrow looks like today". MASE
here divides the model's mean absolute error by that baseline's error on the
same rows, so a value below 1 means the model forecasts better than no change.

That is not the usual MASE, which divides by the in-sample error of the naive
forecast on the training history
(`scmle.evaluation.proper_scores.Observed.mase`) and is the only one
comparable with published M4 MASE values (with `season` set to the M4
frequency of the series). The same-rows score is
`Scaled` (catalogued as `mase`); `Insample` takes the training-history scale
from its `scale`.
"""

import abc
import dataclasses
import logging
from typing import Any

import numpy
import pandas

from scmle.contracts import errors
from scmle.contracts import metrics

logger = logging.getLogger(__name__)

SCALE_FLOOR = 1e-12


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Forecast:
    """A fitted forecaster and the rows it forecasts.

    Attributes:
        estimator: Forecaster whose `target_columns` name the horizon
            columns (the first being the primary one) and whose
            `value_column` holds the current value.
        features: Rows holding the other target columns and the value.
    """

    estimator: Any
    features: pandas.DataFrame

    def actuals(self, primary: pandas.Series) -> numpy.ndarray:
        """All future-value targets: the primary one plus the other columns.

        Args:
            primary: The first-step target.

        Returns:
            A float matrix `(rows, steps)`.
        """
        others = list(self.estimator.target_columns[1:])
        return numpy.column_stack(
            [
                numpy.asarray(primary, dtype=float),
                self.features[others].to_numpy(float),
            ]
        )

    def persist(self, steps: int) -> numpy.ndarray:
        """The no-change forecast: the current value repeated `steps` times.

        Args:
            steps: Number of horizon steps.

        Returns:
            A float matrix `(rows, steps)`; non-numeric values become NaN.
        """
        current = pandas.to_numeric(
            self.features[self.estimator.value_column], errors="coerce"
        ).to_numpy(float)
        return numpy.tile(current[:, None], (1, steps))


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Misses:
    """Observed values and the forecasts of them, matrix for matrix.

    Attributes:
        truth: Observed values.
        guess: Forecast values, same shape.
    """

    truth: numpy.ndarray
    guess: numpy.ndarray

    def mae(self) -> float:
        """Average absolute miss over rows and horizon steps.

        Returns:
            The mean absolute error.
        """
        return float(numpy.abs(self.truth - self.guess).mean())

    def mase(self, naive: numpy.ndarray) -> float:
        """Error relative to the no-change forecast (below 1 beats it).

        Args:
            naive: No-change forecast, same shape.

        Returns:
            The model's mean absolute error divided by that of `naive`, the
            latter floored at `SCALE_FLOOR`.
        """
        scale = Misses(truth=self.truth, guess=naive).mae()
        return self.mae() / max(scale, SCALE_FLOOR)

    def smape(self) -> float:
        """Symmetric mean absolute percentage error, in [0, 2].

        Returns:
            The mean, over all entries, of `|truth - guess|` divided by
            `(|truth| + |guess|) / 2`, with the divisor floored at
            `SCALE_FLOOR`. The result is a fraction, not a percentage.
        """
        gap = numpy.abs(self.truth - self.guess)
        size = (numpy.abs(self.truth) + numpy.abs(self.guess)) / 2
        return float(numpy.mean(gap / numpy.maximum(size, SCALE_FLOOR)))


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Metric(metrics.Metric, abc.ABC):
    """A forecasting metric over all horizon steps.

    Subclasses define the loss: `Scaled` (the same-rows MASE), `Insample`
    (the MASE on a training-history scale), `Absolute` (MAE) and
    `Symmetric` (SMAPE).
    """

    def weightable(self) -> bool:
        """These scores are unweighted.

        Returns:
            Always False.
        """
        return False

    @abc.abstractmethod
    def loss(self, misses: Misses, forecast: Forecast) -> float:
        """The natural-unit loss of one set of forecasts.

        Args:
            misses: The observed values and the forecasts.
            forecast: The forecaster and its rows, for the naive forecast.

        Returns:
            The loss (lower is better).
        """

    def scorer(self, positive: Any = None) -> Any:  # noqa: ARG002 -- metric scorer interface
        """Builds a scorer `(estimator, features, first_step_target)`.

        Args:
            positive: Unused; there is no positive class.

        Returns:
            A function scoring the estimator's forecasts of every horizon
            step, with the sign flipped when lower is better. Sample weights
            are ignored.
        """
        sign = 1.0 if self.maximize else -1.0

        def score(
            estimator: Any,
            features: pandas.DataFrame,
            target: pandas.Series,
            sample_weight: Any = None,  # noqa: ARG001 -- scorer protocol passes sample_weight
        ) -> float:
            forecast = Forecast(estimator=estimator, features=features)
            misses = Misses(
                truth=forecast.actuals(target),
                guess=numpy.asarray(estimator.predict(features), dtype=float),
            )
            return sign * self.loss(misses, forecast)

        return score


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Scaled(Metric):
    """MASE against the no-change forecast on the same rows."""

    def loss(self, misses: Misses, forecast: Forecast) -> float:
        """The model's error over the no-change forecast's on the rows.

        Args:
            misses: The observed values and the forecasts.
            forecast: The forecaster and its rows.

        Returns:
            The same-rows MASE.
        """
        return misses.mase(forecast.persist(misses.truth.shape[1]))


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Insample(Metric):
    """MASE on the in-sample naive error of the training history.

    Attributes:
        scale: In-sample naive mean absolute error
            (see `proper_scores.Observed.scale`).
    """

    scale: float | None = None

    def scorer(self, positive: Any = None) -> Any:
        """Builds the scorer once the scale is known to be usable.

        Args:
            positive: Unused; there is no positive class.

        Returns:
            The scorer of `Metric.scorer`.

        Raises:
            InputError: If `scale` is not a positive number.
        """
        if self.scale is None or self.scale <= 0:
            logger.debug("refused mase_insample: scale %r", self.scale)
            raise errors.InputError("mase_insample needs a positive scale")
        return Metric.scorer(self, positive)

    def loss(self, misses: Misses, forecast: Forecast) -> float:  # noqa: ARG002 -- shared loss signature
        """The model's error over the training-history scale.

        Args:
            misses: The observed values and the forecasts.
            forecast: Unused: the scale is fixed.

        Returns:
            The in-sample MASE.
        """
        return misses.mae() / float(self.scale or 1.0)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Absolute(Metric):
    """Mean absolute error over every horizon step."""

    def loss(self, misses: Misses, forecast: Forecast) -> float:  # noqa: ARG002 -- shared loss signature
        """The mean absolute error.

        Args:
            misses: The observed values and the forecasts.
            forecast: Unused.

        Returns:
            The mean absolute error.
        """
        return misses.mae()


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Symmetric(Metric):
    """Symmetric mean absolute percentage error over every horizon step."""

    def loss(self, misses: Misses, forecast: Forecast) -> float:  # noqa: ARG002 -- shared loss signature
        """The symmetric mean absolute percentage error.

        Args:
            misses: The observed values and the forecasts.
            forecast: Unused.

        Returns:
            The SMAPE, as a fraction.
        """
        return misses.smape()
