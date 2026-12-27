"""Time-dependent survival metrics weighted for censoring.

Rows that were censored early tell us less about who survives past a given
time than rows that were followed longer. Each observed event is therefore
weighted by one over the probability of still being uncensored at its time,
which keeps the scores unbiased under random censoring.
"""

import abc
import dataclasses
import logging
from typing import Any

import numpy
import pandas

from scmle.contracts import metrics
from scmle.models.survival import estimators

logger = logging.getLogger(__name__)

GRID_POINTS = 10
MIN_TIMES = 2
LOWEST_QUANTILE = 0.1
HIGHEST_QUANTILE = 0.9
MIN_CENSORING_PROBABILITY = 0.05


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Censored:
    """Observed times of right-censored rows.

    Attributes:
        duration: Observed times.
        event: 1 where the event was observed, 0 where censored.
    """

    duration: numpy.ndarray
    event: numpy.ndarray

    @staticmethod
    def survivor(
        curve: tuple[numpy.ndarray, numpy.ndarray], times: numpy.ndarray
    ) -> numpy.ndarray:
        """Returns the chance of still being uncensored at each time, floored.

        Args:
            curve: A censoring curve, as `censor` returns it.
            times: Times to look up.

        Returns:
            The step-function value at each time (1.0 before the first
            step), at least `MIN_CENSORING_PROBABILITY`.
        """
        moments, values = curve
        found = estimators.Curve(moments=moments, levels=values).at(times, 1.0)
        floored: numpy.ndarray = numpy.maximum(found, MIN_CENSORING_PROBABILITY)
        return floored

    def censor(self) -> tuple[numpy.ndarray, numpy.ndarray]:
        """Computes the Kaplan-Meier curve of the censoring times.

        Censoring is treated as the event, so the curve is the probability
        of remaining uncensored.

        Returns:
            The curve as the distinct censoring times and the estimated
            probability of remaining uncensored just after each.
        """
        found = estimators.Curve.estimate(
            self.duration, 1 - numpy.asarray(self.event)
        )
        return found.moments, found.levels

    def horizons(self) -> numpy.ndarray:
        """Returns evaluation times between the 10th and 90th event percentile.

        Returns:
            The distinct values at `GRID_POINTS` evenly spaced quantiles of
            the event times (of all durations if no event was observed).
        """
        observed = self.duration[numpy.asarray(self.event, dtype=bool)]
        source = observed if observed.size else self.duration
        return numpy.unique(
            numpy.quantile(
                source,
                numpy.linspace(LOWEST_QUANTILE, HIGHEST_QUANTILE, GRID_POINTS),
            )
        )

    def scores(
        self, survival: numpy.ndarray, times: numpy.ndarray
    ) -> numpy.ndarray:
        """Computes the censoring-weighted squared survival error at each time.

        Args:
            survival: Predicted probability of no event, `(rows, len(times))`.
            times: The times the columns of `survival` refer to.

        Returns:
            The Brier score at each time (lower is better).
        """
        seen = numpy.asarray(self.event, dtype=bool)
        curve = self.censor()
        row = self.survivor(curve, self.duration)
        moment = self.survivor(curve, times)
        found = numpy.empty(len(times))
        for index, time in enumerate(times):
            predicted = survival[:, index]
            failed = (self.duration <= time) & seen
            survived = self.duration > time
            found[index] = numpy.mean(
                failed * predicted**2 / row
                + survived * (1.0 - predicted) ** 2 / moment[index]
            )
        return found

    def brier(self, survival: numpy.ndarray, times: numpy.ndarray) -> float:
        """Averages the Brier score over the time grid (trapezoid rule).

        Args:
            survival: Predicted probability of no event, `(rows, len(times))`.
            times: The times the columns of `survival` refer to, ascending.

        Returns:
            The integral of the Brier score divided by the time span; the
            single score when there is one time.
        """
        found = self.scores(survival, times)
        if len(times) < MIN_TIMES:
            return float(found[0])
        area = numpy.sum((found[1:] + found[:-1]) / 2 * numpy.diff(times))
        return float(area / (times[-1] - times[0]))

    def auc(self, risk: numpy.ndarray, times: numpy.ndarray) -> float:
        """Computes the mean cumulative/dynamic AUC over the time grid.

        At each time, rows whose event happened by then are cases (weighted
        by the inverse censoring probability) and rows still event-free are
        controls; the AUC is the weighted share of case-control pairs the
        risk score orders correctly, with ties counting one half.

        Args:
            risk: Risk score of each row; higher means earlier event.
            times: Times at which to evaluate.

        Returns:
            The mean AUC over the times that have both a case and a control,
            or NaN if there are none.
        """
        seen = numpy.asarray(self.event, dtype=bool)
        weights = 1.0 / self.survivor(self.censor(), self.duration)
        values = []
        for moment in times:
            cases = (self.duration <= moment) & seen
            controls = self.duration > moment
            if not cases.any() or not controls.any():
                continue
            wins = (risk[cases][:, None] > risk[controls][None, :]) + 0.5 * (
                risk[cases][:, None] == risk[controls][None, :]
            )
            pair = weights[cases][:, None]
            values.append(
                float((wins * pair).sum() / (pair.sum() * controls.sum()))
            )
        if not values:
            logger.debug("dynamic AUC undefined: no time has case and control")
            return float("nan")
        return float(numpy.mean(values))


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Survival(metrics.Metric, abc.ABC):
    """A time-dependent survival metric read off a survival estimator.

    Each subclass names one score by overriding `measure`.
    """

    @abc.abstractmethod
    def measure(
        self,
        censored: Censored,
        estimator: Any,
        features: pandas.DataFrame,
        times: numpy.ndarray,
    ) -> float:
        """Scores the estimator's predictions on the rows.

        Args:
            censored: The rows' observed times and event flags.
            estimator: A fitted survival estimator.
            features: The rows' features.
            times: The evaluation times.

        Returns:
            The score, where higher is better.
        """

    def weightable(self) -> bool:
        """Returns whether row weights are accepted.

        These scores weight by censoring, not by row weights.

        Returns:
            Always False.
        """
        return False

    def grade(
        self,
        estimator: Any,
        features: pandas.DataFrame,
        target: pandas.Series,
        sample_weight: Any = None,  # noqa: ARG002 -- scorer protocol passes sample_weight
    ) -> float:
        """Scores an estimator on rows, reading events off its event column.

        Args:
            estimator: A fitted survival estimator with an `event_column`.
            features: The rows' features, holding the event column.
            target: The rows' observed times.
            sample_weight: Ignored; censoring sets the weights.

        Returns:
            The score from `measure`, where higher is better.
        """
        censored = Censored(
            duration=numpy.asarray(target, dtype=float),
            event=features[estimator.event_column].to_numpy(dtype=float),
        )
        return self.measure(censored, estimator, features, censored.horizons())

    def scorer(self, positive: Any = None) -> Any:  # noqa: ARG002 -- metric scorer interface
        """Builds a scorer called as `(estimator, features, durations)`.

        Args:
            positive: Unused; survival has no positive class.

        Returns:
            `grade`, which returns the score of the estimator on the rows.
        """
        return self.grade


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Brier(Survival):
    """The integrated Brier score (`ibs`), negated so higher is better."""

    def measure(
        self,
        censored: Censored,
        estimator: Any,
        features: pandas.DataFrame,
        times: numpy.ndarray,
    ) -> float:
        """Scores the predicted survival curves.

        Args:
            censored: The rows' observed times and event flags.
            estimator: A fitted estimator with `predict_survival`.
            features: The rows' features.
            times: The evaluation times.

        Returns:
            The negated integrated Brier score.
        """
        survival = numpy.asarray(estimator.predict_survival(features, times))
        return -censored.brier(survival, times)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Auc(Survival):
    """The mean cumulative/dynamic AUC (`td_auc`) of the predicted risk."""

    def measure(
        self,
        censored: Censored,
        estimator: Any,
        features: pandas.DataFrame,
        times: numpy.ndarray,
    ) -> float:
        """Scores the predicted risk ordering.

        Args:
            censored: The rows' observed times and event flags.
            estimator: A fitted estimator whose `predict` returns risk.
            features: The rows' features.
            times: The evaluation times.

        Returns:
            The mean dynamic AUC.
        """
        risk = numpy.asarray(estimator.predict(features), dtype=float)
        return censored.auc(risk, times)
