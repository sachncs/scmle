"""Backtest of a forecaster: error at every horizon step against baselines.

For each step ahead the model's mean absolute error is set beside two
baselines a practitioner would try first: repeating the current value, and
repeating the value from the same point of the last season. A model is only
worth deploying if it beats both at the steps that matter.
"""

from collections.abc import Sequence
import dataclasses
import logging
from typing import Any

import numpy
import pandas

from scmle.evaluation import forecast

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Seasonal:
    """The seasonal-naive baseline of an ordered series.

    Attributes:
        frame: Rows ordered in time (within entity when `group` is given).
        value: Column holding the series value.
        group: Column identifying the entity, or None for a single series.
        steps: Number of steps ahead.
        period: Length of a season in rows.
    """

    frame: pandas.DataFrame
    value: str
    group: str | None
    steps: int
    period: int

    def repeat(self, positions: numpy.ndarray) -> numpy.ndarray:
        """Seasonal-naive forecasts for the rows at `positions` of the frame.

        Args:
            positions: Integer positions of the forecast origins in the frame.

        Returns:
            An array `(rows, steps)`; step `k` repeats the value `lag` rows
            back within the entity, where the lag puts it one or more whole
            seasons before the forecast time. An entry is NaN where the
            entity has no row that far back.
        """
        frame, value = self.frame, self.value
        series = (
            frame.groupby(self.group, sort=False)[value]
            if self.group
            else frame[value]
        )
        columns = []
        for step in range(1, self.steps + 1):
            # The smallest non-negative lag that puts the value a whole
            # number of seasons before the forecast target (0 when `step` is
            # a multiple of `period`).
            seasons = -(-step // self.period)  # Ceiling division.
            lag = seasons * self.period - step
            shifted = series.shift(lag) if lag else frame[value]
            columns.append(shifted.to_numpy(float)[positions])
        return numpy.column_stack(columns)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Origin:
    """One forecast origin: a fitted forecaster and the rows it forecasts.

    Attributes:
        estimator: A fitted forecaster exposing `predict`, `target_columns`
            and `value_column`.
        features: Rows to forecast from; they must also hold the
            estimator's other target columns (the later steps).
        primary: The first-step target for those rows.
    """

    estimator: Any
    features: pandas.DataFrame
    primary: pandas.Series

    @staticmethod
    def errors(truth: numpy.ndarray, guess: numpy.ndarray) -> list[float]:
        """Mean absolute error at each step ahead.

        Args:
            truth: Observed values, shape `(rows, steps)`.
            guess: Forecast values, same shape.

        Returns:
            One mean absolute error per step (column), in step order.
        """
        return [float(v) for v in numpy.abs(truth - guess).mean(axis=0)]

    def report(
        self, seasonal: numpy.ndarray | None
    ) -> list[dict[str, float | None]]:
        """Per-step comparison of the model with the baselines.

        Args:
            seasonal: Seasonal-naive forecasts of shape `(rows, steps)`, or
                None when no season is known.

        Returns:
            One record per step ahead, with `step` (starting at 1),
            `model_mae`, `last_value_mae` and `seasonal_naive_mae` (None
            when `seasonal` is None).
        """
        estimator, features = self.estimator, self.features
        view = forecast.Forecast(estimator=estimator, features=features)
        truth = view.actuals(self.primary)
        steps = truth.shape[1]
        model = self.errors(
            truth, numpy.asarray(estimator.predict(features), dtype=float)
        )
        last = self.errors(truth, view.persist(steps))
        season = None if seasonal is None else self.errors(truth, seasonal)
        return [
            {
                "step": step + 1,
                "model_mae": model[step],
                "last_value_mae": last[step],
                "seasonal_naive_mae": None if season is None else season[step],
            }
            for step in range(steps)
        ]

    @classmethod
    def table(
        cls,
        fitted: Sequence[tuple[Any, pandas.DataFrame, pandas.Series]],
    ) -> list[dict[str, Any]]:
        """Per-origin step errors for models fitted on each fold's past.

        Args:
            fitted: One (estimator, features, primary target) triple per
                origin, in order.

        Returns:
            One record per origin, numbered from 1, with the row count and
            the per-step `model_mae` and `last_value_mae` lists.
        """
        found = []
        for number, (estimator, features, primary) in enumerate(
            fitted, start=1
        ):
            origin = cls(
                estimator=estimator, features=features, primary=primary
            )
            rows = origin.report(None)
            found.append(
                {
                    "origin": number,
                    "rows": len(features),
                    "model_mae": [r["model_mae"] for r in rows],
                    "last_value_mae": [r["last_value_mae"] for r in rows],
                }
            )
        logger.debug("backtest scored %d origins", len(found))
        return found
