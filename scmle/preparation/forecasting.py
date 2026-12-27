"""Turning a time series into a supervised forecasting table.

A forecast of `horizon` steps is `horizon` targets: the value one step ahead,
two steps ahead, and so on. Each target is the series shifted back within its
entity, so row `t` is paired with what happened at `t+1 .. t+horizon`. Rows
near the end of a series, whose future is unknown, are dropped from training.
"""

import dataclasses
import logging

import pandas

from scmle.contracts import errors
from scmle.contracts import tasks

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Series:
    """A forecasting specification applied to a raw table.

    Attributes:
        spec: Data specification (value, time, group and horizon).
    """

    spec: tasks.Dataset

    def augment(self, frame: pandas.DataFrame) -> pandas.DataFrame:
        """Sorts the series and adds the future-value target columns.

        Args:
            frame: The raw table.

        Returns:
            A new frame ordered by entity and time, with `<value>__h1 ..`
            columns, without the rows whose future is not fully known.

        Raises:
            InputError: If the specification has no value column or no
                horizon.
        """
        data = self.spec
        value, horizon = data.value, data.horizon
        if value is None or horizon is None:
            logger.debug("forecasting spec refused: no value or horizon")
            raise errors.InputError(
                "a forecasting spec needs value_column and horizon"
            )
        keys = [c for c in (data.group, data.time) if c]
        ordered = frame.sort_values(keys, kind="stable").reset_index(drop=True)
        series = (
            ordered.groupby(data.group, sort=False)[value]
            if data.group
            else ordered[value]
        )
        names = tasks.Config.horizons(value, horizon)
        for step, name in enumerate(names, start=1):
            ordered[name] = series.shift(-step)
        found = ordered.dropna(subset=names).reset_index(drop=True)
        logger.debug(
            "forecasting table: %d of %d rows with a known %d-step future",
            len(found),
            len(ordered),
            horizon,
        )
        return found
