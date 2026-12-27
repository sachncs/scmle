"""Proper scores for probabilistic forecasts and the standard MASE.

The pinball loss at level `tau` is a proper score for the `tau` quantile. The
interval score of a central `1 - a` interval and the weighted interval score
(WIS) built from it (Bracher, Ray, Gneiting and Reich, arXiv:2005.12881) reward
narrow intervals that still contain the outcome. `Observed.crps` is twice the
mean pinball loss over an equally spaced level grid, the usual quantile-grid
approximation of the continuous ranked probability score. Gneiting and Raftery
(2007, read) show that the CRPS is proper, and strictly proper for
distributions with a finite first moment (Section 4.2); that the pinball loss
is proper for its quantile (Theorem 6, eq. 41); and that a sum of such losses
over several levels is proper for those quantiles (Corollary 1), which covers
the grid score here. `Observed.winkler` is their interval score (eq. 43). The
identity CRPS = 2 times the integral of the pinball loss over levels is not
stated there (it is attributed to Laio and Tamea 2007, not read); the tests
check it in closed form.

`Observed.mase` is the usual definition: the forecast's mean absolute error
divided by the in-sample mean absolute error of the seasonal naive forecast on
the training history, per series. `evaluation.forecast.Misses.mase` divides by
the no-change error on the same evaluation rows instead; the two differ, and
only this one matches the M4 MASE (organisers' evaluation code, read; the M4
paper itself was not retrieved), provided `season` is the M4 frequency of the
series (12 monthly, 4 quarterly, 24 hourly, 1 otherwise). It is not the M5
measure, which is the RMSSE.
"""

from collections.abc import Sequence
import dataclasses
import logging

import numpy

from scmle.contracts import errors

logger = logging.getLogger(__name__)

SCALE_FLOOR = 1e-12


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Observed:
    """The observed values a forecast is scored against.

    Attributes:
        truth: Observed values, one per forecast row.
    """

    truth: numpy.ndarray

    def pinball(self, forecast: numpy.ndarray, level: float) -> float:
        """Mean pinball (quantile) loss of `forecast` as the `level` quantile.

        Args:
            forecast: Forecast of the `level` quantile, one per observation.
            level: Quantile level, strictly between 0 and 1.

        Returns:
            The mean loss; lower is better.

        Raises:
            InputError: If `level` is not strictly between 0 and 1.
        """
        if not 0.0 < level < 1.0:
            logger.debug("pinball refused: level outside (0, 1)")
            raise errors.InputError("level must lie strictly between 0 and 1")
        gap = numpy.asarray(self.truth, dtype=float) - numpy.asarray(
            forecast, dtype=float
        )
        return float(
            numpy.mean(numpy.maximum(level * gap, (level - 1.0) * gap))
        )

    def winkler(
        self,
        lower: numpy.ndarray,
        upper: numpy.ndarray,
        alpha: float,
    ) -> float:
        """Mean interval score of central `1 - alpha` intervals.

        Width plus `2 / alpha` times the distance by which the truth falls
        outside; lower is better.

        Args:
            lower: Lower limits of the intervals.
            upper: Upper limits of the intervals.
            alpha: Miscoverage level, strictly between 0 and 1.

        Returns:
            The mean interval score.

        Raises:
            InputError: If `alpha` is not strictly between 0 and 1.
        """
        if not 0.0 < alpha < 1.0:
            logger.debug("interval score refused: alpha outside (0, 1)")
            raise errors.InputError("alpha must lie strictly between 0 and 1")
        observed = numpy.asarray(self.truth, dtype=float)
        low = numpy.asarray(lower, dtype=float)
        high = numpy.asarray(upper, dtype=float)
        below = numpy.maximum(low - observed, 0.0)
        above = numpy.maximum(observed - high, 0.0)
        return float(numpy.mean((high - low) + 2.0 / alpha * (below + above)))

    def interval(
        self,
        median: numpy.ndarray,
        intervals: dict[float, tuple[numpy.ndarray, numpy.ndarray]],
    ) -> float:
        """Weighted interval score over several central intervals.

        `WIS = (0.5 * |y - m| + sum_k (alpha_k / 2) * IS_k) / (K + 0.5)`.

        Args:
            median: Median forecast.
            intervals: `alpha -> (lower, upper)` for each central
                `1 - alpha` interval.

        Returns:
            The weighted interval score; lower is better.

        Raises:
            InputError: If `intervals` is empty, or if any `alpha` is not
                strictly between 0 and 1 (rejected by `winkler`).
        """
        if not intervals:
            logger.debug("weighted interval score refused: no intervals")
            raise errors.InputError("need at least one interval")
        observed = numpy.asarray(self.truth, dtype=float)
        total = 0.5 * float(
            numpy.mean(numpy.abs(observed - numpy.asarray(median, dtype=float)))
        )
        for alpha, (lower, upper) in intervals.items():
            total += alpha / 2.0 * self.winkler(lower, upper, alpha)
        return total / (len(intervals) + 0.5)

    def crps(self, quantiles: numpy.ndarray, levels: Sequence[float]) -> float:
        """CRPS approximated as twice the mean pinball loss over the grid.

        Args:
            quantiles: `(rows, len(levels))` forecast quantiles.
            levels: The probability levels of the columns, in (0, 1).

        Returns:
            The approximate CRPS; lower is better.

        Raises:
            InputError: If the number of columns differs from the number of
                levels. A level outside (0, 1) is rejected by `pinball`.
        """
        values = numpy.asarray(quantiles, dtype=float)
        grid = list(levels)
        if values.shape[1] != len(grid):
            logger.debug("crps refused: columns do not match the levels")
            raise errors.InputError("one column per level is required")
        return 2.0 * float(
            numpy.mean(
                [
                    self.pinball(values[:, index], level)
                    for index, level in enumerate(grid)
                ]
            )
        )

    @staticmethod
    def scale(history: numpy.ndarray, season: int = 1) -> float:
        """Mean absolute seasonal-naive error on the training history.

        Args:
            history: Training values of the series.
            season: Seasonal period; 1 is the no-change forecast.

        Returns:
            The mean absolute difference between values `season` steps
            apart.

        Raises:
            InputError: If `season` is below 1 or the history is not longer
                than the season.
        """
        series = numpy.asarray(history, dtype=float)
        if season < 1 or len(series) <= season:
            logger.debug("naive scale refused: history not past the season")
            raise errors.InputError("history must be longer than the season")
        return float(numpy.mean(numpy.abs(series[season:] - series[:-season])))

    def mase(
        self,
        forecast: numpy.ndarray,
        history: numpy.ndarray,
        season: int = 1,
    ) -> float:
        """Mean absolute scaled error with the in-sample naive scale.

        Args:
            forecast: Forecasts for the observed window.
            history: Training values of the same series.
            season: Seasonal period of the naive benchmark (1 is
                no-change).

        Returns:
            The mean absolute error divided by the in-sample naive error,
            which is floored at `SCALE_FLOOR`. A history that is too short
            is rejected by `scale` with an `InputError`.
        """
        denominator = max(self.scale(history, season), SCALE_FLOOR)
        gap = numpy.abs(
            numpy.asarray(self.truth, dtype=float)
            - numpy.asarray(forecast, float)
        )
        return float(numpy.mean(gap) / denominator)
