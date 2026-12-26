"""Conformalized quantile regression: intervals that widen where data is noisy.

Two boosted models learn a low and a high conditional quantile of the target.
Their gap already adapts to the row (wide where outcomes vary, narrow where
they do not). Out-of-fold rows then measure how far the true value falls
outside that band, and the `ceil((n+1) * coverage)`-th smallest miss widens
(or tightens) the band (Romano, Patterson and Candes 2019, eqs. 9-11, read).
Their coverage guarantee (Theorem 1) needs the quantile models to be fit on
rows disjoint from the calibration rows. Here the misses come from fold
models and the band from models refit on all rows, so that theorem does not
apply and coverage of at least the requested level is an empirical claim,
checked by `benchmarks.qualification.uncertainty_certify.gate_g3`. Compare
`conformal.Calibrator`, whose margin is the same width everywhere.
"""

from collections.abc import Sequence
import dataclasses
from typing import Any

import numpy
import pandas

from scmle.contracts import errors
from scmle.evaluation import conformal

LOWER_LEVEL = 0.05
UPPER_LEVEL = 0.95


def corridor(
    lower_model: Any, upper_model: Any, features: pandas.DataFrame
) -> tuple[numpy.ndarray, numpy.ndarray]:
    """Uncalibrated band with the lower edge never above the upper.

    Separately fitted quantile models can cross; the edges are swapped back.

    Args:
        lower_model: Fitted model of the low quantile.
        upper_model: Fitted model of the high quantile.
        features: Rows to predict for.

    Returns:
        The lower and upper edges: the elementwise minimum and maximum of
        the two predictions.
    """
    low = numpy.asarray(lower_model.predict(features), dtype=float)
    high = numpy.asarray(upper_model.predict(features), dtype=float)
    return numpy.minimum(low, high), numpy.maximum(low, high)


@dataclasses.dataclass(frozen=True)
class Band:
    """Out-of-fold misses of the quantile band.

    Attributes:
        scores: For each held-out row, how far the true value lies outside
            the band (negative when inside, by the distance to the nearer
            edge).
    """

    scores: tuple[float, ...]

    @classmethod
    def calibrate(
        cls,
        observed: Sequence[float],
        lower: Sequence[float],
        upper: Sequence[float],
    ) -> "Band":
        """Scores held-out rows against their predicted band.

        Args:
            observed: True values of held-out rows.
            lower: Lower edge of the predicted band for those rows.
            upper: Upper edge of the predicted band for those rows.

        Returns:
            The band holding each row's miss: the larger of lower minus
            value and value minus upper.

        Raises:
            ValueError: If there are fewer rows than
                `conformal.Calibrator.checked` requires.
        """
        values = numpy.asarray(observed, dtype=float)
        low = numpy.asarray(lower, dtype=float)
        high = numpy.asarray(upper, dtype=float)
        misses = numpy.maximum(low - values, values - high)
        return cls(conformal.Calibrator.checked(misses))

    def margin(self, coverage: float) -> float:
        """Widening (or tightening, when negative) that gives `coverage`.

        Args:
            coverage: Desired coverage, strictly between 0 and 1.

        Returns:
            The finite-sample quantile of the misses; infinity when there are
            too few rows for `coverage`.

        Raises:
            ValueError: If `coverage` is not strictly between 0 and 1.
        """
        if not 0.0 < coverage < 1.0:
            raise errors.InputError(
                "coverage must lie strictly between 0 and 1"
            )
        return conformal.cutoff(numpy.asarray(self.scores), coverage)


@dataclasses.dataclass(frozen=True)
class Intervals:
    """Fitted low and high quantile models plus their calibration.

    Attributes:
        lower: Pipeline predicting the low conditional quantile.
        upper: Pipeline predicting the high conditional quantile.
        band: Calibration misses.
    """

    lower: Any
    upper: Any
    band: Band

    def interval(
        self, features: pandas.DataFrame, coverage: float
    ) -> tuple[numpy.ndarray, numpy.ndarray]:
        """Calibrated lower and upper bounds for each row.

        Args:
            features: Rows to predict for.
            coverage: Desired coverage, strictly between 0 and 1; an invalid
                value is rejected by `Band.margin` with a
                `ValueError`.

        Returns:
            The raw band widened by the margin on each side.
        """
        low, high = self.native(features)
        margin = self.band.margin(coverage)
        return low - margin, high + margin

    def covering(
        self,
        features: pandas.DataFrame,
        target: Any,
        levels: Sequence[float],
    ) -> list[dict[str, float]]:
        """Share of held-out rows inside the interval at each nominal level.

        Args:
            features: Rows the models did not train on.
            target: Their true values.
            levels: Nominal coverages in (0, 1).

        Returns:
            For each level: nominal and empirical coverage, mean width.
        """
        values = numpy.asarray(target, dtype=float)
        curve = []
        for level in levels:
            low, high = self.interval(features, level)
            curve.append(
                {
                    "nominal": float(level),
                    "empirical": float(
                        numpy.mean((values >= low) & (values <= high))
                    ),
                    "mean_width": float(numpy.mean(high - low)),
                }
            )
        return curve

    def native(
        self, features: pandas.DataFrame
    ) -> tuple[numpy.ndarray, numpy.ndarray]:
        """The model band before calibration.

        Args:
            features: Rows to predict for.

        Returns:
            The lower and upper edges from `corridor`.
        """
        return corridor(self.lower, self.upper, features)
