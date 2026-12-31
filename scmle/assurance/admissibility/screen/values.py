"""The continuous kind of the screen's outcome, scored by out-of-fold R^2.

`Values` is the regression kind of `outcome.Problem`; defining it registers
it in `Problem.kinds` under the task name `regression`.
"""

from collections.abc import Hashable
from collections.abc import Sequence
import dataclasses
import logging
import math

import numpy
import pandas

from scmle.assurance.admissibility import leakage
from scmle.assurance.admissibility.screen.outcome import Problem
from scmle.assurance.admissibility.screen.settings import Statistic
from scmle.contracts import errors

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Values(Problem):
    """A continuous outcome, scored by out-of-fold R^2."""

    task = "regression"

    @classmethod
    def encode(cls, y: numpy.ndarray, splits: leakage.Splits) -> "Values":
        """Builds the continuous outcome with its total sum of squares.

        Args:
            y: The target as float64.
            splits: Cross-fitting folds.

        Returns:
            The outcome.

        Raises:
            ValueError: If the target is constant.
        """
        total = float(((y - y.mean()) ** 2).sum())
        if total == 0.0:
            logger.debug("a constant regression target is refused")
            raise errors.InputError("a constant target has no R^2")
        return cls(y=y, classes=0, splits=splits, total=total)

    def targets(self) -> list[numpy.ndarray]:
        """The outcome, as floats.

        Returns:
            One array: the outcome.
        """
        return [self.y.astype("float64")]

    def outcomes(self) -> list[numpy.ndarray]:
        """The outcome, as floats.

        Returns:
            One array: the outcome.
        """
        return [self.y.astype("float64")]

    def admits(self, ends: bool) -> bool:
        """Admits every column on the outcome's range.

        Args:
            ends: Whether every recorded value is the outcome's least or
                greatest; a number at its ends is still a mean.

        Returns:
            True.
        """
        del ends
        return True

    def bounded(self, names: Sequence[Hashable]) -> int:
        """Counts no column: a regression forms no tie bound.

        Args:
            names: Columns.

        Returns:
            0.
        """
        del names
        return 0

    def scored(self) -> numpy.ndarray:
        """No class is scored.

        Returns:
            An empty int64 array.
        """
        return numpy.zeros(0, dtype="int64")

    def quantify(self, phi: numpy.ndarray) -> Statistic:
        """Builds the out-of-fold R^2 statistic of a column.

        Args:
            phi: Design of the column, of shape (n, p).

        Returns:
            A function mapping an array of shape (B, n) of outcome versions
            to a length-B array of R^2.
        """
        folds = self.folds
        total = self.total

        def compute(labels: numpy.ndarray) -> numpy.ndarray:
            pred = folds.fit(labels, phi)
            squares = ((labels - pred) ** 2).sum(axis=1)
            skill: numpy.ndarray = 1.0 - squares / total
            return skill

        return compute

    def reach(self, series: pandas.Series) -> float:
        """Forms no tie bound: ties do not bound an R^2.

        Args:
            series: One candidate column.

        Returns:
            Infinity.
        """
        del series
        return math.inf

    def rate(self, row: numpy.ndarray, fitted: numpy.ndarray) -> float:
        """Scores out-of-fold predictions of the outcome by R^2.

        Args:
            row: The outcome, of shape (1, n).
            fitted: Its out-of-fold predictions, of shape (1, n).

        Returns:
            R^2.
        """
        squares = float(((row[0] - fitted[0]) ** 2).sum())
        return 1.0 - squares / self.total

    def replicate(
        self,
        predictions: Sequence[numpy.ndarray],
        index: numpy.ndarray,
        owner: numpy.ndarray,
    ) -> float | None:
        """Computes R^2 on a bootstrap sample of rows.

        Args:
            predictions: Output of `predict`.
            index: Positions of the sampled rows, with repeats.
            owner: Fold number of each row; unused.

        Returns:
            R^2 on the sample, or None for a constant sample.
        """
        del owner
        y = self.y[index]
        total = float(((y - y.mean()) ** 2).sum())
        if total == 0.0:
            return None
        return 1.0 - float(((y - predictions[0][index]) ** 2).sum()) / total

    def spell(
        self, series: pandas.Series, outcome: pandas.Series, ceiling: float
    ) -> numpy.ndarray | None:
        """Reads a numeric column as the target, when its moments allow it.

        R^2 is `1 - mean((y - x)^2) / var(y)`, and `mean((y - x)^2)` is at least
        both `(mean(y) - mean(x))^2` and `(sd(y) - sd(x))^2`; with
        `slack = sqrt(1 - ceiling)` the means and the standard deviations must
        each lie within `slack * sd(y)` of the target's.

        Args:
            series: The column.
            outcome: The target column; its encoding is `y`.
            ceiling: The echo ceiling.

        Returns:
            The values of a number with no missing values; None when the
            column cannot echo the target above `ceiling`.
        """
        del outcome
        numeric = pandas.api.types.is_numeric_dtype(
            series
        ) and not pandas.api.types.is_bool_dtype(series)
        if not numeric or series.isna().any():
            return None
        values = series.to_numpy(dtype="float64")
        spread = float(self.y.std())
        slack = math.sqrt(1.0 - ceiling) * spread
        if abs(float(values.mean() - self.y.mean())) > slack:
            return None
        if abs(float(values.std()) - spread) > slack:
            return None
        return values

    def echo(self, labels: numpy.ndarray, data: numpy.ndarray) -> numpy.ndarray:
        """Measures the unfitted R^2 of the column read as the target.

        Args:
            labels: Target versions, of shape (B, n).
            data: The column's values.

        Returns:
            A length-B array of `1 - sum((y - x)^2) / sum((y - mean(y))^2)`.
        """
        squares = ((labels - data[None, :]) ** 2).sum(axis=1)
        efficiency: numpy.ndarray = 1.0 - squares / self.total
        return efficiency

    def agree(self, index: numpy.ndarray, data: numpy.ndarray) -> float | None:
        """Measures the unfitted R^2 on a bootstrap sample of rows.

        Args:
            index: Positions of the sampled rows, with repeats.
            data: The column's values.

        Returns:
            The R^2 on the sample, or None for a constant sample.
        """
        y = self.y[index]
        total = float(((y - y.mean()) ** 2).sum())
        if total <= 0.0:
            return None
        return 1.0 - float(((y - data[index]) ** 2).sum()) / total
