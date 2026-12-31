"""Training-row weights of AIF360's Reweighing, for any task.

Kamiran and Calders (2012) give each row the weight
`w(g, y) = P(g) P(y) / P(g, y)`, which makes the sensitive group `g` and the
label `y` independent in the weighted training rows. AIF360 computes them
(`aif360.sklearn.preprocessing.Reweighing`, which takes any number of
classes, so a multiclass target needs nothing of scmle's); the profiling
stage adds them to the development rows as the fairness weight column when
the configuration names `Reweighing`, so every model that accepts weights
learns from the balanced view.

A continuous outcome has no labels to balance, so `Bands` first cuts it
into equal-count bands that play the part of the labels.
"""

import dataclasses
import logging
import math

import numpy
import pandas

from scmle.contracts import errors
from scmle.evaluation.holistic import library

logger = logging.getLogger(__name__)

# Most outcome bands: deciles. Sturges' rule grows without bound with the
# rows; ten bands keep each group-by-band cell large enough for its share
# to be estimated, and deciles are the finest cut a report reads at sight.
BANDS = 10


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Bands:
    """Equal-count bands of a continuous outcome, to reweigh a regression.

    AIF360 gap: AIF360's Reweighing balances a discrete label only and has
    no method for a continuous outcome, so this in-house class cuts the
    outcome into bands that AIF360 then balances. The band count is
    Sturges' rule, `ceil(log2 n) + 1` (Sturges, 1926, JASA 21:65-66), the
    class count of a histogram of a near-normal sample of `n` rows, at most
    `BANDS`.

    Attributes:
        outcome: The outcome of each training row.
    """

    outcome: pandas.Series

    def count(self) -> int:
        """The number of bands for the rows (Sturges' rule).

        Returns:
            `ceil(log2 n) + 1` for n rows (at least 1), at most `BANDS`.
        """
        rows = max(len(self.outcome), 1)
        return min(math.ceil(math.log2(rows)) + 1, BANDS)

    def cut(self) -> pandas.Series:
        """Cuts the outcome into equal-count bands.

        Equal values always share a band, so heavy ties give fewer bands.

        Returns:
            The band of each row, 0 for the lowest, on the outcome's index.

        Raises:
            InputError: If an outcome is missing.
        """
        if self.outcome.isna().any():
            logger.debug("reweighing refused: the outcome has missing values")
            raise errors.InputError("the outcome has missing values")
        found = pandas.qcut(
            self.outcome, self.count(), labels=False, duplicates="drop"
        )
        return pandas.Series(found, index=self.outcome.index).astype(int)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Weights:
    """The rows of one training set, to be weighed by group and label.

    Attributes:
        groups: Sensitive group of each row.
        labels: Class label of each row (`Bands.cut` for a regression).
    """

    groups: pandas.Series
    labels: pandas.Series

    def weigh(self) -> numpy.ndarray:
        """Row weights that make group and label independent (AIF360).

        Returns:
            AIF360's Reweighing weight of each row, rescaled to average 1
            (they sum to the rows only when every group meets every label,
            and a common scale leaves the balance unchanged).

        Raises:
            InputError: If the groups and labels differ in length or are
                empty.
        """
        if len(self.groups) != len(self.labels) or len(self.groups) == 0:
            logger.debug(
                "reweighing refused: %d groups for %d labels",
                len(self.groups),
                len(self.labels),
            )
            raise errors.InputError(
                "groups and labels must be the same non-zero length"
            )
        codes = pandas.factorize(self.groups, sort=True)[0]
        frame = pandas.DataFrame(
            {"group": codes}, index=pandas.Index(codes, name="group")
        )
        preprocessing = library.Library.load("aif360.sklearn.preprocessing")
        found = preprocessing.Reweighing(prot_attr="group").fit_transform(
            frame, self.labels.to_numpy()
        )[1]
        weights = numpy.asarray(found, dtype=float)
        logger.debug("reweighed %d rows", len(weights))
        scaled: numpy.ndarray = weights / weights.mean()
        return scaled
