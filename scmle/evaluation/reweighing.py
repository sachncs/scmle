"""Training-time fairness: reweighing before the model is fitted.

Kamiran and Calders (2012) give each row the weight
`w(g, y) = P(g) P(y) / P(g, y)`, which makes the sensitive group `g` and the
label `y` statistically independent in the weighted training data. Rows of a
group-label pair that is rarer than independence predicts count for more.
The weights are passed to the project as `weight_column`, so every model that
accepts weights learns from the balanced view. Unlike group thresholds, which
adjust decisions afterwards, this changes what the model learns; it needs the
sensitive column only at training time.

A continuous outcome (regression) has no labels to balance, so it is first
cut into equal-count bins and the bins play the part of the labels: group
and outcome level become independent, which balances each group's share of
low, middle and high outcomes. The bin count is Sturges' rule,
`ceil(log2 n) + 1` (Sturges, 1926, JASA 21:65-66), the class count of a
histogram of a near-normal sample of `n` rows, capped at `MAX_BINS` (deciles)
so each group-by-bin cell keeps enough rows for its share to be estimated.
"""

import dataclasses
import logging
import math

import numpy
import pandas

from scmle.contracts import errors

logger = logging.getLogger(__name__)

MAX_BINS = 10


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Reweighing:
    """The rows of one training set, to be weighed by group and label.

    Attributes:
        groups: Sensitive group of each row.
        labels: Class label of each row (outcome bins for a regression,
            from `discretise`).
    """

    groups: pandas.Series
    labels: pandas.Series

    @staticmethod
    def bins(rows: int) -> int:
        """The number of outcome bins for `rows` rows (Sturges' rule).

        Args:
            rows: Rows of the outcome; at least 1.

        Returns:
            `ceil(log2 rows) + 1`, at most `MAX_BINS`.
        """
        return min(math.ceil(math.log2(max(rows, 1))) + 1, MAX_BINS)

    @classmethod
    def discretise(cls, values: pandas.Series) -> pandas.Series:
        """Cuts a continuous outcome into equal-count bins.

        Equal values always share a bin, so heavy ties give fewer bins.

        Args:
            values: The outcome of each row.

        Returns:
            The bin number of each row, 0 for the lowest, on the same index.

        Raises:
            InputError: If an outcome is missing.
        """
        if values.isna().any():
            logger.debug("reweighing refused: the outcome has missing values")
            raise errors.InputError("the outcome has missing values")
        cut = pandas.qcut(
            values, cls.bins(len(values)), labels=False, duplicates="drop"
        )
        return pandas.Series(cut, index=values.index).astype(int)

    def weigh(self) -> numpy.ndarray:
        """Returns row weights that remove the association of group and label.

        Returns:
            One weight per row, averaging 1.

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
        frame = pandas.DataFrame(
            {"group": self.groups.to_numpy(), "label": self.labels.to_numpy()}
        )
        total = float(len(frame))
        share = frame.group.map(frame.group.value_counts() / total)
        prior = frame.label.map(frame.label.value_counts() / total)
        joint = (
            frame.groupby(["group", "label"]).group.transform("size") / total
        )
        weights = (share * prior / joint).to_numpy(dtype=float)
        normalised: numpy.ndarray = weights / weights.mean()
        logger.debug("reweighed %d rows", len(normalised))
        return normalised
