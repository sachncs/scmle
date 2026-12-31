"""How well an attack score separates training rows from others.

`Membership` holds the attack scores of members (development rows) and
non-members (evaluation rows), and reads off what every membership attack
decides on: the ROC AUC with its DeLong interval, the AUC of a resample,
and the true-positive rate at an achieved false-positive rate. The attacks
are in `membership`, `memorization`, `quantile`, `entity` and `pii`.
"""

import dataclasses
import logging
import math
from typing import Any

import numpy
from scipy import stats

from scmle.evaluation.holistic import probe

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Membership:
    """The attack scores of members and non-members.

    Attributes:
        members: Scores of development rows (finite only).
        others: Scores of evaluation rows (finite only).
    """

    members: numpy.ndarray
    others: numpy.ndarray

    @classmethod
    def of(cls, members: Any, others: Any) -> "Membership":
        """Builds the record, dropping rows with an undefined score.

        Args:
            members: Member scores.
            others: Non-member scores.

        Returns:
            The record over the finite scores.
        """
        inside = numpy.asarray(members, float)
        outside = numpy.asarray(others, float)
        return cls(
            members=inside[numpy.isfinite(inside)],
            others=outside[numpy.isfinite(outside)],
        )

    def labels(self) -> numpy.ndarray:
        """Membership of the pooled rows, members first.

        Returns:
            1 for each member, then 0 for each non-member.
        """
        return numpy.concatenate(
            [numpy.ones(len(self.members)), numpy.zeros(len(self.others))]
        )

    def scores(self) -> numpy.ndarray:
        """The pooled scores, members first.

        Returns:
            The concatenated scores.
        """
        return numpy.concatenate([self.members, self.others])

    @staticmethod
    def area(labels: numpy.ndarray, scores: numpy.ndarray) -> float | None:
        """ROC AUC by the Mann-Whitney rank sum, ties counted half.

        Args:
            labels: 1 for members, 0 for non-members.
            scores: Their scores.

        Returns:
            The AUC, None without both members and non-members.
        """
        positives = int(labels.sum())
        negatives = len(labels) - positives
        if positives == 0 or negatives == 0:
            return None
        ranks = stats.rankdata(scores)
        total = ranks[labels == 1].sum() - positives * (positives + 1) / 2
        return float(total / (positives * negatives))

    def interval(self, level: float) -> probe.Interval:
        """The AUC with its DeLong normal interval (Biometrics 44, 1988).

        The variance sums the member and non-member placement variances
        (each row's share of the other side it outranks, ties half, read
        off mid-ranks) over their counts; scikit-learn and SciPy give no
        AUC interval, so it is computed here.

        Args:
            level: Two-sided confidence level.

        Returns:
            The AUC and its interval clipped to [0, 1]; the estimate is
            None (no bounds) without two members and two non-members.
        """
        inside, outside = len(self.members), len(self.others)
        if min(inside, outside) < 2:  # noqa: PLR2004 -- a sample variance
            return probe.Interval(estimate=None)
        ranks = stats.rankdata(self.scores())
        placed = (ranks[:inside] - stats.rankdata(self.members)) / outside
        beaten = 1.0 - (ranks[inside:] - stats.rankdata(self.others)) / inside
        area = float(placed.mean())
        spread = math.sqrt(
            placed.var(ddof=1) / inside + beaten.var(ddof=1) / outside
        )
        half = float(stats.norm.ppf(0.5 + level / 2.0)) * spread
        return probe.Interval(
            estimate=area, low=max(0.0, area - half), high=min(1.0, area + half)
        )

    def auc(self, positions: numpy.ndarray) -> float | None:
        """The AUC of a resample of the pooled rows.

        Args:
            positions: Positions in the pooled rows (with repeats).

        Returns:
            The AUC, None when the resample lacks members or non-members.
        """
        return self.area(self.labels()[positions], self.scores()[positions])

    def rate(self, fpr: float) -> tuple[int, int, float]:
        """True positives at the smallest achievable FPR of at least `fpr`.

        The threshold is the k-th largest non-member score, k = ceil(`fpr`
        x non-members), and a row is flagged at or above it, so at least
        `fpr` of the non-members are flagged and ties at the threshold
        raise the achieved FPR instead of hiding members.

        Args:
            fpr: The nominal false-positive rate.

        Returns:
            Members flagged, members, and the achieved FPR.
        """
        count = len(self.others)
        rank = min(count, max(1, math.ceil(round(fpr * count, 9))))
        threshold = float(numpy.sort(self.others)[count - rank])
        flagged = int((self.members >= threshold).sum())
        achieved = float((self.others >= threshold).mean())
        return flagged, len(self.members), achieved
