"""Subgroup coverage: sample share against deployment share.

For each level of a named subgroup column the sample share carries an exact
(Clopper-Pearson) binomial interval. The deployment share comes from a
deployment sample or from stated marginals. Without either, every level is
`unverifiable`: the check never reports `pass` without a reference.

A `pass` means the deployment share lies inside the sample-share interval,
not that the sample represents the population. The deployment share is
treated as exact, so with a small deployment sample the check is
anti-conservative. A coverage gap is where the validation design should
stratify.
"""

from collections.abc import Mapping
import dataclasses
import logging
from typing import Any
from typing import ClassVar

import pandas
from scipy import stats

from scmle.assurance.robustness import shift
from scmle.contracts import errors

logger = logging.getLogger(__name__)

ALPHA = 0.05
MISSING_LEVEL = "<missing>"


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Cell:
    """Coverage of one level of one subgroup column.

    Attributes:
        column: Subgroup column.
        level: The level.
        count: Sample rows at the level.
        rows: Sample rows in total.
        share: ``count / rows``.
        interval: Exact interval for the sample share.
        deployment: Share in the deployment population, or None.
        status: `pass`, `fail` or `unverifiable`.
        current: The one schema version the kind reads and writes.
    """

    current: ClassVar[int] = 2

    column: str
    level: str
    count: int
    rows: int
    share: float
    interval: tuple[float, float]
    deployment: float | None
    status: shift.Status

    def encode(self) -> dict[str, Any]:
        """Converts the record to a JSON-ready dictionary.

        Returns:
            The fields by name, with `status` as its string value and
            `interval` as a two-element list.
        """
        record = dataclasses.asdict(self)
        record["status"] = self.status.value
        record["interval"] = list(self.interval)
        return record

    @staticmethod
    def label(column: pandas.Series) -> pandas.Series:
        """Labels each value of a column as text, missing values included.

        Args:
            column: The column to label.

        Returns:
            The values as strings, with missing values named
            `MISSING_LEVEL`.
        """
        labels = column.astype("object").where(column.notna(), MISSING_LEVEL)
        return labels.astype(str)

    @classmethod
    def shares(cls, column: pandas.Series) -> dict[str, float]:
        """Computes the level shares of a column.

        Missing values form their own level, named `MISSING_LEVEL`.

        Args:
            column: The column to tabulate.

        Returns:
            Level label (as a string) to the share of rows at that level. The
            shares sum to 1; levels are ordered by decreasing share.
        """
        return {
            str(k): float(v)
            for k, v in cls.label(column).value_counts(normalize=True).items()
        }

    @classmethod
    def represent(
        cls,
        sample: pandas.Series,
        deployment: Mapping[str, float] | None,
        alpha: float = ALPHA,
    ) -> tuple["Cell", ...]:
        """Compares a column's level shares with the deployment shares.

        Args:
            sample: The column in the exploration set.
            deployment: Level to deployment share, or None when there is no
                reference (every level is then `unverifiable`).
            alpha: One minus the confidence of the interval, in (0, 1).

        Returns:
            One record per level seen in the sample or the deployment, sorted
            by level. A level absent from the sample has count 0.

        Raises:
            InputError: On an alpha outside (0, 1) or an empty sample.
        """
        if not 0.0 < alpha < 1.0:
            logger.debug("coverage refused: alpha %s outside (0, 1)", alpha)
            raise errors.InputError("alpha must be within (0, 1)")
        rows = len(sample)
        if rows == 0:
            logger.debug("coverage refused: the sample is empty")
            raise errors.InputError("the sample is empty")
        counts = cls.label(sample).value_counts()
        levels = sorted(set(counts.index) | set(deployment or {}))
        out = []
        for level in levels:
            count = int(counts.get(level, 0))
            interval = stats.binomtest(count, rows).proportion_ci(
                confidence_level=1.0 - alpha, method="exact"
            )
            target = None if deployment is None else deployment.get(level, 0.0)
            if target is None:
                status = shift.Status.UNVERIFIABLE
            elif interval.low <= target <= interval.high:
                status = shift.Status.PASS
            else:
                status = shift.Status.FAIL
            out.append(
                cls(
                    column=str(sample.name),
                    level=str(level),
                    count=count,
                    rows=rows,
                    share=count / rows,
                    interval=(float(interval.low), float(interval.high)),
                    deployment=target,
                    status=status,
                )
            )
        return tuple(out)
