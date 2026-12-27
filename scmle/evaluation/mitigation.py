"""Reducing outcome gaps between groups by moving decision thresholds.

After a model is chosen, each group of a sensitive column can get its own
probability threshold. Two criteria are supported: equal selection rates
(demographic parity) or equal true-positive rates (equal opportunity). The
change is judged on out-of-fold development predictions and kept only if it
shrinks the gap enough without costing too much accuracy; the evidence is
recorded either way.
"""

import abc
import dataclasses
import logging
from typing import Any
from typing import ClassVar
from typing import Self

import numpy
import pandas

from scmle.contracts import errors
from scmle.contracts import records
from scmle.models import thresholds

logger = logging.getLogger(__name__)

MIN_POSITIVES = 10


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Mitigation:
    """A judged set of group thresholds.

    Attributes:
        column: Sensitive column.
        criterion: Gap the thresholds aim to close, `demographic_parity` or
            `equal_opportunity`.
        thresholds: Group name to threshold.
        gap_before: Largest between-group difference with one threshold.
        gap_after: The same with group thresholds.
        accuracy_before: Accuracy with one threshold.
        accuracy_after: Accuracy with group thresholds.
        applied: Whether the thresholds are kept.
        reason: Why they were kept or dropped.
        current: The one schema version the kind reads and writes.
        spelling: Field names to the stored keys.
    """

    current: ClassVar[int] = 2

    spelling: ClassVar[records.Spelling] = records.Spelling(
        groups={
            "gap": {"gap_before": "before", "gap_after": "after"},
            "accuracy": {
                "accuracy_before": "before",
                "accuracy_after": "after",
            },
        }
    )

    column: str
    criterion: str
    thresholds: dict[str, float]
    gap_before: float
    gap_after: float
    accuracy_before: float
    accuracy_after: float
    applied: bool
    reason: str

    def encode(self) -> dict[str, Any]:
        """Returns the JSON-ready record.

        Returns:
            A mapping of every field of the mitigation.
        """
        return self.spelling.write(dataclasses.asdict(self))

    @classmethod
    def judge(
        cls,
        probabilities: numpy.ndarray,
        groups: pandas.Series,
        actual: numpy.ndarray,
        column: str,
        criterion: str,
        base: float,
        trigger: float,
        reduction: float,
        cost: float,
    ) -> Self:
        """Finds group thresholds and decides whether they earn their place.

        Args:
            probabilities: Out-of-fold positive-class probabilities.
            groups: Group name per row.
            actual: True where the label is the positive class.
            column: Sensitive column name.
            criterion: `demographic_parity` or `equal_opportunity`.
            base: The single threshold in use.
            trigger: Gap at or below which nothing is applied.
            reduction: Share of the gap the thresholds must remove.
            cost: Most accuracy that may be given up.

        Returns:
            The mitigation with the group thresholds, the gap and accuracy
            before and after, and the reason. The thresholds are reported
            whether or not they are applied. `applied` is True only when the
            gap exceeds `trigger`, the thresholds leave at most
            `(1 - reduction)` of it, and the accuracy loss does not exceed
            `cost`; the reason names the first check that failed. Rows of
            groups without a threshold use `base`.

        Raises:
            InputError: If no criterion has that name.
        """
        rate = Rate.of(criterion, groups, actual)
        cuts = rate.cutoffs(probabilities, base)
        assigned = groups.map(cuts).fillna(base).to_numpy(float)
        single = probabilities >= base
        grouped = probabilities >= assigned
        before = rate.gap(single)
        after = rate.gap(grouped)
        kept = float((single == actual).mean())
        reached = float((grouped == actual).mean())
        loss = kept - reached
        applied = False
        if before <= trigger:
            reason = f"gap {before:.3f} is within {trigger}"
        elif after > before * (1.0 - reduction):
            reason = (
                f"thresholds cut the gap only from {before:.3f} to {after:.3f}"
            )
        elif loss > cost:
            reason = f"accuracy cost {loss:.3f} exceeds {cost}"
        else:
            applied = True
            reason = (
                f"gap {before:.3f} -> {after:.3f} for an accuracy cost of "
                f"{loss:.3f}"
            )
        logger.info("group thresholds %s: %s", criterion, reason)
        return cls(
            column=column,
            criterion=criterion,
            thresholds=cuts,
            gap_before=before,
            gap_after=after,
            accuracy_before=kept,
            accuracy_after=reached,
            applied=applied,
            reason=reason,
        )


class Rate(abc.ABC):
    """The per-group rate a fairness criterion equalises.

    Subclasses name their criterion in `criterion` and register under it;
    `Rate.of` builds the one a mitigation record names.

    Attributes:
        groups: Group name per row.
        actual: True where the label is the positive class.
        criterion: The criterion name, as the mitigation record stores it.
    """

    criterion: ClassVar[str]
    kinds: ClassVar[dict[str, type["Rate"]]] = {}

    def __init__(self, groups: pandas.Series, actual: numpy.ndarray) -> None:
        """Stores the rows the rate is taken over.

        Args:
            groups: Group name per row.
            actual: True where the label is the positive class.
        """
        self.groups = groups
        self.actual = actual

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Registers a criterion under its name.

        Args:
            **kwargs: Passed on to `object.__init_subclass__`.
        """
        super().__init_subclass__(**kwargs)
        Rate.kinds[cls.criterion] = cls

    @classmethod
    def of(
        cls, criterion: str, groups: pandas.Series, actual: numpy.ndarray
    ) -> "Rate":
        """Builds the rate of a named criterion.

        Args:
            criterion: `demographic_parity` or `equal_opportunity`.
            groups: Group name per row.
            actual: True where the label is the positive class.

        Returns:
            The criterion's rate over those rows.

        Raises:
            InputError: If no criterion has that name.
        """
        kind = Rate.kinds.get(criterion)
        if kind is None:
            logger.debug("refused fairness criterion %r", criterion)
            raise errors.InputError(
                f"unknown fairness criterion '{criterion}'; "
                f"known: {sorted(Rate.kinds)}"
            )
        return kind(groups, actual)

    @abc.abstractmethod
    def pool(self, rows: numpy.ndarray) -> numpy.ndarray:
        """The rows of a group the rate counts over.

        Args:
            rows: True for the group's rows.

        Returns:
            True for the rows in the rate's denominator.
        """

    @abc.abstractmethod
    def enough(self, rows: numpy.ndarray) -> bool:
        """Whether a group is large enough to have a rate.

        Args:
            rows: True for the group's rows.

        Returns:
            True when the group meets the criterion's minimum.
        """

    def rate(self, rows: numpy.ndarray, flagged: numpy.ndarray) -> float:
        """The share of a group's pooled rows that the rule selects.

        Args:
            rows: True for the group's rows.
            flagged: True where the row is selected by the rule.

        Returns:
            The selected share of the pooled rows.
        """
        pool = self.pool(rows)
        return float(flagged[pool].sum() / pool.sum())

    def rates(self, flagged: numpy.ndarray) -> dict[str, float]:
        """Per-group rate of the criterion.

        Args:
            flagged: True where the row is selected by the rule.

        Returns:
            Group name to rate, for the groups with at least
            `thresholds.QUORUM` rows that `enough` admits.
        """
        found = {}
        for level in self.groups.dropna().unique():
            rows = (self.groups == level).to_numpy()
            if rows.sum() >= thresholds.QUORUM and self.enough(rows):
                found[str(level)] = self.rate(rows, flagged)
        return found

    def gap(self, flagged: numpy.ndarray) -> float:
        """Largest between-group difference in the criterion's rate.

        Args:
            flagged: True where the row is selected by the rule.

        Returns:
            The largest rate minus the smallest, or 0.0 when fewer than two
            groups have a rate.
        """
        found = list(self.rates(flagged).values())
        return float(max(found) - min(found)) if len(found) > 1 else 0.0

    def cutoffs(
        self, probabilities: numpy.ndarray, base: float
    ) -> dict[str, float]:
        """Threshold per group that matches the overall rate at `base`.

        Each group's threshold is the quantile of the probabilities of its
        pooled rows that selects the same share as `base` does overall.

        Args:
            probabilities: Positive-class probabilities.
            base: The single threshold whose overall rate is matched.

        Returns:
            Group name to threshold, clipped to [0, 1], for the groups
            `enough` admits.
        """
        everyone = numpy.ones(len(self.actual), dtype=bool)
        pooled = self.pool(everyone)
        flagged = probabilities >= base
        target = float(flagged[pooled].mean()) if pooled.any() else 0.0
        cuts = {}
        for level in self.groups.dropna().unique():
            rows = (self.groups == level).to_numpy()
            if not self.enough(rows):
                continue
            cuts[str(level)] = float(
                numpy.clip(
                    numpy.quantile(
                        probabilities[self.pool(rows)], 1.0 - target
                    ),
                    0.0,
                    1.0,
                )
            )
        return cuts


class Parity(Rate):
    """Selection rate: demographic parity."""

    criterion = "demographic_parity"

    def pool(self, rows: numpy.ndarray) -> numpy.ndarray:
        """Every row of the group.

        Args:
            rows: True for the group's rows.

        Returns:
            `rows`.
        """
        return rows

    def enough(self, rows: numpy.ndarray) -> bool:
        """At least `thresholds.QUORUM` rows.

        Args:
            rows: True for the group's rows.

        Returns:
            Whether the group has enough rows.
        """
        return bool(rows.sum() >= thresholds.QUORUM)


class Opportunity(Rate):
    """True-positive rate: equal opportunity."""

    criterion = "equal_opportunity"

    def pool(self, rows: numpy.ndarray) -> numpy.ndarray:
        """The group's actual positives.

        Args:
            rows: True for the group's rows.

        Returns:
            True for the group's rows with a positive label.
        """
        return rows & self.actual

    def enough(self, rows: numpy.ndarray) -> bool:
        """At least `MIN_POSITIVES` positives.

        Args:
            rows: True for the group's rows.

        Returns:
            Whether the group has enough positives.
        """
        return bool(self.pool(rows).sum() >= MIN_POSITIVES)


CRITERIA = tuple(Rate.kinds)
