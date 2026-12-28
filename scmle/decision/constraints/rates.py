"""Group rates, their intervals and the feasibility of a set of criteria.

The rates each fairness criterion compares (`Criterion`, `Rate`), their counts
per group (`Cohort.tabulate`), the Wilson interval of one rate and Newcombe's
hybrid interval of a difference (`Proportion`), and the refusal of
incompatible criteria at the measured base rates (`Prevalence.check`).
"""

import abc
from collections.abc import Sequence
import dataclasses
import itertools
import logging
from typing import Any
from typing import ClassVar
from typing import Self

import numpy
from numpy.typing import ArrayLike
from numpy.typing import NDArray
from scipy import stats

from scmle.assurance.charter import decision
from scmle.assurance.framing import costs
from scmle.contracts import errors

logger = logging.getLogger(__name__)

INCOMPATIBLE = (
    frozenset({"demographic_parity", "predictive_parity"}),
    frozenset({"demographic_parity", "equalized_odds"}),
    frozenset({"equalized_odds", "predictive_parity"}),
)


class InfeasibleError(ValueError):
    """The declared criteria cannot hold together for these base rates."""


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Proportion:
    """A count of successes out of a number of trials.

    Attributes:
        count: Number of successes.
        total: Number of trials; positive.
    """

    count: float
    total: float

    def wilson(self, z: float) -> tuple[float, float]:
        """Computes the Wilson score interval for the proportion.

        Args:
            z: Normal quantile of the interval.

        Returns:
            The lower and upper ends of the interval.
        """
        total = self.total
        p = self.count / total
        denom = 1.0 + z * z / total
        centre = (p + z * z / (2 * total)) / denom
        half = z * numpy.sqrt(p * (1 - p) / total + z * z / (4 * total * total))
        return float(centre - half / denom), float(centre + half / denom)

    def newcombe(
        self, other: "Proportion", confidence: float
    ) -> tuple[float, float]:
        """Computes Newcombe's hybrid score interval for `p_self - p_other`.

        Args:
            other: The proportion subtracted.
            confidence: Two-sided confidence level of the interval.

        Returns:
            The lower and upper ends of the interval for the difference.
        """
        z = float(stats.norm.ppf(1 - (1 - confidence) / 2))
        pa, pb = self.count / self.total, other.count / other.total
        la, ua = self.wilson(z)
        lb, ub = other.wilson(z)
        d = pa - pb
        lower = d - float(numpy.sqrt((pa - la) ** 2 + (ub - pb) ** 2))
        upper = d + float(numpy.sqrt((ua - pa) ** 2 + (pb - lb) ** 2))
        return lower, upper


class Rate(abc.ABC):
    """A group rate a fairness criterion compares, registered by `name`.

    Attributes:
        name: The rate's name in a table.
        registry: Every rate, by name.
    """

    name: ClassVar[str] = ""
    registry: ClassVar[dict[str, type["Rate"]]] = {}

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Registers a subclass under its `name`.

        Args:
            **kwargs: Passed on to `object.__init_subclass__`.
        """
        super().__init_subclass__(**kwargs)
        Rate.registry[cls.name] = cls

    @abc.abstractmethod
    def parts(
        self, outcomes: NDArray[numpy.float64], actions: NDArray[numpy.float64]
    ) -> tuple[NDArray[numpy.float64], NDArray[numpy.float64]]:
        """The numerator and denominator indicator of each row.

        Args:
            outcomes: Outcomes, 0 or 1.
            actions: Actions, 0 or 1, aligned with `outcomes`.

        Returns:
            Each row's contribution to the rate's numerator and denominator.
        """


class Selection(Rate):
    """The share of rows acted on."""

    name = "selection"

    def parts(
        self, outcomes: NDArray[numpy.float64], actions: NDArray[numpy.float64]
    ) -> tuple[NDArray[numpy.float64], NDArray[numpy.float64]]:
        """Acted-on rows over all rows.

        Args:
            outcomes: Unused; the outcomes.
            actions: Actions, 0 or 1.

        Returns:
            The actions and a one per row.
        """
        del outcomes
        return actions, numpy.ones_like(actions)


class Sensitivity(Rate):
    """The true-positive rate."""

    name = "tpr"

    def parts(
        self, outcomes: NDArray[numpy.float64], actions: NDArray[numpy.float64]
    ) -> tuple[NDArray[numpy.float64], NDArray[numpy.float64]]:
        """Acted-on positives over positives.

        Args:
            outcomes: Outcomes, 0 or 1.
            actions: Actions, 0 or 1.

        Returns:
            The acted-on positives and the positives.
        """
        return actions * outcomes, outcomes


class Fallout(Rate):
    """The false-positive rate."""

    name = "fpr"

    def parts(
        self, outcomes: NDArray[numpy.float64], actions: NDArray[numpy.float64]
    ) -> tuple[NDArray[numpy.float64], NDArray[numpy.float64]]:
        """Acted-on negatives over negatives.

        Args:
            outcomes: Outcomes, 0 or 1.
            actions: Actions, 0 or 1.

        Returns:
            The acted-on negatives and the negatives.
        """
        return actions * (1.0 - outcomes), 1.0 - outcomes


class Precision(Rate):
    """The positive predictive value."""

    name = "ppv"

    def parts(
        self, outcomes: NDArray[numpy.float64], actions: NDArray[numpy.float64]
    ) -> tuple[NDArray[numpy.float64], NDArray[numpy.float64]]:
        """Acted-on positives over acted-on rows.

        Args:
            outcomes: Outcomes, 0 or 1.
            actions: Actions, 0 or 1.

        Returns:
            The acted-on positives and the actions.
        """
        return actions * outcomes, actions


class Criterion:
    """A fairness criterion: the rates it compares across groups.

    Attributes:
        name: The criterion's name in a charter.
        rates: The names of the rates it compares, in order.
        positive: Whether group cuts match a rate over positive outcomes
            only (a true-positive rate) rather than over all rows.
        adjustable: Whether group thresholds can target the criterion.
        registry: Every criterion, by name.
    """

    name: ClassVar[str] = ""
    rates: ClassVar[tuple[str, ...]] = ()
    positive: ClassVar[bool] = False
    adjustable: ClassVar[bool] = True
    registry: ClassVar[dict[str, type["Criterion"]]] = {}

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Registers a subclass under its `name`.

        Args:
            **kwargs: Passed on to `object.__init_subclass__`.
        """
        super().__init_subclass__(**kwargs)
        Criterion.registry[cls.name] = cls

    @classmethod
    def named(cls, name: str) -> "Criterion":
        """The criterion registered under `name`.

        Args:
            name: One of `demographic_parity`, `equal_opportunity`,
                `equalized_odds` and `predictive_parity`.

        Returns:
            An instance of the registered criterion. Another name fails with
            a `KeyError`.
        """
        return cls.registry[name]()

    def measures(self) -> list[Rate]:
        """The rates the criterion compares, in order.

        Returns:
            One instance of each compared rate.
        """
        return [Rate.registry[name]() for name in self.rates]

    def align(
        self,
        scores: NDArray[numpy.float64],
        outcomes: NDArray[numpy.float64],
        labels: NDArray[Any],
        names: list[str],
        rate: float,
    ) -> dict[str, float] | None:
        """Each group's score quantile that gives it a common rate.

        Args:
            scores: Development scores.
            outcomes: Development outcomes, 0 or 1.
            labels: Group label per row.
            names: The groups, as text.
            rate: The common selection (or true-positive) rate.

        Returns:
            The cut of each group, or None when a group has no row to cut.
        """
        cuts: dict[str, float] = {}
        for name in names:
            m = labels.astype(str) == name
            pool = scores[m & (outcomes == 1)] if self.positive else scores[m]
            if pool.size == 0:
                return None
            cuts[name] = float(numpy.quantile(pool, 1.0 - rate))
        return cuts


class Demographic(Criterion):
    """Demographic parity: equal selection rates."""

    name = "demographic_parity"
    rates = ("selection",)


class Opportunity(Criterion):
    """Equal opportunity: equal true-positive rates."""

    name = "equal_opportunity"
    rates = ("tpr",)
    positive = True


class Odds(Criterion):
    """Equalized odds: equal true- and false-positive rates."""

    name = "equalized_odds"
    rates = ("tpr", "fpr")
    positive = True


class Parity(Criterion):
    """Predictive parity: equal positive predictive values."""

    name = "predictive_parity"
    rates = ("ppv",)
    adjustable = False


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Cohort:
    """Outcomes, actions and group labels of the rows a criterion compares.

    Attributes:
        outcomes: Outcomes, 0 or 1.
        actions: Actions, 0 or 1, aligned with `outcomes`.
        groups: Group label per row.
    """

    outcomes: NDArray[numpy.float64]
    actions: NDArray[numpy.float64]
    groups: NDArray[Any]

    @classmethod
    def prepare(cls, y: ArrayLike, acts: ArrayLike, groups: ArrayLike) -> Self:
        """Validates outcomes, actions and group labels.

        Args:
            y: Outcomes, 0 or 1.
            acts: Actions, 0 or 1, aligned with `y`.
            groups: Group label per row.

        Returns:
            The cohort, outcomes and actions as float arrays.

        Raises:
            ValueError: If `groups` does not have the length of `y`. Invalid
                outcomes or actions are rejected with a `ValueError` by
                `costs.Outcomes.pair`.
        """
        outcomes, actions = costs.Outcomes(y).pair(acts)
        labels = numpy.asarray(groups)
        if labels.shape != outcomes.shape:
            raise errors.InputError("groups must have the length of y")
        return cls(outcomes=outcomes, actions=actions, groups=labels)

    def tabulate(
        self, criterion: str
    ) -> dict[str, dict[Any, tuple[float, float]]]:
        """Counts `(numerator, denominator)` per group for each compared rate.

        Args:
            criterion: One of `demographic_parity`, `equal_opportunity`,
                `equalized_odds` and `predictive_parity`.

        Returns:
            For each rate the criterion compares (`selection`, `tpr`, `fpr` or
            `ppv`), a mapping from group label to the numerator and
            denominator of that rate. The denominator is the group's rows
            (`selection`), positives (`tpr`), negatives (`fpr`) or acted-on
            rows (`ppv`) and can be zero. Another `criterion` fails with a
            `KeyError`.
        """
        tables: dict[str, dict[Any, tuple[float, float]]] = {}
        for rate in Criterion.named(criterion).measures():
            table: dict[Any, tuple[float, float]] = {}
            for g in numpy.unique(self.groups):
                m = self.groups == g
                numerator, denominator = rate.parts(
                    self.outcomes[m], self.actions[m]
                )
                table[g] = (float(numerator.sum()), float(denominator.sum()))
            tables[rate.name] = table
        return tables

    def contrast(self, criterion: str) -> float:
        """Computes the largest gap between groups in the criterion's rates.

        Args:
            criterion: The fairness criterion.

        Returns:
            The largest difference between the highest and lowest group rate
            over the criterion's rates; a group with an empty denominator
            counts as rate 0.
        """
        worst = 0.0
        for table in self.tabulate(criterion).values():
            shares = [c / t if t > 0 else 0.0 for c, t in table.values()]
            worst = max(worst, max(shares) - min(shares))
        return worst

    def aggregate(
        self,
        names: list[Any],
        criterion: str,
        inverse: NDArray[numpy.intp],
        count: int,
    ) -> NDArray[numpy.float64]:
        """Sums each rate's numerator and denominator per cluster and group.

        Args:
            names: The groups, sorted.
            criterion: The declared fairness criterion.
            inverse: The cluster index of each row.
            count: The number of clusters.

        Returns:
            Totals with axes `(cluster, rate, group, 2)`, the last axis
            holding numerator and denominator.
        """
        columns = []
        for rate in Criterion.named(criterion).measures():
            numerator, denominator = rate.parts(self.outcomes, self.actions)
            for name in names:
                inside = (self.groups == name).astype(float)
                for part in (numerator, denominator):
                    sums = numpy.zeros(count)
                    numpy.add.at(sums, inverse, part * inside)
                    columns.append(sums)
        return numpy.column_stack(columns).reshape(count, -1, len(names), 2)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Prevalence:
    """Outcomes and group labels, for the base rate of each group.

    Attributes:
        outcomes: Outcomes, 0 or 1.
        groups: Group label per row.
    """

    outcomes: NDArray[numpy.float64]
    groups: NDArray[Any]

    @classmethod
    def measure(cls, y: ArrayLike, groups: ArrayLike) -> Self:
        """Validates outcomes and group labels.

        Args:
            y: Outcomes, 0 or 1.
            groups: Group label per row.

        Returns:
            The outcomes and labels.

        Raises:
            ValueError: If `groups` and `y` differ in length.
        """
        outcomes = costs.Outcomes.dichotomous(y, "y")
        labels = numpy.asarray(groups)
        if labels.shape != outcomes.shape:
            raise errors.InputError("groups and y must have the same length")
        return cls(outcomes=outcomes, groups=labels)

    def count(self) -> dict[str, tuple[float, float]]:
        """Counts the positive outcomes and rows of each group.

        Returns:
            For each group label (as text), the number of positive outcomes
            and the number of rows.
        """
        return {
            str(g): (
                float(self.outcomes[self.groups == g].sum()),
                float((self.groups == g).sum()),
            )
            for g in numpy.unique(self.groups)
        }

    def check(
        self, constraints: Sequence[decision.Constraint], alpha: float = 0.05
    ) -> dict[str, Any]:
        """Checks that the criteria can hold together at the base rates.

        Raises when two incompatible criteria are declared and the base rates
        differ; otherwise reports the comparison.

        Args:
            constraints: The declared fairness constraints.
            alpha: Total level of the base-rate comparison, split over group
                pairs.

        Returns:
            A mapping with `base_rates` (the share of positives per group, by
            group label as text), `differ` (whether any pair of groups has
            base rates whose interval for the difference excludes zero),
            `conflicts` (the incompatible pairs of declared criteria, as
            lists) and `refused` (always False, since a refusal raises).

        Raises:
            InfeasibleError: Naming the conflicting pair, when two
                declared criteria are incompatible and the groups' base rates
                differ (their interval for the difference excludes zero).
        """
        rates = self.count()
        names = sorted(rates)
        differ = False
        pairs = list(itertools.combinations(names, 2))
        for a, b in pairs:
            lo, hi = Proportion(count=rates[a][0], total=rates[a][1]).newcombe(
                Proportion(count=rates[b][0], total=rates[b][1]),
                1.0 - alpha / max(len(pairs), 1),
            )
            if lo > 0.0 or hi < 0.0:
                differ = True
        criteria = [c.criterion for c in constraints]
        conflicts = [
            tuple(sorted(pair))
            for pair in itertools.combinations(sorted(set(criteria)), 2)
            if frozenset(pair) in INCOMPATIBLE
        ]
        if conflicts and differ:
            pair = conflicts[0]
            logger.debug("refused: %s and %s conflict", pair[0], pair[1])
            shares = {n: round(c / t, 4) for n, (c, t) in rates.items()}
            raise InfeasibleError(
                f"{pair[0]} and {pair[1]} cannot both hold: the base rates "
                f"differ ({shares})"
            )
        return {
            "base_rates": {n: c / t for n, (c, t) in rates.items()},
            "differ": differ,
            "conflicts": [list(c) for c in conflicts],
            "refused": False,
        }
