"""Multiplicity adjustment for the single confirmation test.

The survivors of exploration are tested once on the confirmation set `C` and
adjusted as one family. Decisions are exact: each p-value is compared, as the
exact binary fraction it is, with an exact threshold, so the decision never
depends on rounding. Adjusted p-values are reported as floats.

Guarantees (what the procedures promise, with the assumptions they need):

``bh``
    Benjamini and Hochberg (1995, J. R. Stat. Soc. B 57:289), step-up at
    ``k * alpha / m``. FDR <= ``alpha * m0 / m`` when the p-values are
    independent or positively regression dependent (PRDS; Benjamini and
    Yekutieli 2001).
``by``
    Benjamini and Yekutieli (2001, Ann. Statist. 29:1165, Theorem 1.3):
    BH at ``alpha / sum_{i<=m} 1/i``. FDR <= ``alpha * m0 / m`` under
    *arbitrary* dependence. This is the default because the tests on `C` all
    read the same rows. The statements for BH and BY were read in the
    `scipy.stats.false_discovery_control` documentation, which cites those
    theorems; the original papers were not re-read.
``holm``
    Holm (1979, Scand. J. Statist. 6:65), step-down at ``alpha / (m - k +
    1)``. Strong FWER control at ``alpha`` under any dependence (confirmed
    from secondary sources, see Goeman and Solari 2010, Ann. Statist.
    38:3782, which proves it for sequentially rejective procedures).
``bonferroni``
    Reject when ``p <= alpha / m``; FWER <= ``alpha`` under any dependence.

All four apply to a family of ``m`` hypotheses fixed *before* the p-values
are seen. Here the family is the survivor set frozen in the ledger, selected
using `X` only; because `C` is independent of `X`, the guarantee holds
conditionally on that selection.
"""

import abc
from collections.abc import Sequence
import dataclasses
from fractions import Fraction
import logging
from typing import Any
from typing import ClassVar

from scmle.assurance.ledger import budget
from scmle.contracts import errors
from scmle.contracts import qualification

logger = logging.getLogger(__name__)

STATEMENTS = {
    budget.Correction.BH: (
        "FDR <= alpha * m0 / m if the p-values on C are independent or "
        "positively regression dependent"
    ),
    budget.Correction.BY: ("FDR <= alpha * m0 / m under arbitrary dependence"),
    budget.Correction.HOLM: "FWER <= alpha under arbitrary dependence",
    budget.Correction.BONFERRONI: ("FWER <= alpha under arbitrary dependence"),
}


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Adjustment:
    """Adjusted p-values and decisions, in the order of the input.

    Attributes:
        rule: The procedure.
        alpha: The level.
        adjusted: Adjusted p-values in [0, 1].
        rejected: Exact decision per hypothesis.
    """

    rule: budget.Correction
    alpha: Fraction
    adjusted: tuple[float, ...]
    rejected: tuple[bool, ...]

    @classmethod
    def compute(
        cls,
        pvalues: Sequence[float],
        rule: budget.Correction,
        alpha: Fraction,
    ) -> "Adjustment":
        """Adjusts a family of p-values and decides at level `alpha`.

        Args:
            pvalues: One p-value per hypothesis, each in [0, 1].
            rule: `bh`, `by`, `holm` or `bonferroni`; the `Procedure`
                registered for it computes the count and the scaling.
            alpha: Level in (0, 1).

        Returns:
            The adjusted p-values and exact rejection decisions, each in the
            order of `pvalues`; an empty family gives empty tuples.

        Raises:
            ValueError: On an unknown rule, a level outside (0, 1) or a
                p-value outside [0, 1].
        """
        if not isinstance(rule, budget.Correction):
            logger.debug("multiplicity rule %r is not a Correction", rule)
            raise errors.InputError("rule must be a Correction")
        if not 0 < alpha < 1:
            logger.debug("multiplicity level %s is outside (0, 1)", alpha)
            raise errors.InputError("alpha must be strictly between 0 and 1")
        values = [
            qualification.Field(name="p-value").probability(p) for p in pvalues
        ]
        m = len(values)
        if m == 0:
            return cls(rule=rule, alpha=alpha, adjusted=(), rejected=())
        procedure = Procedure.kinds[rule]()
        order = sorted(range(m), key=lambda i: (values[i], i))
        exact = [Fraction(values[i]) for i in order]
        count = procedure.count(exact, alpha)
        scaled = procedure.scale([values[i] for i in order])
        adjusted = [0.0] * m
        rejected = [False] * m
        for rank, index in enumerate(order):
            adjusted[index] = scaled[rank]
            rejected[index] = rank < count
        return cls(
            rule=rule,
            alpha=alpha,
            adjusted=tuple(adjusted),
            rejected=tuple(rejected),
        )


class Procedure(abc.ABC):
    """One multiplicity procedure: how many to reject and how to adjust.

    Each subclass names the `budget.Correction` it implements and registers
    itself in `kinds` when its class is defined, so `Adjustment.compute`
    picks the procedure without a branch per rule.

    Attributes:
        kinds: The procedure class of every correction.
        correction: The correction this procedure implements.
    """

    kinds: ClassVar[dict[budget.Correction, type["Procedure"]]] = {}
    correction: ClassVar[budget.Correction]

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Registers the procedure under its correction.

        Args:
            **kwargs: Passed on to `object.__init_subclass__`.
        """
        super().__init_subclass__(**kwargs)
        Procedure.kinds[cls.correction] = cls

    @abc.abstractmethod
    def count(self, exact: list[Fraction], alpha: Fraction) -> int:
        """Counts the rejections, comparing exact values with thresholds.

        Args:
            exact: The p-values as exact fractions, sorted increasingly.
            alpha: The level.

        Returns:
            The number of smallest p-values rejected.
        """

    @abc.abstractmethod
    def scale(self, ordered: list[float]) -> list[float]:
        """Computes the adjusted p-values.

        Args:
            ordered: The p-values, sorted increasingly.

        Returns:
            The adjusted p-values in the same order, each in [0, 1].
        """


class Hochberg(Procedure):
    """Benjamini-Hochberg step-up at ``k * alpha / (m * factor)``."""

    correction = budget.Correction.BH

    def factor(self, m: int) -> Fraction:  # noqa: ARG002 -- BH divides by one; `Yekutieli` overrides it with the harmonic number
        """Gives the divisor of the step-up thresholds.

        Args:
            m: Number of hypotheses.

        Returns:
            One for BH.
        """
        return Fraction(1)

    def count(self, exact: list[Fraction], alpha: Fraction) -> int:
        """Finds the largest ``k`` with ``p_(k) <= k * alpha / (m factor)``.

        Args:
            exact: The p-values as exact fractions, sorted increasingly.
            alpha: The level.

        Returns:
            That ``k``, or zero when no p-value meets its threshold.
        """
        m = len(exact)
        factor = self.factor(m)
        return max(
            (
                k
                for k in range(1, m + 1)
                if exact[k - 1] <= k * alpha / (m * factor)
            ),
            default=0,
        )

    def scale(self, ordered: list[float]) -> list[float]:
        """Scales ``p_(k)`` by ``m * factor / k`` and makes it monotone.

        Args:
            ordered: The p-values, sorted increasingly.

        Returns:
            The step-up adjusted p-values.
        """
        m = len(ordered)
        scale = float(m * self.factor(m))
        return self.monotone(
            [min(1.0, ordered[k] * scale / (k + 1)) for k in range(m)]
        )

    @staticmethod
    def monotone(scaled: list[float]) -> list[float]:
        """Takes the running minimum from the largest rank down.

        Args:
            scaled: Scaled p-values sorted by increasing p-value.

        Returns:
            A new list in which each entry is the minimum of itself and
            every later entry.
        """
        out = list(scaled)
        for k in range(len(out) - 2, -1, -1):
            out[k] = min(out[k], out[k + 1])
        return out


class Yekutieli(Hochberg):
    """Benjamini-Yekutieli: BH at ``alpha / sum_{i <= m} 1 / i``."""

    correction = budget.Correction.BY

    def factor(self, m: int) -> Fraction:
        """Computes the harmonic number as an exact fraction.

        Args:
            m: Number of terms.

        Returns:
            ``sum_{i <= m} 1 / i``, exactly; zero when `m` is zero.
        """
        return sum((Fraction(1, i) for i in range(1, m + 1)), Fraction(0))


class Holm(Procedure):
    """Holm step-down at ``alpha / (m - k + 1)``."""

    correction = budget.Correction.HOLM

    def count(self, exact: list[Fraction], alpha: Fraction) -> int:
        """Rejects in order while ``p_(k+1) <= alpha / (m - k)``.

        Args:
            exact: The p-values as exact fractions, sorted increasingly.
            alpha: The level.

        Returns:
            The number of p-values rejected before the first that fails.
        """
        m = len(exact)
        count = 0
        while count < m and exact[count] <= alpha / (m - count):
            count += 1
        return count

    def scale(self, ordered: list[float]) -> list[float]:
        """Scales ``p_(k)`` by ``m - k + 1`` and makes it monotone.

        Args:
            ordered: The p-values, sorted increasingly.

        Returns:
            The step-down adjusted p-values.
        """
        m = len(ordered)
        return self.ratchet([min(1.0, ordered[k] * (m - k)) for k in range(m)])

    @staticmethod
    def ratchet(scaled: list[float]) -> list[float]:
        """Takes the running maximum from the smallest rank up.

        Args:
            scaled: Scaled p-values sorted by increasing p-value.

        Returns:
            A new list in which each entry is the maximum of itself and
            every earlier entry.
        """
        out = list(scaled)
        for k in range(1, len(out)):
            out[k] = max(out[k], out[k - 1])
        return out


class Bonferroni(Procedure):
    """Bonferroni: reject when ``p <= alpha / m``."""

    correction = budget.Correction.BONFERRONI

    def count(self, exact: list[Fraction], alpha: Fraction) -> int:
        """Counts the p-values at most ``alpha / m``.

        Args:
            exact: The p-values as exact fractions, sorted increasingly.
            alpha: The level.

        Returns:
            The number of rejections.
        """
        m = len(exact)
        return sum(1 for p in exact if p <= alpha / m)

    def scale(self, ordered: list[float]) -> list[float]:
        """Scales every p-value by ``m``.

        Args:
            ordered: The p-values, sorted increasingly.

        Returns:
            ``min(1, m p)`` for each.
        """
        m = len(ordered)
        return [min(1.0, p * m) for p in ordered]
