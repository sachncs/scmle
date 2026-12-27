"""Two-sided intervals for a binomial proportion, as certificates judge them.

A certificate's policy names its method: the Wilson score interval, or the
exact Clopper-Pearson interval. Each method is a `Method` subclass that
registers itself under its name.
"""

import abc
import dataclasses
import logging
import math
from typing import ClassVar

from scipy import stats

from scmle.contracts import errors
from scmle.contracts import qualification
from scmle.evaluation import coverage

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Proportion:
    """Observed successes out of a number of trials.

    Attributes:
        successes: Observed successes, between 0 and `trials`.
        trials: Trials, at least 1.
    """

    successes: int
    trials: int

    def wilson(
        self, confidence: float = qualification.DEFAULT_CONFIDENCE
    ) -> tuple[float, float]:
        """Two-sided Wilson score interval for the proportion.

        Args:
            confidence: Level of the interval, in (0, 1).

        Returns:
            (low, high), clipped to [0, 1].

        Raises:
            InputError: On a count that is not an integer in range or a
                confidence outside (0, 1).
        """
        successes, n = self.successes, self.trials
        qualification.Field(name="n").count(n, minimum=1)
        qualification.Field(name="successes").count(successes)
        if successes > n:
            logger.debug("refused %d successes of %d trials", successes, n)
            raise errors.InputError("successes must be between 0 and n")
        if not 0.0 < confidence < 1.0:
            logger.debug("refused the confidence %s", confidence)
            raise errors.InputError("confidence must be within (0, 1)")
        z = float(stats.norm.ppf(1.0 - (1.0 - confidence) / 2.0))
        p = successes / n
        scale = 1.0 + z * z / n
        centre = (p + z * z / (2.0 * n)) / scale
        half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / scale
        # The interval contains p exactly; clamp away rounding at the edges.
        return max(0.0, min(centre - half, p)), min(1.0, max(centre + half, p))

    def interval(self, confidence: float, method: str) -> tuple[float, float]:
        """Two-sided interval for the proportion by a named method.

        Args:
            confidence: Level of the interval, in (0, 1); each bound is
                one-sided at `(1 - confidence) / 2`.
            method: The name of a registered `Method` (`wilson` or
                `exact`).

        Returns:
            (low, high).

        Raises:
            InputError: On invalid counts, confidence or method.
        """
        return Method.named(method).bounds(self, confidence)


class Method(abc.ABC):
    """A registered way to compute a two-sided binomial interval.

    Attributes:
        name: Name the method is registered under, as a policy stores it.
        members: Every registered method class, by name.
    """

    name: ClassVar[str] = ""
    members: ClassVar[dict[str, type["Method"]]] = {}

    def __init_subclass__(cls, **kwargs: object) -> None:
        """Registers a subclass under its name.

        Args:
            **kwargs: Passed on to `object.__init_subclass__`.
        """
        super().__init_subclass__(**kwargs)
        Method.members[cls.name] = cls

    @classmethod
    def named(cls, name: str) -> "Method":
        """Returns the method registered under a name.

        Args:
            name: Name of a registered method.

        Returns:
            An instance of the registered method.

        Raises:
            InputError: If no method is registered under `name`.
        """
        if name not in cls.members:
            logger.debug("refused the unknown interval method %r", name)
            raise errors.InputError(f"method must be one of {METHODS}")
        return cls.members[name]()

    @abc.abstractmethod
    def bounds(
        self, proportion: Proportion, confidence: float
    ) -> tuple[float, float]:
        """Computes the interval.

        Args:
            proportion: The observed count.
            confidence: Level of the interval, in (0, 1).

        Returns:
            (low, high).
        """


class Wilson(Method):
    """The Wilson score interval."""

    name = "wilson"

    def bounds(
        self, proportion: Proportion, confidence: float
    ) -> tuple[float, float]:
        """Computes the Wilson score interval.

        Args:
            proportion: The observed count.
            confidence: Level of the interval, in (0, 1).

        Returns:
            (low, high), clipped to [0, 1].
        """
        return proportion.wilson(confidence)


class Exact(Method):
    """The exact Clopper-Pearson interval."""

    name = "exact"

    def bounds(
        self, proportion: Proportion, confidence: float
    ) -> tuple[float, float]:
        """Computes the exact Clopper-Pearson interval.

        Args:
            proportion: The observed count.
            confidence: Level of the interval, in (0, 1).

        Returns:
            (low, high).
        """
        qualification.Field(name="n").count(proportion.trials, minimum=1)
        return coverage.Binomial(
            covered=proportion.successes, rows=proportion.trials
        ).interval(level=confidence)


# how a policy computes its intervals: Wilson score, or Clopper-Pearson
METHODS = tuple(Method.members)
