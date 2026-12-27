"""Bivariate association tests the ledger can run, with a code-path hash.

Each statistic takes a feature and a target and returns a p-value, a test
statistic and an effect size. The same function runs on `X` during
exploration and on `C` during confirmation, so a hypothesis is a (column,
statistic) pair rather than a result.

Validity. `Spearman` uses the t approximation with ``n - 2`` degrees of
freedom (the one `scipy.stats.spearmanr` uses) and `Kruskal` the chi-square
approximation of `scipy.stats.kruskal`. Both assume independent rows. On
grouped or serially dependent data their p-values are not valid, which is
exactly what the negative controls in `controls` measure; a user with such
data should read the control, not the p-values. Pairs with a missing value are
dropped, and an untestable pair (fewer than three pairs, or a constant
variable) gets ``p = 1`` so it cannot be rejected.
"""

import abc
import dataclasses
import hashlib
import inspect
import logging
from typing import ClassVar

import numpy
from scipy import stats

from scmle.contracts import errors

logger = logging.getLogger(__name__)

TWO_SIDED = "two-sided"
GREATER = "greater"
LESS = "less"
DIRECTIONS = (TWO_SIDED, GREATER, LESS)
MIN_PAIRS = 3
MIN_CLASSES = 2


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Outcome:
    """Result of one statistic.

    Attributes:
        p: P-value in [0, 1] (1 when the pair is untestable).
        statistic: The test statistic (Spearman's rho, or Kruskal's H).
        effect: Effect size (rho, or H / (n - 1)).
        n: Rows used.
        note: Why the pair was untestable, or an empty string.
    """

    p: float
    statistic: float
    effect: float
    n: int
    note: str = ""

    @classmethod
    def untestable(cls, n: int, note: str) -> "Outcome":
        """Builds the outcome of a pair that cannot be tested.

        Args:
            n: Number of complete rows that were available.
            note: Why the pair is untestable.

        Returns:
            An outcome with ``p = 1`` and zero statistic and effect, so the
            pair can never be rejected.
        """
        return cls(p=1.0, statistic=0.0, effect=0.0, n=n, note=note)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Pair:
    """Two variables restricted to the rows where both are present.

    Attributes:
        x: First variable, as floats.
        y: Second variable, as floats, the same length as `x`.
    """

    x: numpy.ndarray
    y: numpy.ndarray

    @classmethod
    def complete(cls, x: numpy.ndarray, y: numpy.ndarray) -> "Pair":
        """Restricts both arrays to rows where neither value is missing.

        Args:
            x: First variable.
            y: Second variable, the same length as `x`.

        Returns:
            The two float arrays after dropping every row in which either
            value is NaN or infinite, in the original row order.

        Raises:
            InputError: If the arrays differ in shape or are not
                one-dimensional.
        """
        xs = numpy.asarray(x, dtype=float)
        ys = numpy.asarray(y, dtype=float)
        if xs.shape != ys.shape or xs.ndim != 1:
            logger.debug(
                "refused arrays of shapes %s and %s", xs.shape, ys.shape
            )
            raise errors.InputError(
                "x and y must be one-dimensional and equally long"
            )
        keep = numpy.isfinite(xs) & numpy.isfinite(ys)
        return cls(x=xs[keep], y=ys[keep])


class Statistic(abc.ABC):
    """A registered association statistic.

    Each subclass registers itself under its `name`; `named` returns the
    statistic registered under a name.

    Attributes:
        name: Name the statistic is registered under.
        members: Every registered statistic class, by name.
    """

    name: ClassVar[str] = ""
    members: ClassVar[dict[str, type["Statistic"]]] = {}

    def __init_subclass__(cls, **kwargs: object) -> None:
        """Registers a subclass under its name.

        Args:
            **kwargs: Passed on to `object.__init_subclass__`.
        """
        super().__init_subclass__(**kwargs)
        Statistic.members[cls.name] = cls

    @classmethod
    def named(cls, name: str) -> "Statistic":
        """Returns the statistic registered under a name.

        Args:
            name: Name of a registered statistic.

        Returns:
            An instance of the registered statistic.

        Raises:
            InputError: If no statistic is registered under `name`.
        """
        if name not in cls.members:
            logger.debug("refused the unknown statistic %r", name)
            raise errors.InputError(
                f"statistic must be one of {sorted(cls.members)}"
            )
        return cls.members[name]()

    def fingerprint(self) -> str:
        """SHA-256 of the source of the statistic's class.

        It identifies the code path that produced a p-value. It does not
        cover scipy or numpy, whose versions the run records separately.

        Returns:
            The hex digest of the class's source text, with Windows line
            endings normalised to Unix ones.
        """
        source = inspect.getsource(type(self)).replace("\r\n", "\n")
        return hashlib.sha256(source.encode("utf-8")).hexdigest()

    @abc.abstractmethod
    def calculate(
        self, x: numpy.ndarray, y: numpy.ndarray, direction: str = TWO_SIDED
    ) -> Outcome:
        """Runs the statistic.

        Args:
            x: Feature values.
            y: Target values or class codes.
            direction: The alternative.

        Returns:
            The outcome of the statistic on the given data.
        """


class Spearman(Statistic):
    """Spearman rank correlation, tested with the t approximation."""

    name = "spearman"

    @staticmethod
    def tail(t_value: float, freedom: int, direction: str) -> float:
        """Computes the p-value of a t statistic for an alternative.

        Args:
            t_value: The observed t statistic.
            freedom: Degrees of freedom of the t distribution.
            direction: `two-sided`, `greater` or `less`; any other value is
                treated as `less`.

        Returns:
            The tail probability: both tails for `two-sided`, the upper tail
            for `greater`, the lower tail otherwise.
        """
        if direction == TWO_SIDED:
            return float(2.0 * stats.t.sf(abs(t_value), freedom))
        if direction == GREATER:
            return float(stats.t.sf(t_value, freedom))
        return float(stats.t.cdf(t_value, freedom))

    def calculate(
        self, x: numpy.ndarray, y: numpy.ndarray, direction: str = TWO_SIDED
    ) -> Outcome:
        """Tests a Spearman rank correlation with the t approximation.

        Args:
            x: Feature values.
            y: Target values (class codes for a binary target).
            direction: `two-sided`, `greater` (rho > 0) or `less` (rho < 0).

        Returns:
            The outcome; ``statistic`` and ``effect`` are both rho. A pair
            with fewer than three complete rows or a constant variable is
            untestable (``p = 1``). When ``|rho| = 1`` the p-value is 0 for
            the tail that rho points to (both tails for `two-sided`) and 1
            for the other.

        Raises:
            InputError: On an unknown direction, or arrays that differ in
                shape or are not one-dimensional.
        """
        if direction not in DIRECTIONS:
            logger.debug("refused the direction %r", direction)
            raise errors.InputError(f"direction must be one of {DIRECTIONS}")
        pair = Pair.complete(x, y)
        xs, ys = pair.x, pair.y
        n = len(xs)
        if n < MIN_PAIRS:
            return Outcome.untestable(n, "fewer than three complete pairs")
        if numpy.ptp(xs) == 0.0 or numpy.ptp(ys) == 0.0:
            return Outcome.untestable(n, "a variable is constant")
        rx = stats.rankdata(xs)
        ry = stats.rankdata(ys)
        rho = float(numpy.corrcoef(rx, ry)[0, 1])
        rho = max(-1.0, min(1.0, rho))
        if abs(rho) >= 1.0:
            limit = {
                TWO_SIDED: 0.0,
                GREATER: 0.0 if rho > 0 else 1.0,
                LESS: 0.0 if rho < 0 else 1.0,
            }
            return Outcome(p=limit[direction], statistic=rho, effect=rho, n=n)
        t_value = rho * float(numpy.sqrt((n - 2) / (1.0 - rho * rho)))
        p = min(1.0, max(0.0, self.tail(t_value, n - 2, direction)))
        return Outcome(p=p, statistic=rho, effect=rho, n=n)


class Kruskal(Statistic):
    """Kruskal-Wallis H test of a feature across target classes."""

    name = "kruskal"

    def calculate(
        self, x: numpy.ndarray, y: numpy.ndarray, direction: str = TWO_SIDED
    ) -> Outcome:
        """Runs the Kruskal-Wallis H test of a feature across target classes.

        Args:
            x: Feature values.
            y: Class codes of the target.
            direction: Only `two-sided` exists for a test across classes.

        Returns:
            The outcome; ``statistic`` is H and ``effect`` is ``H / (n - 1)``.
            Fewer than two classes, fewer than three complete rows or a
            constant feature is untestable (``p = 1``).

        Raises:
            InputError: If `direction` is not `two-sided`, or `x` and `y`
                differ in shape or are not one-dimensional.
        """
        if direction != TWO_SIDED:
            logger.debug("refused the direction %r for kruskal", direction)
            raise errors.InputError(
                "kruskal supports only the two-sided alternative"
            )
        pair = Pair.complete(x, y)
        xs, ls = pair.x, pair.y
        n = len(xs)
        groups = [xs[ls == code] for code in numpy.unique(ls)]
        groups = [g for g in groups if len(g) > 0]
        if len(groups) < MIN_CLASSES or n < MIN_PAIRS:
            return Outcome.untestable(n, "fewer than two classes or three rows")
        if numpy.ptp(xs) == 0.0:
            return Outcome.untestable(n, "a variable is constant")
        result = stats.kruskal(*groups)
        h = float(result.statistic)
        return Outcome(
            p=float(result.pvalue), statistic=h, effect=h / (n - 1), n=n
        )
