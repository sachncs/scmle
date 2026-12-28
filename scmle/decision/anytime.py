"""Anytime-valid evidence for a bounded mean.

For a stream `z_1, z_2, ...` with values in `[low, high]` and conditional mean
`m`, rescale to `u = (z - low) / (high - low)` in `[0, 1]` and let `m0` be the
rescaled null. To reject `H_0: m <= m0` bet on the mean being larger: for a
`lam` in `(0, 1 / m0)` the wealth

    K_t(lam) = prod_{i <= t} (1 + lam (u_i - m0))

is a nonnegative martingale under `H_0` with `K_0 = 1` (each factor is
positive and has conditional mean at most one). A convex combination of such
martingales is again a nonnegative supermartingale, so the equal-weight
mixture over a fixed grid of `lam` values,

    E_t = mean_k K_t(lam_k),

is an e-process, and by Ville's inequality `P(sup_t E_t >= 1 / alpha) <=
alpha` under `H_0` for every stopping rule, including peeking after every
unit. The grid is fixed in advance and does not depend on the data, so the
guarantee needs no appeal to a result about plug-in betting. The idea of
testing a bounded mean by betting is the one in Waudby-Smith and Ramdas
(2024, arXiv:2010.09686); the mixture over a fixed grid below is the
construction used here and its error rate is measured by the certificates,
not taken from that paper. The
price of fixing the grid is that the e-process is slower than the best single
`lam` for the true effect; the price against a fixed-horizon test is
measured.

To reject `H_0: m >= m0` the stream is reflected (`u -> 1 - u`).

For a randomized experiment with challenger probability `q` and outcome `y`
in `[0, 1]`, the pseudo-outcome

    z_i = a_i y_i / q - (1 - a_i) y_i / (1 - q)

has mean equal to the mean difference and lies in `[-1/(1 - q), 1/q]`. It is
bounded because the assignment probability is known, and its mean is the
effect because assignment is randomized.

The raw pseudo-outcome carries the level of `y` in its variance, which makes
the e-process slow for a metric whose mean is far from zero. Subtracting any
centre `c_i` that is fixed before unit `i`'s outcome (for example the running
mean of earlier outcomes) leaves the mean unchanged, because
`E[a c / q - (1 - a) c / (1 - q)] = c - c = 0` when `a` is Bernoulli(`q`)
independent of the past, and with `y` and `c` in `[0, 1]` the centred value
lies in `[-M, M]`, `M = max(1/q, 1/(1 - q))`. `design.Allocation.centers` and
`Stream.deviations` implement it; the uncentred pair stays for comparison.

`Upper` rejects `mean <= null` and `Lower` rejects `mean >= null`; the two
differ only in their `Direction`, which says how to reflect the unit interval
and which end of a bound to search from. The betting monitors of
`scmle.monitoring.sequential_tests` take the same `Direction`.
"""

import dataclasses
import logging
import math
from typing import Any
from typing import ClassVar
from typing import Self
from typing import TypeVar

import numpy
from numpy.typing import ArrayLike
from numpy.typing import NDArray
from scipy import special

from scmle.assurance.ledger import online_fdr
from scmle.contracts import errors
from scmle.contracts import qualification

logger = logging.getLogger(__name__)

GRID_SIZE = 14
GRID_TOP = 0.9
MAX_LOG = 700.0

Unit = TypeVar("Unit", float, NDArray[numpy.float64])


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Mixture:
    """The fixed grid of bets and the mixture e-process it defines.

    Attributes:
        null: The rescaled null, strictly between 0 and 1.
        size: Number of bet sizes; at least 1.
    """

    null: float
    size: int = GRID_SIZE

    def bets(self) -> NDArray[numpy.float64]:
        """Builds the fixed bet sizes `GRID_TOP / null * 2 ** -k`, `k < size`.

        Returns:
            The bet sizes, largest first.

        Raises:
            ValueError: If `null` is not strictly between 0 and 1. A `size`
                below 1 is rejected with a `ValueError` by
                `qualification.Field.count`.
        """
        if not 0.0 < self.null < 1.0:
            raise errors.InputError(
                "null_unit must be strictly between 0 and 1"
            )
        qualification.Field(name="size").count(self.size, minimum=1)
        grid: NDArray[numpy.float64] = (
            GRID_TOP / self.null
        ) * 0.5 ** numpy.arange(self.size, dtype=float)
        return grid

    def grow(self, unit: NDArray[numpy.float64]) -> NDArray[numpy.float64]:
        """Computes the log of the mixture e-process after every observation.

        Args:
            unit: Rescaled observations, shape `(T,)` or `(R, T)`; larger
                values are evidence against the null.

        Returns:
            An array of the same shape as `unit`. A `null` outside `(0, 1)` or
            a `size` below 1 is rejected by `bets` with a `ValueError`.

        Raises:
            ScmleError: If the bet grid is empty, which `bets` already
                prevents.
        """
        grid = self.bets()
        centred = unit - self.null
        total: NDArray[numpy.float64] | None = None
        for lam in grid:
            path = numpy.cumsum(numpy.log1p(lam * centred), axis=-1)
            total = path if total is None else numpy.logaddexp(total, path)
        if total is None:
            logger.error("the bet grid is empty")
            raise errors.ScmleError("the bet grid is empty")
        result: NDArray[numpy.float64] = total - math.log(len(grid))
        return result


class Direction:
    """The side of a null a one-sided test bets on, registered by name.

    `Greater` tests `H_0: mean <= null` and takes larger values as evidence;
    `Less` tests `H_0: mean >= null` and reflects the unit interval. The
    name is what a saved monitor stores.

    Attributes:
        kinds: Each registered direction's name mapped to its one instance.
        name: The stored name, `greater` or `less`.
        sign: The sign a bet on a deviation from the null takes.
    """

    kinds: ClassVar[dict[str, "Direction"]] = {}
    name: ClassVar[str]
    sign: ClassVar[float]

    def __init_subclass__(cls, name: str, **rest: Any) -> None:
        """Registers the one instance of a direction under its name.

        Args:
            name: The stored name.
            **rest: Passed on to `object.__init_subclass__`.
        """
        super().__init_subclass__(**rest)
        cls.name = name
        Direction.kinds[name] = cls()

    def __str__(self) -> str:
        """The stored name."""
        return self.name

    @classmethod
    def of(cls, value: "str | Direction") -> "Direction":
        """The direction a name, or a direction, stands for.

        Args:
            value: A registered name, or a direction.

        Returns:
            The registered direction.

        Raises:
            InputError: If the name is not registered.
        """
        found = cls.kinds.get(str(value))
        if found is None:
            logger.debug("direction refused: %s", value)
            raise errors.InputError(
                f"direction must be one of {tuple(cls.kinds)}"
            )
        return found

    def reflect(self, unit: Unit) -> Unit:
        """Orients a position on the unit interval so larger is evidence.

        Args:
            unit: A position, or positions, in `[0, 1]`.

        Returns:
            The position unchanged.
        """
        return unit

    def order(self, low: float, high: float) -> tuple[float, float]:
        """Orders the ends of a bound search, the conservative end first.

        Args:
            low: The lower end.
            high: The upper end.

        Returns:
            `(low, high)`: the search starts from the lower end.
        """
        return low, high


class Greater(Direction, name="greater"):
    """Tests `H_0: mean <= null`; larger values are evidence."""

    sign = 1.0


class Less(Direction, name="less"):
    """Tests `H_0: mean >= null`; the unit interval is reflected."""

    sign = -1.0

    def reflect(self, unit: Unit) -> Unit:
        """Reflects the position.

        Args:
            unit: A position, or positions, in `[0, 1]`.

        Returns:
            `1 - unit`.
        """
        return 1.0 - unit

    def order(self, low: float, high: float) -> tuple[float, float]:
        """Starts a bound search from the upper end.

        Args:
            low: The lower end.
            high: The upper end.

        Returns:
            `(high, low)`.
        """
        return high, low


GREATER = Direction.of("greater")
LESS = Direction.of("less")


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Stream:
    """A bounded stream and the null it is tested against.

    Attributes:
        direction: The side of the null the stream is tested on.
        low: Smallest value the stream can take.
        high: Largest value it can take.
        null: The null mean, strictly inside `(low, high)`.
    """

    direction: ClassVar[Direction]
    low: float
    high: float
    null: float

    def __post_init__(self) -> None:
        """Validates the stream.

        Raises:
            ValueError: If `low` is not below `high` or `null` does not lie
                strictly inside `(low, high)`. A bound or null that is not a
                finite number is rejected with a `ValueError` by
                `qualification.Field.finite`.
        """
        low = qualification.Field(name="low").finite(self.low)
        high = qualification.Field(name="high").finite(self.high)
        null = qualification.Field(name="null").finite(self.null)
        if not low < high:
            raise errors.InputError("low must be below high")
        if not low < null < high:
            raise errors.InputError("null must lie strictly inside (low, high)")

    @classmethod
    def deviations(cls, probability: float, null: float) -> Self:
        """Builds the stream of centred pseudo-outcomes, bounded in `[-M, M]`.

        Args:
            probability: The recorded probability `q` of the challenger,
                expected strictly between 0 and 1 (not validated here; a
                Python float of exactly 0 or 1 raises `ZeroDivisionError`).
            null: The null mean of the centred difference; a `null` outside
                `(-M, M)` is rejected with a `ValueError`.

        Returns:
            The stream on `[-M, M]` with `M = max(1/q, 1/(1 - q))`.
        """
        q = probability
        bound = max(1.0 / q, 1.0 / (1.0 - q))
        return cls(low=-bound, high=bound, null=null)

    @classmethod
    def contrasts(cls, probability: float, null: float) -> Self:
        """Builds the stream of pseudo-outcomes for a `[0, 1]` metric.

        Args:
            probability: The recorded probability `q` of the challenger,
                strictly between 0 and 1.
            null: The null mean difference.

        Returns:
            The stream on `[-1/(1 - q), 1/q]`.

        Raises:
            ValueError: If `probability` is not strictly between 0 and 1.
        """
        q = probability
        if not 0.0 < q < 1.0:
            raise errors.InputError(
                "assignment_prob must be strictly between 0 and 1"
            )
        return cls(low=-1.0 / (1.0 - q), high=1.0 / q, null=null)

    @classmethod
    def clamped(cls, bound: float, null: float = 0.0) -> Self:
        """Builds the stream of paired differences bounded in `[-bound, bound]`.

        Args:
            bound: Largest absolute difference; positive.
            null: The null mean difference.

        Returns:
            The stream on `[-bound, bound]`.

        Raises:
            ValueError: If `bound` is not positive. A `bound` that is not a
                finite number is rejected with a `ValueError` by
                `qualification.Field.finite`.
        """
        b = qualification.Field(name="bound").finite(bound)
        if b <= 0:
            raise errors.InputError("bound must be positive")
        return cls(low=-b, high=b, null=null)

    @staticmethod
    def fractional(level: float) -> float:
        """Validates a level that must lie strictly between 0 and 1.

        Args:
            level: The candidate level.

        Returns:
            `level` as a float.

        Raises:
            ValueError: If `level` is not strictly between 0 and 1. A `level`
                that is not a finite number is rejected with a `ValueError`
                by `qualification.Field.finite`.
        """
        value = qualification.Field(name="level").finite(level)
        if not 0.0 < value < 1.0:
            raise errors.InputError("level must be strictly between 0 and 1")
        return value

    def orient(self) -> float:
        """Returns the null in the orientation where larger values are evidence.

        Returns:
            The null as a position in `(0, 1)` after rescaling to the unit
            interval, reflected for a `Lower` stream.
        """
        return self.direction.reflect(
            (self.null - self.low) / (self.high - self.low)
        )

    def rescale(self, values: ArrayLike) -> NDArray[numpy.float64]:
        """Rescales values so that larger values are evidence.

        Args:
            values: Observations of the stream, one-dimensional.

        Returns:
            The values rescaled to `[0, 1]` and reflected for a `Lower`
            stream. Values outside `[low, high]` by no more than 1e-9 of the
            range `high - low` are clipped.

        Raises:
            ValueError: If `values` is not one-dimensional, is not finite,
                or has a value outside `[low, high]` beyond the tolerance.
        """
        array = numpy.asarray(values, dtype=float)
        if array.ndim != 1:
            raise errors.InputError("values must be one-dimensional")
        if not numpy.isfinite(array).all():
            raise errors.InputError("values must be finite")
        tolerance = 1e-9 * (self.high - self.low)
        if (array < self.low - tolerance).any() or (
            array > self.high + tolerance
        ).any():
            raise errors.InputError("a value lies outside [low, high]")
        unit = numpy.clip((array - self.low) / (self.high - self.low), 0.0, 1.0)
        return self.direction.reflect(unit)

    def mixture(self, size: int = GRID_SIZE) -> Mixture:
        """Returns the bet mixture at this stream's rescaled null.

        Args:
            size: Number of bet sizes in the mixture.

        Returns:
            The mixture; its bets are validated when first built.
        """
        return Mixture(null=self.orient(), size=size)

    def accumulate(
        self, values: ArrayLike, size: int = GRID_SIZE
    ) -> NDArray[numpy.float64]:
        """Computes log e-process paths for raw values, `(T,)` or `(R, T)`.

        Args:
            values: Raw observations of the stream; `rescale` is applied to
                the flattened values, so they must lie in the stream's range.
            size: Number of bet sizes in the mixture.

        Returns:
            The log e-value after each observation, same shape as `values`.
            Values that are not finite or lie outside the stream's range are
            refused with a `ValueError` by `rescale`.
        """
        array = numpy.asarray(values, dtype=float)
        flat = self.rescale(array.reshape(-1)).reshape(array.shape)
        return self.mixture(size).grow(flat)

    def exceeds(
        self,
        values: NDArray[numpy.float64],
        null: float,
        target: float,
        size: int,
    ) -> bool:
        """Whether the e-process at `null` ends at or above `target`.

        Args:
            values: Observations of the stream in its range.
            null: The null mean to test, inside the range.
            target: The log e-value to reach.
            size: Number of bet sizes in the mixture.

        Returns:
            False for empty `values`; otherwise whether the last log e-value
            of the stream moved to `null` is at least `target`.
        """
        moved = dataclasses.replace(self, null=null)
        if values.size == 0:
            return False
        return float(moved.accumulate(values, size)[-1]) >= target

    def bound(
        self,
        values: ArrayLike,
        alpha: float,
        size: int = GRID_SIZE,
        steps: int = 40,
    ) -> float:
        """Computes a time-uniform one-sided bound on the mean.

        For an `Upper` stream this is a lower bound `L_t` with
        `P(exists t: mean < L_t) <= alpha`; for a `Lower` stream an upper
        bound. It is the boundary null at which the e-process at time `t`
        equals `1 / alpha`, found by bisection (the e-value is monotone in
        the null). The stream's own null is ignored.

        Args:
            values: Observations of the stream in its range; may be empty.
            alpha: Error level, strictly between 0 and 1.
            size: Number of bet sizes in the mixture.
            steps: Bisection steps.

        Returns:
            The bound. When the e-process never reaches `1 / alpha`, even for
            a null at the edge of the range (and for empty `values`), the
            edge itself: `low` for `Upper`, `high` for `Lower`. The edge is
            tested at 1e-9 of the range inside it. Otherwise the bisection
            returns its conservative end. An `alpha` outside `(0, 1)` is
            refused by `fractional` and values that are not finite or lie
            outside the stream's range by `rescale`, both with a
            `ValueError`.
        """
        level = self.fractional(alpha)
        array = numpy.asarray(values, dtype=float)
        target = -math.log(level)
        eps = 1e-9 * (self.high - self.low)
        near, far = self.direction.order(self.low + eps, self.high - eps)
        if not self.exceeds(array, near, target, size):
            return self.direction.order(self.low, self.high)[0]
        remaining = steps
        while remaining > 0:
            remaining -= 1
            mid = 0.5 * (near + far)
            if self.exceeds(array, mid, target, size):
                near = mid
            else:
                far = mid
        return near


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Upper(Stream):
    """A stream tested against `H_0: mean <= null`; larger is evidence."""

    direction: ClassVar[Direction] = GREATER


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Lower(Stream):
    """A stream tested against `H_0: mean >= null`; it is reflected."""

    direction: ClassVar[Direction] = LESS


@dataclasses.dataclass(slots=True, kw_only=True)
class Martingale:
    """A running mixture e-process.

    Attributes:
        stream: The bounded stream and its null.
        size: Number of bet sizes in the mixture.
        count: Observations so far.
        growth: Log of the current e-value.
        peak: Largest log e-value so far, including the starting value 0 (an
            e-value of one) before any observation.
        totals: Log wealth of each bet size.
        path: Log e-value after each observation of the last batch.
    """

    stream: Stream
    size: int = GRID_SIZE
    count: int = 0
    growth: float = 0.0
    peak: float = 0.0
    totals: NDArray[numpy.float64] | None = None
    path: NDArray[numpy.float64] = dataclasses.field(
        default_factory=lambda: numpy.zeros(0)
    )

    def __post_init__(self) -> None:
        """Starts every bet at wealth one.

        When no totals were supplied, the log wealth of each bet size is set
        to zero. A `size` below 1 is refused with a `ValueError` by
        `Mixture.bets`.
        """
        grid = self.stream.mixture(self.size).bets()
        if self.totals is None:
            self.totals = numpy.zeros(len(grid))

    def update(self, values: ArrayLike) -> float:
        """Adds observations in order and returns the current log e-value.

        The running maximum is taken at every single observation, so peeking
        after each unit is covered even when values arrive in batches.

        Args:
            values: New observations of the stream, one-dimensional and in
                the stream's range.

        Returns:
            The log e-value after the last observation, or the unchanged
            current value if `values` is empty.

        Raises:
            ScmleError: If the bet totals are not initialised. Values that
                are not one-dimensional, not finite or outside the stream's
                range are refused with a `ValueError` by `Stream.rescale`.
        """
        unit = self.stream.rescale(values)
        self.path = numpy.zeros(0)
        if unit.size == 0:
            return self.growth
        null = self.stream.orient()
        grid = self.stream.mixture(self.size).bets()
        if self.totals is None:
            logger.error("bet totals are not initialised")
            raise errors.ScmleError("bet totals are not initialised")
        steps = numpy.log1p(numpy.outer(unit - null, grid))
        paths = self.totals + numpy.cumsum(steps, axis=0)
        mixed = special.logsumexp(paths, axis=1) - math.log(len(grid))  # pyright: ignore[reportOperatorIssue]  # scipy stubs allow a (value, sign) tuple without return_sign
        self.totals = paths[-1].copy()
        self.path = mixed
        self.count += int(unit.size)
        self.growth = float(mixed[-1])
        self.peak = max(self.peak, float(mixed.max()))
        return self.growth

    def crossed(self, level: float) -> bool:
        """Checks whether the current e-value is at least `1 / level`.

        Args:
            level: Level of the test, strictly between 0 and 1.

        Returns:
            True if the current e-value has reached `1 / level`.
        """
        return self.growth >= -math.log(Stream.fractional(level))

    def surpassed(self, level: float) -> bool:
        """Checks whether the e-value was at least `1 / level` at any point.

        Args:
            level: Level of the test, strictly between 0 and 1.

        Returns:
            True if the e-value reached `1 / level` at some observation or at
            the start (the starting value of one never does for a level
            below 1).
        """
        return self.peak >= -math.log(Stream.fractional(level))

    def evidence(self) -> online_fdr.Evidence:
        """Returns the current e-value as ledger evidence.

        An e-process evaluated at a stopping time is an e-value, so the
        value may enter an online FDR rule once the experiment has stopped.

        Returns:
            The e-value (capped at `exp(MAX_LOG)`) as ledger evidence.
        """
        return online_fdr.Evidence(e=math.exp(min(self.growth, MAX_LOG)))
