"""Anytime-valid monitors: betting tests, confidence sequences, e-processes.

The fixed-sample rules in `monitor.py` and `champion.py` are applied again at
every batch, so their false-alarm and false-promotion rates grow with the
number of looks and nothing bounds them. The monitors here are nonnegative
supermartingales under their null, so by Ville's inequality
``P(sup_t K_t >= 1 / alpha) <= alpha`` over all time: checking at every batch
costs nothing in validity.

Construction (betting for bounded means, after Waudby-Smith and Ramdas,
arXiv:2010.09686, whose Sections 3 and 4, Theorems 1 to 3 and Proposition 2
were read in full on 2026-11-05). For observations ``x_t`` in ``[0, 1]`` and a
null "the mean is at most ``m0``" the capital

    K_t = prod_{i <= t} (1 + lambda_i * (x_i - m0)),  0 <= lambda_i < 1 / m0

has ``E[K_t | past] <= K_{t-1}`` whenever ``lambda_i`` is a function of the
past only, and stays positive (the paper's capital process, eq. 23, with a
``(-1/(1-m), 1/m)``-valued predictable sequence; Proposition 2 shows it is a
test martingale when the conditional mean is exactly ``m``). The mirror null
"the mean is at least ``m0``" uses ``1 - lambda_i * (x_i - m0)`` with
``lambda_i < 1 / (1 - m0)``. Ville's inequality for a test supermartingale is
quoted in the paper (stated right after Theorem 1):
``P(exists t: K_t >= 1/alpha) <= alpha``.

The bet size is ``lambda_t = sqrt(2 log(1 / alpha) / (s2_{t-1} * t * log(1 +
t)))`` with the running variance ``s2_t = (1/4 + sum (x_i - mu_i)^2) / (t +
1)`` and ``mu_i = (1/2 + sum_{j <= i} x_j) / (i + 1)``, capped at ``cap`` times
the positivity bound. What the paper supports and what it does not: that
formula for ``lambda`` is the paper's recommended plug-in for the
*empirical-Bernstein* confidence sequence (Theorem 2, eq. 15), where it has
``log(2 / alpha)`` for a two-sided interval and a cap ``c`` in ``(0, 1)``
(default 1/2 or 3/4); the hedged capital sequence (Theorem 3, caps ``c/m`` and
``c/(1-m)``) is valid for any predictable bet. Using the Theorem 2 plug-in as
the bet of a one-sided capital with ``log(1 / alpha)`` is this module's
adaptation, not a result of the paper: validity here rests only on the bet
being predictable and below the positivity bound. The paper's coverage
statement is for conditionally mean-``mu`` observations; the one-sided
supermartingale argument above covers a conditional mean at most ``m0``.

Unit of observation. Losses are bounded, not necessarily independent inside a
batch (cases of one group share a cause). The monitors therefore take one
number per batch (the batch mean, in ``[0, 1]``) as the observation, which is
valid whenever the batch means are conditionally mean-bounded given the past.
Per-case streams are supported by passing one value per call.

Filtration and horizon. Every monitor here is fed once per matured batch,
in the order the deployment ledger records the batches, and every start time
(a monitor opened at batch ``s``, a `Mixture` restart every ``stride``
observations after it) is fixed by the ledger before the batch it starts
with is seen. So all monitors are adapted to one global filtration
``F_t = sigma(ledger rows through batch t)``, the same filtration the
promotion decisions are taken in, and each monitor's capital is a
nonnegative supermartingale with respect to it; a decision taken at any
ledger stopping time therefore sees a valid e-value, which is what stopped
e-BH (Wang, Dandapanthula and Ramdas, cited in risk 4.2 of
plan/research/related_work.md) shows a local filtration cannot guarantee.
The error scope of a drift alarm is stated, not left implicit: each monitor
controls its own false-alarm probability, ``P(any false alarm of this
monitor, over all time) <= alpha``, which Ville's inequality gives for every
horizon, finite or not. No lifetime FDR or FWER over all drift
alarms of a deployment is claimed: Dandapanthula and Ramdas show that
perpetual multi-stream monitors with finite average run length have
worst-case FDR and FWER equal to one (risk 4.5 and critic note C.4 of the
same file), so a family-wise drift claim needs the number of monitors and
their horizon declared in advance. A `Mixture` (and a `Tripwire`) takes
such a horizon, the number of observations it may take; past it every
observation is refused with a logged warning and `exhausted` is True, so the
monitor's error statement covers exactly the declared stretch. The horizon
is stored with the monitor's state, and a state saved without one is
refused. A family-wise drift claim over ``k`` monitors with declared horizons
still needs their levels split (for example ``alpha / k`` each, by the union
bound); the governance loop declares the horizon (`Preregistration.horizon`)
but splits no level, so it makes no family-wise drift claim.

Promotion uses `Sequence`, an alpha-spending stream with its own declared
horizon, so the lifetime probability of any false promotion is at most its
``alpha`` and is not loosened by earlier promotions.

Not covered: observations that are not bounded, or whose conditional mean
drifts under the null (a null that is a composite of moving means).
"""

from collections.abc import Mapping
from fractions import Fraction
import logging
import math
from typing import Any

import numpy

from scmle.assurance.ledger import online_fdr
from scmle.contracts import errors
from scmle.contracts import qualification

logger = logging.getLogger(__name__)

GREATER = "greater"
LESS = "less"
DIRECTIONS = (GREATER, LESS)
DEFAULT_CAP = 0.5
GRID_POINTS = 199
MINIMUM_GRID_POINTS = 3  # fewer points cannot form a grid


def validate(value: Any, name: str) -> numpy.ndarray:
    """Checks that values are finite and lie in ``[0, 1]``.

    Args:
        value: A number or array of numbers.
        name: Name used in the error message.

    Returns:
        The values as a float array.

    Raises:
        ValueError: If a value is not finite or is outside ``[0, 1]``.
    """
    array = numpy.asarray(value, dtype=float)
    if (
        not numpy.all(numpy.isfinite(array))
        or numpy.any(array < 0)
        or numpy.any(array > 1)
    ):
        raise errors.InputError(f"{name} must be finite and within [0, 1]")
    return array


class Betting:
    """Anytime-valid test of one or many means by betting.

    With ``direction="greater"`` the null is "mean <= null_mean" and the test
    crosses when the mean is evidenced to be larger; with ``"less"`` the null
    is "mean >= null_mean". `null` may be an array (one test per entry,
    all fed the same observation), which is how the confidence sequence is
    built.
    """

    def __init__(
        self,
        null_mean: Any,
        direction: str,
        alpha: float,
        cap: float = DEFAULT_CAP,
    ) -> None:
        """Creates a test at level `alpha`.

        Args:
            null_mean: Mean under the null, strictly inside ``(0, 1)``.
            direction: `greater` or `less`.
            alpha: Level, in ``(0, 1)``.
            cap: Share of the positivity bound a bet may use, in ``(0, 1)``.

        Raises:
            ValueError: On an invalid argument.
        """
        if direction not in DIRECTIONS:
            raise errors.InputError(f"direction must be one of {DIRECTIONS}")
        if not 0.0 < alpha < 1.0:
            raise errors.InputError("alpha must be strictly between 0 and 1")
        if not 0.0 < cap < 1.0:
            raise errors.InputError("cap must be strictly between 0 and 1")
        mean = numpy.asarray(null_mean, dtype=float)
        if numpy.any(mean <= 0.0) or numpy.any(mean >= 1.0):
            raise errors.InputError(
                "null_mean must be strictly between 0 and 1"
            )
        self.null = mean
        self.direction = direction
        self.alpha = alpha
        self.cap = cap
        self.sign = 1.0 if direction == GREATER else -1.0
        room = mean if direction == GREATER else 1.0 - mean
        self.bound = cap / room
        self.count = 0
        self.total: Any = numpy.zeros(())
        self.deviation: Any = numpy.zeros(())
        self.capital = numpy.zeros_like(mean)
        self.peak = numpy.zeros_like(mean)

    @property
    def threshold(self) -> float:
        """The value ``log(1 / alpha)``, where the test crosses."""
        return math.log(1.0 / self.alpha)

    def bet(self) -> numpy.ndarray:
        """Computes the predictable bet size for the next observation.

        Returns:
            The bet, from the running variance of the observations so far and
            capped at the positivity bound; one value per null mean.
        """
        step = self.count + 1
        variance = (0.25 + self.deviation) / step
        raw = numpy.sqrt(
            2.0 * self.threshold / (variance * step * math.log(1.0 + step))
        )
        capped: numpy.ndarray = numpy.minimum(raw, self.bound)
        return capped

    def update(self, observation: Any) -> numpy.ndarray:
        """Feeds one observation in ``[0, 1]``.

        Args:
            observation: The observation. A value that is not finite or is
                outside ``[0, 1]`` raises `ValueError`.

        Returns:
            The log capital after the observation.
        """
        value = validate(observation, "observation")
        size = self.bet()
        factor = 1.0 + self.sign * size * (value - self.null)
        self.capital = self.capital + numpy.log(factor)
        self.peak = numpy.maximum(self.peak, self.capital)
        self.count += 1
        self.total = self.total + value
        previous = (0.5 + self.total) / (self.count + 1)
        self.deviation = self.deviation + (value - previous) ** 2
        return self.capital

    @property
    def crossed(self) -> Any:
        """Whether the capital reached ``1 / alpha`` now."""
        return self.capital >= self.threshold

    @property
    def surpassed(self) -> Any:
        """Whether the capital ever reached ``1 / alpha``."""
        return self.peak >= self.threshold

    @property
    def e_value(self) -> numpy.ndarray:
        """The capital now: an e-value for the null at any stopping time."""
        return numpy.asarray(numpy.exp(self.capital))

    def to_dict(self) -> dict[str, Any]:
        """Returns the JSON-ready state (scalar tests only).

        Returns:
            A dict with the settings, the observation count and sums, the log
            capital and its peak.

        Raises:
            ValueError: If the test has more than one null mean.
        """
        if self.null.ndim != 0:
            raise errors.InputError("only a single test can be serialized")
        return {
            "null_mean": float(self.null),
            "direction": self.direction,
            "alpha": self.alpha,
            "cap": self.cap,
            "count": self.count,
            "total": float(self.total),
            "deviation": float(self.deviation),
            "log_capital": float(self.capital),
            "peak": float(self.peak),
        }

    @classmethod
    def from_dict(cls, record: Mapping[str, Any]) -> "Betting":
        """Rebuilds a test from `to_dict`.

        Args:
            record: A dict produced by `to_dict`.

        Returns:
            The test, in the state that was saved.
        """
        test = cls(
            record["null_mean"],
            record["direction"],
            record["alpha"],
            record["cap"],
        )
        test.count = int(record["count"])
        test.total = numpy.asarray(float(record["total"]))
        test.deviation = numpy.asarray(float(record["deviation"]))
        test.capital = numpy.asarray(float(record["log_capital"]))
        test.peak = numpy.asarray(float(record["peak"]))
        return test


class Mixture:
    """A betting test restarted at fixed times and mixed over its starts.

    A single `Betting` multiplies capital from the first observation, so
    after a long quiet stretch the capital is far below one and a later change
    must first climb back; the delay of the alarm grows with the quiet time.
    This test runs one `Betting` from each of a fixed set of start times
    (the first observation and then every `stride` observations) and sums
    their capitals with weights ``w_j = 1 / ((j + 1) (j + 2))``, which add up
    to one. Each term is a nonnegative supermartingale under the null that
    equals its weight until its start, so the sum is one as well, and
    ``P(sup_t M_t >= 1 / alpha) <= alpha`` still holds at every stopping time.
    Only the newest `terms` starts are kept; dropping terms can only lower the
    sum, so the guarantee is unchanged (a little conservative). The price is
    the log of the weight of the start that matters, which grows only like
    ``2 log(t / stride)``, and a delay of up to `stride` observations before
    a restart that begins at a change.

    A declared `horizon` caps the observations: once `horizon` have been
    taken the test refuses more (logged, state unchanged), so a stopped
    monitor is visible as `exhausted` rather than silently quiet.
    """

    def __init__(
        self,
        null_mean: Any,
        direction: str,
        alpha: float,
        stride: int = 25,
        terms: int = 64,
        cap: float = DEFAULT_CAP,
        horizon: int | None = None,
    ) -> None:
        """Creates the test and starts its first term.

        `null`, `direction`, `alpha` and `cap` are validated by the
        `Betting` built for that term, which raises ValueError for a value
        outside the range given for it there.

        Args:
            null_mean: Mean under the null, strictly inside ``(0, 1)``.
            direction: `greater` or `less`.
            alpha: Level, in ``(0, 1)``.
            stride: Observations between starts.
            terms: Newest starts kept.
            cap: Share of the positivity bound a bet may use, in ``(0, 1)``.
            horizon: Declared number of observations, or None for no
                horizon.

        Raises:
            ValueError: If `stride` or `terms` is not positive, or
                `horizon` is not None or a positive integer.
        """
        if stride < 1 or terms < 1:
            raise errors.InputError("stride and terms must be positive")
        if horizon is not None:
            qualification.count(horizon, "horizon", minimum=1)
        self.null = numpy.asarray(null_mean, dtype=float)
        self.direction = direction
        self.alpha = alpha
        self.stride = stride
        self.terms = terms
        self.cap = cap
        self.horizon = horizon
        self.count = 0
        self.started = 0
        self.inner: list[Betting] = []
        self.weights: list[float] = []
        self.peak = numpy.zeros_like(self.null)
        self.capital = numpy.zeros_like(self.null)
        self.spawn()

    def spawn(self) -> None:
        """Adds a term that starts with the next observation.

        The oldest term is dropped when more than `terms` are kept.
        """
        self.inner.append(
            Betting(self.null, self.direction, self.alpha, self.cap)
        )
        self.weights.append(-math.log((self.started + 1) * (self.started + 2)))
        self.started += 1
        if len(self.inner) > self.terms:
            self.inner.pop(0)
            self.weights.pop(0)

    @property
    def threshold(self) -> float:
        """The value ``log(1 / alpha)``."""
        return math.log(1.0 / self.alpha)

    @property
    def exhausted(self) -> bool:
        """Whether the declared horizon of observations has been taken."""
        return self.horizon is not None and self.count >= self.horizon

    def update(self, observation: Any) -> numpy.ndarray:
        """Feeds one observation in ``[0, 1]``.

        A new term starts every `stride` observations. Past the declared
        horizon the observation is refused: a warning is logged and the
        state is left as it is.

        Args:
            observation: The observation.

        Returns:
            The log of the weighted sum of the terms' capitals.
        """
        if self.exhausted:
            logger.warning(
                "observation refused: the monitor took its declared horizon "
                "of %d observations",
                self.horizon,
            )
            return self.capital
        if self.count > 0 and self.count % self.stride == 0:
            self.spawn()
        for test in self.inner:
            test.update(observation)
        self.count += 1
        stacked = numpy.stack(
            [
                w + t.capital
                for w, t in zip(self.weights, self.inner, strict=True)
            ]
        )
        top = stacked.max(axis=0)
        self.capital = top + numpy.log(numpy.exp(stacked - top).sum(axis=0))
        self.peak = numpy.maximum(self.peak, self.capital)
        return self.capital

    @property
    def crossed(self) -> Any:
        """Whether the mixture reached ``1 / alpha`` now."""
        return self.capital >= self.threshold

    @property
    def surpassed(self) -> Any:
        """Whether the mixture ever reached ``1 / alpha``."""
        return self.peak >= self.threshold

    @property
    def e_value(self) -> numpy.ndarray:
        """The mixture now: an e-value at any stopping time."""
        return numpy.asarray(numpy.exp(self.capital))

    def to_dict(self) -> dict[str, Any]:
        """Returns the JSON-ready state (scalar tests only).

        Returns:
            A dict with the settings, counts, term weights, the terms' states,
            the log capital and its peak.

        Raises:
            ValueError: If the test has more than one null mean.
        """
        if self.null.ndim != 0:
            raise errors.InputError("only a single test can be serialized")
        return {
            "null_mean": float(self.null),
            "direction": self.direction,
            "alpha": self.alpha,
            "stride": self.stride,
            "terms": self.terms,
            "cap": self.cap,
            "horizon": self.horizon,
            "count": self.count,
            "started": self.started,
            "log_weights": list(self.weights),
            "inner": [t.to_dict() for t in self.inner],
            "log_capital": float(self.capital),
            "peak": float(self.peak),
        }

    @classmethod
    def from_dict(cls, record: Mapping[str, Any]) -> "Mixture":
        """Rebuilds a test from `to_dict`.

        Args:
            record: A dict produced by `to_dict`.

        Returns:
            The test, in the state that was saved.

        Raises:
            ValueError: If the state has no ``horizon``: it was saved by an
                older version, which is refused rather than read as having
                no horizon.
        """
        if "horizon" not in record:
            raise errors.InputError(
                "monitor state has no 'horizon'; states saved before the "
                "horizon was declared are refused"
            )
        test = cls(
            record["null_mean"],
            record["direction"],
            record["alpha"],
            record["stride"],
            record["terms"],
            record["cap"],
            record["horizon"],
        )
        test.count = int(record["count"])
        test.started = int(record["started"])
        test.weights = [float(w) for w in record["log_weights"]]
        test.inner = [Betting.from_dict(t) for t in record["inner"]]
        test.capital = numpy.asarray(float(record["log_capital"]))
        test.peak = numpy.asarray(float(record["peak"]))
        return test


class Confidence:
    """Time-uniform confidence sequence for a bounded mean, on a grid.

    Two one-sided betting tests per grid point, each at ``alpha / 2``; a grid
    point is out when either crosses. Limits are the running intersection, so
    they only tighten, and are rounded outward to the grid (so the interval is
    never narrower than the exact one on the grid).

    Attributes:
        alpha: Level of the sequence.
        grid: The grid of candidate means.
        upper: Tests of the null "mean at most the grid value".
        lower: Tests of the null "mean at least the grid value".
        alive: Grid points not yet excluded.
    """

    def __init__(self, alpha: float, points: int = GRID_POINTS) -> None:
        """Creates a sequence with `points` grid values in ``(0, 1)``.

        Args:
            alpha: Level of the sequence.
            points: Number of grid values.

        Raises:
            ValueError: If `points` is below 3.
        """
        if points < MINIMUM_GRID_POINTS:
            raise errors.InputError("points must be at least 3")
        self.alpha = alpha
        self.grid = (numpy.arange(points) + 1.0) / (points + 1.0)
        self.upper = Betting(self.grid, GREATER, alpha / 2.0)
        self.lower = Betting(self.grid, LESS, alpha / 2.0)
        self.alive = numpy.ones(points, dtype=bool)

    def update(self, observation: Any) -> tuple[float, float]:
        """Feeds one observation.

        Args:
            observation: The observation, in ``[0, 1]``.

        Returns:
            The interval ``(low, high)``.
        """
        self.upper.update(observation)
        self.lower.update(observation)
        self.alive &= ~(self.upper.crossed | self.lower.crossed)
        return self.interval

    @property
    def interval(self) -> tuple[float, float]:
        """The current limits, rounded outward to the grid, within [0, 1].

        ``(1.0, 0.0)`` means every grid point has been excluded.
        """
        if not self.alive.any():
            return (1.0, 0.0)
        where = numpy.flatnonzero(self.alive)
        step = 1.0 / (len(self.grid) + 1.0)
        low = max(0.0, float(self.grid[where[0]]) - step)
        high = min(1.0, float(self.grid[where[-1]]) + step)
        return (low, high)


class Tripwire:
    """Alarm when the mean loss is evidenced to exceed ``r_ref + delta``.

    Observations are mean losses in ``[0, scale]`` (``scale`` is the
    charter-declared bound, or ``1 / epsilon`` for propensity-weighted losses)
    and are divided by `scale` before betting.

    Attributes:
        scale: Upper bound of an observation.
        test: The mixture test that decides the alarm.
    """

    def __init__(
        self,
        reference_risk: float,
        tolerance: float,
        alpha: float,
        scale: float = 1.0,
        horizon: int | None = None,
    ) -> None:
        """Creates the alarm.

        Args:
            reference_risk: Reference risk of the bundle, in loss units.
            tolerance: Charter tolerance `Delta`, in loss units.
            alpha: Level `alpha_alarm`: ``P(any false alarm, all time) <=
                alpha`` if the batch means have conditional mean at most
                `reference_risk + tolerance`.
            scale: Upper bound of an observation.
            horizon: Declared number of batches the alarm may take, or None;
                see `Mixture`.

        Raises:
            ValueError: If the null risk is not inside ``(0, scale)``.
        """
        null = (reference_risk + tolerance) / scale
        if not 0.0 < null < 1.0:
            raise errors.InputError(
                "reference_risk + tolerance must be in (0, scale)"
            )
        self.scale = scale
        self.test = Mixture(null, GREATER, alpha, horizon=horizon)

    def to_dict(self) -> dict[str, Any]:
        """Returns the JSON-ready state.

        Returns:
            A dict with the scale and the test's state.
        """
        return {"scale": self.scale, "test": self.test.to_dict()}

    @classmethod
    def from_dict(cls, record: Mapping[str, Any]) -> "Tripwire":
        """Rebuilds an alarm from `to_dict`.

        Args:
            record: A dict produced by `to_dict`.

        Returns:
            The alarm, in the state that was saved.

        Raises:
            ValueError: If the test's state has no ``horizon`` (see
                `Mixture.from_dict`).
        """
        state = record["test"]
        test = Mixture.from_dict(state)
        alarm = cls(
            state["null_mean"] * record["scale"],
            0.0,
            state["alpha"],
            record["scale"],
            test.horizon,
        )
        alarm.test = test
        return alarm

    def update(self, mean_loss: float) -> bool:
        """Feeds the mean loss of one matured batch.

        Args:
            mean_loss: Mean loss of the batch, in loss units; it is divided by
                the scale and clipped to ``[0, 1]``.

        Returns:
            True when the alarm is raised (capital at or above ``1 / alpha``).
        """
        self.test.update(min(max(mean_loss / self.scale, 0.0), 1.0))
        return bool(self.test.crossed)


class Comparison:
    """E-process on paired loss differences, for promotion and rollback.

    The first argument of `update` is the model in service, the second the one
    it is compared with, and the difference is first minus second (loss of the
    serving model above the other's). For promotion the serving model is the
    champion and the null is "the challenger is not better by at least
    `margin`". For rollback (the reverse process) the serving model is the new
    champion, the other is the previous one, and the null is "the new champion
    is not worse by more than `margin`", which is the same bet on ``(difference
    / scale + 1) / 2`` with the roles read that way.

    With propensity-weighted losses a batch difference lies in ``[-scale,
    scale]`` where ``scale = bound / epsilon``; pass it as `scale` and feed
    `ingest`.

    Attributes:
        margin: The margin of the null, in loss units.
        scale: Largest absolute batch difference.
        test: The mixture test that carries the process.
    """

    def __init__(self, margin: float, alpha: float, scale: float = 1.0) -> None:
        """Creates the process; `alpha` is the level of one proposal.

        Args:
            margin: Margin of the null, strictly within ``(-scale, scale)``.
            alpha: Level of one proposal.
            scale: Largest absolute batch difference.

        Raises:
            ValueError: If `scale` is not positive or `margin` is not strictly
                within ``(-scale, scale)``.
        """
        if scale <= 0.0 or not -scale < margin < scale:
            raise errors.InputError(
                "margin must lie strictly within (-scale, scale)"
            )
        self.margin = margin
        self.scale = scale
        self.test = Mixture((margin / scale + 1.0) / 2.0, GREATER, alpha)

    def update(self, champion_loss: Any, other_loss: Any) -> bool:
        """Feeds the mean paired losses of one matured batch.

        Args:
            champion_loss: Per-case losses of the model in service (for
                rollback: the new champion), in ``[0, 1]``.
            other_loss: Per-case losses of the challenger (for rollback: the
                previous champion), on the same cases.

        Returns:
            Whether the process is at or above ``1 / alpha``.

        Raises:
            ValueError: On mismatched or out-of-range losses.
        """
        first = validate(champion_loss, "champion_loss")
        second = validate(other_loss, "other_loss")
        if first.shape != second.shape or first.size == 0:
            raise errors.InputError(
                "paired losses must be non-empty and aligned"
            )
        return self.ingest(float(numpy.mean(first - second)))

    def ingest(self, gap: float) -> bool:
        """Feeds a batch's mean loss difference, in loss units.

        Args:
            gap: Mean of first minus second, within ``[-scale, scale]``.

        Returns:
            Whether the process is at or above ``1 / alpha``.

        Raises:
            ValueError: If `gap` is not finite or lies outside ``[-scale,
                scale]``.
        """
        if not numpy.isfinite(gap) or abs(gap) > self.scale + 1e-12:
            raise errors.InputError(
                "gap must be finite and within [-scale, scale]"
            )
        unit = min(max((gap / self.scale + 1.0) / 2.0, 0.0), 1.0)
        self.test.update(unit)
        return bool(self.test.crossed)

    @property
    def e_value(self) -> float:
        """The process value now, an e-value at any stopping time."""
        return float(self.test.e_value)

    @property
    def crossed(self) -> bool:
        """Whether the process is at or above ``1 / alpha``."""
        return bool(self.test.crossed)

    def to_dict(self) -> dict[str, Any]:
        """Returns the JSON-ready state.

        Returns:
            A dict with the margin, the scale and the test's state.
        """
        return {
            "margin": self.margin,
            "scale": self.scale,
            "test": self.test.to_dict(),
        }

    @classmethod
    def from_dict(cls, record: Mapping[str, Any]) -> "Comparison":
        """Rebuilds a process from `to_dict`.

        Args:
            record: A dict produced by `to_dict`.

        Returns:
            The process, in the state that was saved.
        """
        state = record["test"]
        process = cls(record["margin"], state["alpha"], record["scale"])
        process.test = Mixture.from_dict(state)
        return process


class Sequence:
    """Alpha-spending across challengers, decided in registration order.

    Challenger ``j`` gets the level ``alpha * gamma_j``, fixed before it is
    scored and independent of every earlier decision, and is promoted when
    its final e-value is at least ``1 / (alpha gamma_j)``. By Markov's
    inequality and the union bound the probability of any false promotion
    over the stream's lifetime is at most ``alpha`` under arbitrary
    dependence, provided every challenger that is no better has an e-value
    with ``E[e] <= 1``. Unlike e-LOND, a promotion never raises a later
    level, so true promotions cannot loosen the family-wise guarantee
    (risk 4.1 of plan/research/related_work.md). ``gamma`` is derived from the
    declared horizon (``gamma_j = 1 / H``; see `online_fdr.Discount`); a
    challenger past it is refused with a logged "budget exhausted". A
    challenger is registered before it is scored and decisions are taken in
    registration order, so the order never depends on the evidence.

    Attributes:
        config: The online rule configuration (`alpha-spending`).
        rule: The alpha-spending rule.
        state: The rule's current state.
        names: Registered challengers, in registration order.
        decisions: The step taken for each decided challenger.
    """

    def __init__(
        self, alpha: Fraction | float | str, horizon: int | None = None
    ) -> None:
        """Creates the sequence at family-wise level `alpha`.

        Args:
            alpha: The probability of any false promotion.
            horizon: Declared number of challengers, or None for the
                open-ended ``gamma_j = 1 / (j (j + 1))``.
        """
        config = online_fdr.Settings(
            rule=online_fdr.SPENDING,
            alpha=Fraction(alpha).limit_denominator(),
            horizon=horizon,
        )
        self.config = config
        self.rule = config.build()
        self.state = self.rule.initial()
        self.names: list[str] = []
        self.decisions: dict[str, online_fdr.Step] = {}

    def register(self, name: str) -> int:
        """Registers a challenger before it is scored.

        Args:
            name: Name of the challenger.

        Returns:
            Its index in the registration order, from 1.

        Raises:
            ValueError: If the challenger is already registered.
        """
        if name in self.names:
            raise errors.InputError(
                f"challenger {name!r} is already registered"
            )
        self.names.append(name)
        return len(self.names)

    def decide(self, name: str, e_value: float) -> online_fdr.Step:
        """Decides the next undecided challenger with its final e-value.

        Args:
            name: Name of the challenger.
            e_value: Its final e-value.

        Returns:
            The rule's step, which carries the decision; a challenger past
            the horizon is marked `exhausted` and the refusal is logged.

        Raises:
            ValueError: If `name` is unregistered, decided, or not next.
        """
        if name not in self.names:
            raise errors.InputError(f"challenger {name!r} was not registered")
        if name in self.decisions:
            raise errors.InputError(f"challenger {name!r} is already decided")
        pending = [n for n in self.names if n not in self.decisions]
        if pending[0] != name:
            raise errors.InputError(
                f"decisions follow registration order; {pending[0]!r} is next"
            )
        step = self.rule.step(self.state, online_fdr.Evidence(e=e_value))
        self.state = step.state
        self.decisions[name] = step
        if step.exhausted:
            logger.warning(
                "challenger %r refused: the promotion budget is exhausted",
                name,
            )
        return step

    @property
    def wealth(self) -> Fraction:
        """The promotion level not yet assigned to a challenger."""
        return self.rule.remaining(self.state)
