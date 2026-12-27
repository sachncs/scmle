"""Training helpers that need no PyTorch: schedules, batch sizing, health.

Keeping them free of torch lets them be tested, and reasoned about, without
the worker process.
"""

import abc
import dataclasses
import logging
import math
from typing import Any
from typing import ClassVar

import numpy

from scmle.contracts import errors

logger = logging.getLogger(__name__)

AUTO = "auto"
MIN_BATCH = 32
MAX_BATCH = 512
ROWS_PER_BATCH = 32
EXPLODE_FACTOR = 100.0
EXPLODE_FLOOR = 1e3
VANISH_NORM = 1e-7
STALL_IMPROVEMENT = 0.01
MIN_EPOCHS_FOR_TREND = 3


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Batching:
    """A batch-size setting: a positive integer or `auto`.

    Attributes:
        setting: A positive integer or `auto`.
    """

    setting: int | str

    def size(self, rows: int) -> int:
        """Turns the setting into a number of rows per step.

        `auto` aims for roughly `rows / 32` steps per epoch rounded to a power
        of two, between 32 and 512: small data gets small batches (more
        updates), large data gets large ones (better hardware use).

        Args:
            rows: Number of training rows.

        Returns:
            Rows per optimisation step, never more than `rows`.

        Raises:
            InputError: For any setting other than a positive integer or
                `auto`.
        """
        if self.setting == AUTO:
            target = max(rows / ROWS_PER_BATCH, 1.0)
            size = 2 ** round(math.log2(target))
            return int(min(max(size, MIN_BATCH), MAX_BATCH, max(rows, 1)))
        if isinstance(self.setting, int) and self.setting > 0:
            return min(self.setting, max(rows, 1))
        logger.debug(
            "refused batch size setting of type %s", type(self.setting).__name__
        )
        raise errors.InputError(
            f"batch size must be a positive integer or 'auto': {self.setting!r}"
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Schedule(abc.ABC):
    """A learning-rate schedule: a linear warm-up, then a kind of decay.

    Each subclass names its `kind` and registers itself, so `pick` finds it
    by that name.

    Attributes:
        base: Peak learning rate.
        warmup: Steps over which the rate rises linearly from zero.
        total: Steps in the whole run.
    """

    kinds: ClassVar[dict[str, type["Schedule"]]] = {}
    kind: ClassVar[str] = ""

    base: float
    warmup: int
    total: int

    def __init_subclass__(cls, **options: Any) -> None:
        """Registers a concrete schedule under its `kind`.

        Args:
            **options: Class keyword arguments; none are accepted.
        """
        if cls.kind:
            Schedule.kinds[cls.kind] = cls

    @classmethod
    def pick(
        cls, *, kind: str, base: float, warmup: int, total: int
    ) -> "Schedule":
        """Builds the schedule registered under `kind`.

        Args:
            kind: `constant` or `cosine` (decay to zero after the warm-up).
            base: Peak learning rate.
            warmup: Steps over which the rate rises linearly from zero.
            total: Steps in the whole run.

        Returns:
            The schedule.

        Raises:
            InputError: For an unknown schedule.
        """
        found = cls.kinds.get(kind)
        if found is None:
            logger.debug("refused an unknown learning-rate schedule")
            raise errors.InputError(f"unknown learning-rate schedule '{kind}'")
        return found(base=base, warmup=warmup, total=total)

    def rate(self, step: int) -> float:
        """Learning rate for an optimisation step.

        Args:
            step: Zero-based step index.

        Returns:
            The learning rate.
        """
        if self.warmup and step < self.warmup:
            return self.base * (step + 1) / self.warmup
        return self.decay(step)

    @abc.abstractmethod
    def decay(self, step: int) -> float:
        """Learning rate for a step after the warm-up.

        Args:
            step: Zero-based step index, at or past the warm-up.

        Returns:
            The learning rate.
        """


class Constant(Schedule):
    """Holds the peak rate after the warm-up."""

    __slots__ = ()
    kind = "constant"

    def decay(self, step: int) -> float:
        """The peak rate, whatever the step.

        Args:
            step: Zero-based step index, at or past the warm-up.

        Returns:
            The peak learning rate.
        """
        del step
        return self.base


class Cosine(Schedule):
    """Decays the rate to zero along a half cosine after the warm-up."""

    __slots__ = ()
    kind = "cosine"

    def decay(self, step: int) -> float:
        """The cosine-decayed rate.

        Args:
            step: Zero-based step index, at or past the warm-up.

        Returns:
            The learning rate, falling from the peak to zero at `total`.
        """
        span = max(self.total - self.warmup, 1)
        progress = min((step - self.warmup) / span, 1.0)
        return self.base * 0.5 * (1.0 + math.cos(math.pi * progress))


@dataclasses.dataclass(slots=True, kw_only=True)
class Monitor:
    """Watches losses and gradient norms for signs of a broken run.

    Attributes:
        losses: Mean training loss of each epoch.
        norms: Gradient norm (before clipping) of each optimisation step.
        clipped: Steps whose gradient was clipped.
        nonfinite: Whether a non-finite loss or gradient was seen.
    """

    losses: list[float] = dataclasses.field(default_factory=list)
    norms: list[float] = dataclasses.field(default_factory=list)
    clipped: int = 0
    nonfinite: bool = False

    def step(self, loss: float, norm: float, limit: float | None) -> bool:
        """Records one optimisation step.

        Args:
            loss: Loss of the batch.
            norm: Gradient norm before clipping.
            limit: Clipping threshold, if any.

        Returns:
            False when the run has diverged and should stop.
        """
        if not (math.isfinite(loss) and math.isfinite(norm)):
            self.nonfinite = True
            return False
        self.norms.append(norm)
        if limit is not None and norm > limit:
            self.clipped += 1
        return True

    def report(self) -> dict[str, Any]:
        """Summarizes the run and names the failure mode, if any.

        Returns:
            A verdict (`ok`, `diverged`, `exploding`, `vanishing` or
            `stalled`) with the statistics behind it.
        """
        norms = numpy.asarray(self.norms)
        median = float(numpy.median(norms)) if norms.size else 0.0
        peak = float(numpy.max(norms)) if norms.size else 0.0
        improvement = 0.0
        if len(self.losses) > 1 and abs(self.losses[0]) > 0:
            improvement = (self.losses[0] - self.losses[-1]) / abs(
                self.losses[0]
            )
        if self.nonfinite:
            verdict = "diverged"
        elif median > 0 and (
            peak > EXPLODE_FACTOR * median or median > EXPLODE_FLOOR
        ):
            verdict = "exploding"
        elif median < VANISH_NORM:
            verdict = "vanishing"
        elif (
            improvement < STALL_IMPROVEMENT
            and len(self.losses) >= MIN_EPOCHS_FOR_TREND
        ):
            verdict = "stalled"
        else:
            verdict = "ok"
        return {
            "verdict": verdict,
            "steps": int(norms.size),
            "median_gradient_norm": median,
            "peak_gradient_norm": peak,
            "clipped_steps": self.clipped,
            "loss_improvement": improvement,
        }
