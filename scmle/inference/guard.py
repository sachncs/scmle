"""Readiness and admission control shared by the HTTP serving adapters.

`Readiness` is the difference between "the process is up" (liveness) and "the
process may take traffic" (readiness): it becomes true only after the bundle
was verified, loaded and warmed up, in that order. `Admission` bounds
concurrent requests and the time one request may take, so an overloaded or
stuck model answers quickly instead of queueing without limit. A call that
timed out keeps its worker until it returns, but the replica stays ready while
a free worker remains; it is not ready only when every worker holds a
timed-out call (or a series model's lock is held). `STRIKES` timeouts in a
row, or `STRIKES` times the timeout with no runnable call, make it not alive,
so the platform restarts it.
"""

from collections.abc import Callable
from collections.abc import Generator
from collections.abc import Mapping
import concurrent.futures
import contextlib
import contextvars
import enum
import functools
import logging
import re
import threading
import time
from typing import Any
from typing import ClassVar
from typing import TypedDict
import uuid

from scmle.contracts import errors

logger = logging.getLogger(__name__)

# Consecutive timed-out calls after which the replica reports itself not
# alive, so the platform restarts it. Policy: one or two slow requests are
# noise; three in a row with no success between them means the model or a
# worker is wedged, and a computation cannot be cancelled in-process.
STRIKES = 3


class Phase(enum.StrEnum):
    """Where a service is on the way to taking traffic."""

    STARTING = "starting"
    VERIFYING = "verifying"
    LOADING = "loading"
    WARMING = "warming"
    READY = "ready"
    FAILED = "failed"


STEPS = (Phase.VERIFYING, Phase.LOADING, Phase.WARMING)
STEP_COUNT = len(STEPS)


class UnreadyError(errors.ScmleError):
    """The service has not finished verify, load and warm-up (or failed)."""

    category = "not_ready"


class OverloadedError(errors.ScmleError):
    """The concurrency limit is reached; the caller should retry."""

    category = "overloaded"


class DeadlineError(errors.ScmleError):
    """The request exceeded its time limit."""

    category = "timeout"


class Snapshot(TypedDict):
    """The readiness state `/readyz` reports.

    Attributes:
        ready: Whether verify, load and warm-up all finished.
        phase: The current phase's name.
        completed: Seconds since start at which each step completed.
        notes: Per-step notes.
        reason: The failure reason, or None unless failed.
    """

    ready: bool
    phase: str
    completed: dict[str, float]
    notes: dict[str, str]
    reason: str | None


class Readiness:
    """Tracks verify, load and warm-up; ready only when all three finished."""

    def __init__(self) -> None:
        """Starts in the `starting` phase with no step completed."""
        self.lock = threading.Lock()
        self.phase = Phase.STARTING
        self.done: dict[str, float] = {}
        self.notes: dict[str, str] = {}
        self.reason: str | None = None
        self.started = time.monotonic()

    def begin(self, step: Phase) -> None:
        """Enters `step`; steps must run in order and none may be skipped.

        The step must be the first one not yet completed, so a step that is
        already in progress may be entered again. A `step` that is not one of
        the three steps makes the lookup of its position raise `ValueError`.

        Args:
            step: The step to begin: verifying, loading or warming.

        Raises:
            ScmleError: If the service has failed, or `step` is not the next
                step after those already completed.
        """
        with self.lock:
            index = STEPS.index(step)
            expected = (
                STEPS[len(self.done)] if len(self.done) < STEP_COUNT else None
            )
            if self.phase is Phase.FAILED or step is not expected:
                raise errors.ScmleError(
                    f"cannot begin {step.value} from {self.phase.value}"
                )
            self.phase = STEPS[index]

    def complete(self, step: Phase, note: str = "") -> None:
        """Marks `step` finished; the last step makes the service ready.

        Records the seconds since construction at which the step finished.
        The phase returns to `starting` between steps.

        Args:
            step: The step that finished; it must be the one in progress.
            note: Optional detail recorded for the step.

        Raises:
            ScmleError: If `step` is not the phase currently in progress.
        """
        with self.lock:
            if self.phase is not step:
                raise errors.ScmleError(f"{step.value} is not in progress")
            self.done[step.value] = round(time.monotonic() - self.started, 4)
            if note:
                self.notes[step.value] = note
            self.phase = (
                Phase.READY if len(self.done) == len(STEPS) else Phase.STARTING
            )

    def fail(self, reason: str) -> None:
        """Records why the service will not become ready.

        Sets the phase to `failed` from any phase, including `ready`; later
        `begin` calls are refused.

        Args:
            reason: The failure description reported by `snapshot`.
        """
        with self.lock:
            self.phase = Phase.FAILED
            self.reason = reason

    @property
    def ready(self) -> bool:
        """Whether verify, load and warm-up all finished."""
        with self.lock:
            return self.phase is Phase.READY

    def snapshot(self) -> Snapshot:
        """Reports the state for `/readyz`.

        Returns:
            A mapping with `ready`, the current `phase` name, the seconds
            since start at which each step `completed`, per-step `notes`,
            and the failure `reason` (None unless failed).
        """
        with self.lock:
            return {
                "ready": self.phase is Phase.READY,
                "phase": self.phase.value,
                "completed": dict(self.done),
                "notes": dict(self.notes),
                "reason": self.reason,
            }

    def assess(self, admission: "Admission") -> Mapping[str, Any]:
        """Readiness, which a timed-out call still running takes away.

        Args:
            admission: The admission control whose workers are counted.

        Returns:
            The readiness snapshot, with `ready` false and the reason set
            while any timed-out call holds a worker (SRV-1), and the
            admission counts under `workers`.
        """
        snapshot = self.snapshot()
        workers = admission.state()
        if snapshot["ready"] and workers["stuck"]:
            logger.info(
                "readiness withdrawn: %d timed-out calls still running",
                workers["stuck"],
            )
            snapshot["ready"] = False
            snapshot["reason"] = (
                f"{workers['stuck']} timed-out call(s) still running"
            )
        return {**snapshot, "workers": workers}


class Admission:
    """Bounds concurrent requests and the time one request may take.

    Attributes:
        current: Per-thread holder of the abandoned flag of the work that
            `run` executes on that thread.
    """

    current: ClassVar[threading.local] = threading.local()

    def __init__(
        self,
        capacity: int,
        timeout: float,
        strikes: int = STRIKES,
    ) -> None:
        """Creates the concurrency slots and a worker pool of that size.

        Args:
            capacity: Requests allowed in flight; more get a 429.
            timeout: Seconds a scoring call may take before the caller
                gets a 504. The computation itself cannot be cancelled, so a
                timed-out call keeps its worker until it returns; the
                replica stays ready while a free worker remains and is not
                ready only when every worker holds a timed-out call (SRV-1).
            strikes: Consecutive timeouts after which `alive` is false.

        Raises:
            ConfigError: If a limit is not positive.
        """
        if capacity < 1 or timeout <= 0 or strikes < 1:
            logger.debug("refusing admission limits that are not positive")
            raise errors.ConfigError("limits must be positive")
        self.capacity = capacity
        self.timeout = timeout
        self.strikes = strikes
        self.slots = threading.BoundedSemaphore(capacity)
        self.pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=capacity, thread_name_prefix="score"
        )
        self.lock = threading.Lock()
        self.busy = 0
        self.stuck = 0
        self.misses = 0

    @classmethod
    def abandoned(cls) -> bool:
        """Whether the caller of the work running on this thread gave up.

        Work run by `run` checks this before it mutates state, so a request
        answered with a 504 changes nothing (SRV-2).

        Returns:
            True once the call has timed out; False outside such work.
        """
        flag = getattr(cls.current, "abandoned", None)
        return bool(flag is not None and flag.is_set())

    @property
    def clear(self) -> bool:
        """Whether no timed-out call is still holding a worker."""
        with self.lock:
            return self.stuck == 0

    @property
    def alive(self) -> bool:
        """Whether fewer than `strikes` calls in a row have timed out."""
        with self.lock:
            return self.misses < self.strikes

    def state(self) -> dict[str, int]:
        """Counts for the probes: busy and stuck workers, timeouts in a row."""
        with self.lock:
            return {
                "busy": self.busy,
                "stuck": self.stuck,
                "misses": self.misses,
            }

    @contextlib.contextmanager
    def admit(self) -> Generator[None, None, None]:
        """Takes a slot without waiting, or raises `OverloadedError`.

        Yields:
            None, while the slot is held; it is released on exit.

        Raises:
            OverloadedError: If all slots are in use.
        """
        if not self.slots.acquire(blocking=False):
            logger.debug("refusing a request: every slot is in use")
            raise OverloadedError(
                f"more than {self.capacity} requests in flight"
            )
        try:
            yield
        finally:
            self.slots.release()

    def run(self, work: Callable[[], Any]) -> Any:
        """Runs `work` and waits at most the timeout for its result.

        An exception raised by `work` propagates to the caller, including a
        `TimeoutError` of its own, which is not a `DeadlineError`.

        Args:
            work: Zero-argument callable executed on a worker thread.

        Returns:
            Whatever `work` returns.

        Raises:
            OverloadedError: If every worker is busy, for example with calls
                that timed out and are still running: the request is refused
                at once instead of queueing behind them (SRV-1).
            DeadlineError: If `work` does not finish within the timeout. The
                call keeps running on its worker, is marked abandoned (see
                `abandoned`), and counts as stuck until it returns.
        """
        flag = threading.Event()

        def guarded() -> Any:
            self.current.abandoned = flag
            try:
                return work()
            finally:
                self.current.abandoned = None

        with self.lock:
            if self.busy >= self.capacity:
                logger.debug("refusing a request: every worker is busy")
                raise OverloadedError(f"all {self.capacity} workers are busy")
            self.busy += 1
        # The worker runs in the caller's context, so the request id bound
        # for logging and the current trace span follow the call.
        future = self.pool.submit(contextvars.copy_context().run, guarded)
        future.add_done_callback(functools.partial(self.release, flag))
        try:
            result = future.result(timeout=self.timeout)
        except concurrent.futures.TimeoutError as error:
            with self.lock:
                if not future.done():
                    flag.set()
                    self.stuck += 1
                    self.misses += 1
            if not flag.is_set():
                return future.result()
            logger.warning(
                "a call exceeded %s seconds and keeps its worker", self.timeout
            )
            raise DeadlineError(
                f"request exceeded {self.timeout} seconds"
            ) from error
        with self.lock:
            self.misses = 0
        return result

    def release(
        self, flag: threading.Event, done: concurrent.futures.Future[Any]
    ) -> None:
        """Frees the worker of a finished call, stuck or not.

        Args:
            flag: The call's abandoned flag.
            done: The finished call, as the executor passes it; whether it
                succeeded does not matter here.
        """
        del done
        with self.lock:
            self.busy -= 1
            if flag.is_set():
                self.stuck -= 1

    def close(self) -> None:
        """Releases the workers without waiting for stuck calls.

        Calls that have not started are cancelled.
        """
        self.pool.shutdown(wait=False, cancel_futures=True)


class Ticket:
    """Request ids: checks a caller's id and mints server-side ones.

    Attributes:
        pattern: What a caller id must match in full: 1 to 128 characters,
            starting with a letter or digit, then letters, digits and `.`,
            `_`, `:` or `-`.
        prefix: What every server-side id starts with.
    """

    pattern: ClassVar[re.Pattern[str]] = re.compile(
        r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}"
    )
    prefix: ClassVar[str] = "srv-"

    @classmethod
    def wellformed(cls, request: str) -> bool:
        """Checks whether a caller request id is safe to echo in a header.

        Args:
            request: The id supplied by the caller.

        Returns:
            True when it matches `pattern` in full.
        """
        return cls.pattern.fullmatch(request) is not None

    @classmethod
    def mint(cls) -> str:
        """Returns an opaque server-side request id with no request data.

        Returns:
            A new random id of the form `srv-<32 hex digits>`.
        """
        return f"{cls.prefix}{uuid.uuid4().hex}"
