"""One model call at a time, which a hung call cannot keep shut (C7).

C7 measured a 1-record request at p95 0.662 s against the 0.1 s objective
with four clients, while one request alone took about 0.01 s. On the
free-threaded interpreter the server ran its read-only model calls at once
(SRV-1), and calls on one shared scikit-learn forest contend: on the shared
trees and on the global warnings lock that scikit-learn takes several times
per tree. Four concurrent 1-record calls took about 0.3 s each; the same
four calls one after another took 0.004 s each, so running them at once
bought no throughput and cost two orders of magnitude of latency.

`Turnstile` lets one call through at a time. It is a performance device,
never a correctness one: a model without series features is read-only, so
calls that pass together are still right, only slower. That is what makes
it safe to abandon: a caller that waited `wait` seconds presumes the holder
hung, replaces the lock, and goes on; the hung call keeps the old lock and
everyone else takes turns on the new one. A hung call therefore costs the
callers queued behind it at most `wait` seconds once, never a scoring
timeout, and SRV-1 (a hung call leaves the replica serving) still holds.
"""

from collections.abc import Generator
import contextlib
import logging
import threading

from scmle.contracts import errors

logger = logging.getLogger(__name__)

# Seconds a caller waits for its turn before it presumes the holder hung.
# A healthy queue is at most MAX_CONCURRENT_REQUESTS - 1 = 7 calls ahead of
# a caller, each within the 0.5 s p95 objective of a 100-record request
# (docs/SERVICE_SLO.md), so 7 x 0.5 = 3.5 s is the longest a healthy queue
# of calls of the size the objectives cover keeps a caller waiting. It is
# far below the 30 s scoring timeout, so a hung holder never turns the
# calls behind it into 504s. A longer call (a batch far above 100 records)
# merely lets the next call through beside it, which is the old behavior.
WAIT_SECONDS = 3.5


class Turnstile:
    """Lets one call through at a time; a hung holder is left behind.

    Attributes:
        wait: Seconds a caller waits before it replaces the lock.
        lock: The lock callers take turns on now.
    """

    def __init__(self, wait: float = WAIT_SECONDS) -> None:
        """Creates an open turnstile.

        Args:
            wait: Seconds a caller waits before it presumes the holder hung.

        Raises:
            ConfigError: If `wait` is not positive.
        """
        if wait <= 0:
            logger.debug("refusing a turnstile wait that is not positive")
            raise errors.ConfigError("the turnstile wait must be positive")
        self.wait = wait
        self.lock = threading.Lock()
        self.guard = threading.Lock()

    def take(self) -> threading.Lock:
        """Waits for a turn, replacing a lock held longer than `wait`.

        Returns:
            The lock now held, which the caller releases.
        """
        while True:
            with self.guard:
                current = self.lock
            if current.acquire(timeout=self.wait):
                return current
            with self.guard:
                # Only the first caller to give up on this lock replaces
                # it; the others then wait their turn on the new one.
                if self.lock is current:
                    logger.warning(
                        "a model call held its turn over %.1f s; "
                        "leaving it behind",
                        self.wait,
                    )
                    self.lock = threading.Lock()

    @contextlib.contextmanager
    def hold(self) -> Generator[None, None, None]:
        """Holds a turn for the duration of the block.

        Yields:
            Nothing; the turn is released when the block ends.
        """
        held = self.take()
        try:
            yield
        finally:
            held.release()
