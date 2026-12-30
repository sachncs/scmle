"""The heartbeat that keeps a run's lease renewed while its steps run."""

from collections.abc import Generator
import contextlib
import logging
import threading

from scmle.workflow.executor import failures
from scmle.workflow.executor import leases

logger = logging.getLogger(__name__)


class Heartbeat(leases.Leases):
    """Renews a held lease in the background for as long as steps run.

    A lost renewal ends the heartbeat; the next fenced write then refuses
    (`leases.Leases.hold`), so an executor that lost its lease never writes.
    """

    @contextlib.contextmanager
    def pulse(self, run_id: str) -> Generator[None, None, None]:
        """Keeps the run's lease renewed by a heartbeat while steps run.

        Args:
            run_id: The run.

        Yields:
            None, while the heartbeat runs; it stops on exit.
        """
        stop = threading.Event()
        thread = threading.Thread(
            target=self.beat, args=(run_id, stop), daemon=True
        )
        thread.start()
        try:
            yield
        finally:
            stop.set()
            thread.join()

    def beat(self, run_id: str, stop: threading.Event) -> None:
        """Renews the lease every third of its validity until `stop` is set.

        A failed renewal is logged and ends the heartbeat; the next write
        under the run then refuses (`hold`), so a lost lease never writes.

        Args:
            run_id: The run.
            stop: Set when the run's steps are done.
        """
        while not stop.wait(self.tenure / 3):
            try:
                self.renew(run_id)
            except failures.EvictionError:
                logger.warning("run %s: the lease was lost", run_id)
                return
