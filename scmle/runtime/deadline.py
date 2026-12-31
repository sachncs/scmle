"""Hard deadlines for post-training calls that cannot stop themselves.

A cooperative deadline is read between units of work, so one unit that runs
long is never interrupted. Under CPU contention (24 busy processes on 12
cores, 2026-12-04) one fold of adversarial validation, a single
gradient-boosting fit, ran 161 s past a 3 s share and the run took 190.9 s
against a 30 s budget (semeion; philippine: 194.8 s in the final
evaluation). `Server` runs such calls in a separate process that keeps
their shared state, and kills it once a call's deadline passes, whatever
code it is executing, so the call ends by its deadline plus the
enforcement slack (`limits.SLACK_SECONDS`: the poll interval plus the kill
time, the only excess the product allows itself). A process that was
killed, or died, is started again with the state for the next call.
"""

import dataclasses
import logging
from multiprocessing import connection
import pickle  # nosec B403 -- only dumps: the state is pickled here, never loaded
import threading
import time
from typing import Any

import threadpoolctl

from scmle.contracts import errors
from scmle.contracts import records
from scmle.runtime import launcher
from scmle.runtime import limits

CUT = "cut off at its hard deadline"
"""How the reason of a call killed at its deadline begins."""
PING = "ping"
"""The request a served process answers once its state is loaded."""

logger = logging.getLogger(__name__)


class CutError(errors.ScmleError):
    """Raised when a served call was killed or its process was lost."""


class CallError(errors.ScmleError):
    """Raised when a served call raised; `details["failure"]` holds it."""


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Host:
    """The served process's side: the state and the targets it calls.

    Attributes:
        state: What every call reads.
        targets: The objects whose methods are called.
    """

    state: Any
    targets: tuple[Any, ...] = ()

    @classmethod
    def serve(cls, channel: connection.Connection, threads: int | None) -> None:
        """Answers calls on the state until the channel closes.

        The first message is the pickled `(state, targets)`, loaded before
        the first request, so the modules they need are imported then. Like
        every request, it is read by `channel.recv`, which unpickles what
        only the parent can write: the channel is an anonymous pipe the
        parent made and handed to this process alone, the same trust
        `multiprocessing` gives the arguments of any process it starts. No
        byte from disk or the network reaches it, so there is no
        deserialisation site (SEC-1) here. It comes over the channel, not
        with the process, because a process's arguments are written before
        it starts and the writer waits while the new process imports the
        main module: about 3 s under load, during which no deadline could be
        read (semeion, 24 busy processes on 12 cores). Each request is
        `PING`, answered with None, or `(index, name, changes)`, answered
        with `getattr(targets[index], name)` applied to the state with
        `changes` (`dataclasses.replace` for a dataclass state, else the
        attributes set on it). A reply is `(True, value)`, or
        `(False, failure)` when the call raised, `failure` being
        `errors.Failure.encode()`.

        Args:
            channel: This process's end of the duplex pipe.
            threads: Math-library threads this process may use (None = no
                cap).
        """
        with threadpoolctl.threadpool_limits(limits=threads):
            try:
                state, targets = channel.recv()
            except EOFError:
                # handled: the parent closed the channel before sending the
                # state
                return
            host = cls(state=state, targets=targets)
            while True:
                try:
                    request = channel.recv()
                except EOFError:
                    # handled: the parent closed the channel; the server
                    # stops
                    return
                try:
                    channel.send((True, host.answer(request)))
                except BaseException as error:  # noqa: BLE001 -- reported to the parent
                    # handled: sent to the parent with its traceback (Failure)
                    channel.send(
                        (False, dict(errors.Failure.of(error).encode()))
                    )

    def answer(self, request: Any) -> Any:
        """The reply to one request (see `serve`).

        Args:
            request: `PING` or `(index, name, changes)`.

        Returns:
            None for `PING`, else what the named method returned.
        """
        if request == PING:
            return None
        index, name, changes = request
        state = self.state
        if dataclasses.is_dataclass(state) and not isinstance(state, type):
            changed = dataclasses.replace(state, **changes)
        else:
            changed = state
            for key, value in changes.items():
                setattr(changed, key, value)
        return getattr(self.targets[index], name)(changed)


@dataclasses.dataclass
class Server:
    """A process that holds a state and answers calls under hard deadlines.

    Attributes:
        state: What every call reads; pickled once, when first started.
        targets: The objects whose methods are called, sent with the state.
        memory: Resident-memory limit of the process in GB (None = none);
            a call above it is killed like one past its deadline.
        threads: Math-library threads the process may use (None = no cap).
        refused: Why the state could not be served (it does not pickle),
            or None; set by `ready`.
    """

    state: Any
    targets: tuple[Any, ...] = ()
    memory: float | None = None
    threads: int | None = None
    refused: str | None = None
    payload: bytes | None = dataclasses.field(default=None, repr=False)
    process: Any = dataclasses.field(default=None, repr=False)
    channel: Any = dataclasses.field(default=None, repr=False)
    courier: threading.Thread | None = dataclasses.field(
        default=None, repr=False
    )

    def ready(self, due: float | None) -> str | None:
        """Starts the process and waits until its state is loaded.

        Args:
            due: Monotonic time by which it must be ready (None = no limit).

        Returns:
            None when it is ready, or when `due` came first (the process is
            then stopped, and started again by the next call). Else why the
            state cannot be served (it does not pickle, or the process died
            loading it), also kept as `refused` so callers run the work
            themselves instead.
        """
        try:
            self.call(-1, PING, {}, due)
        except CallError as error:
            # handled: kept as `refused`; the caller records it
            self.refused = str(error)
        except CutError as error:
            # handled: a cut is the deadline's doing, anything else refusal
            if not str(error).startswith(CUT):
                self.refused = str(error)
        return self.refused

    def call(
        self,
        index: int,
        name: str,
        changes: records.Layout,
        due: float | None,
    ) -> Any:
        """Calls `targets[index].name(state with changes)` in the process.

        Args:
            index: Position of the target in `targets` (any for `PING`).
            name: The method's name.
            changes: Fields of the state to replace for this call.
            due: Monotonic time by which the call must end (None = none).

        Returns:
            What the method returned.

        Raises:
            CutError: The call passed `due` or the memory limit and was
                killed, or the process died or could not be started.
            CallError: The method raised in the process.
        """
        request = PING if name == PING else (index, name, changes)
        if self.process is None:
            self.start()
        self.settle(due)
        try:
            self.channel.send(request)
        except OSError as error:
            self.stop()
            raise CutError(f"the served process was lost: {error}") from error
        succeeded, value = self.receive(due)
        if not succeeded:
            raise CallError(
                f"{value.get('kind')}: {value.get('message')}",
                {"failure": dict(value)},
            )
        return value

    def settle(self, due: float | None) -> None:
        """Waits, until `due`, for the state to reach a new process.

        Args:
            due: The call's deadline (None = none).

        Raises:
            CutError: The state was still being sent at `due`; the process
                is killed.
        """
        if self.courier is None:
            return
        self.courier.join(
            None if due is None else max(due - time.monotonic(), 0.0)
        )
        if self.courier.is_alive():
            self.stop()
            raise CutError(
                f"{CUT}: the served process was still receiving its "
                "state at the call's deadline and was killed"
            )
        self.courier = None

    def receive(self, due: float | None) -> tuple[bool, Any]:
        """Waits, until `due`, for the reply to the call just sent.

        The channel is polled at most `limits.POLL_SECONDS` at a time and
        never past `due`, so a call is killed within the poll interval
        plus the kill time of its deadline (`limits.SLACK_SECONDS`).

        Args:
            due: The call's deadline (None = none).

        Returns:
            The reply: whether the call succeeded, and its value or failure.

        Raises:
            CutError: The call passed `due` or the memory limit, or the
                process died; the process is killed.
        """
        while True:
            wait = limits.POLL_SECONDS
            if due is not None:
                wait = min(wait, max(due - time.monotonic(), 0.0))
            if self.channel.poll(wait):
                try:
                    reply: tuple[bool, Any] = self.channel.recv()
                except EOFError as error:
                    reason = self.lost()
                    self.stop()
                    raise CutError(reason) from error
                return reply
            found = self.violation(due)
            if found:
                self.stop()
                raise CutError(found)

    def start(self) -> None:
        """Starts the process with the pickled state.

        Raises:
            CutError: The state cannot be pickled.
        """
        if self.payload is None:
            try:
                self.payload = pickle.dumps((self.state, self.targets))
            except (pickle.PicklingError, AttributeError, TypeError) as error:
                # handled: re-raised as CutError; `ready` keeps it as refused
                raise CutError(
                    f"the state cannot be sent to another process: {error}"
                ) from error
        context = launcher.Launcher.prepare().context
        self.channel, far = context.Pipe(duplex=True)
        self.process = context.Process(
            target=Host.serve, args=(far, self.threads), daemon=True
        )
        with launcher.Launcher.preforked():
            self.process.start()
        far.close()
        logger.debug("served process %s started", self.process.pid)
        self.courier = threading.Thread(
            target=self.deliver, args=(self.channel,), daemon=True
        )
        self.courier.start()

    def deliver(self, channel: connection.Connection) -> None:
        """Sends the pickled state to the served process (in its own thread).

        Args:
            channel: The parent's end of the pipe this process was started
                with, bound when the thread starts so a restart cannot
                redirect the send.

        Raises:
            ScmleError: If no state was pickled, which `start` does first.
        """
        payload = self.payload
        if payload is None:
            logger.error("a served process was started without its state")
            raise errors.ScmleError("the state was not pickled before start")
        try:
            channel.send_bytes(payload)
        except OSError:
            # handled: the process was killed before it read the state; the
            # caller that killed it has already reported why
            return

    def violation(self, due: float | None) -> str | None:
        """Why the running call must be killed, or None.

        Args:
            due: The call's deadline (None = none).

        Returns:
            The deadline passed, the memory limit was exceeded or the
            process died; else None.
        """
        if due is not None and time.monotonic() >= due:
            return f"{CUT}: the call ran past its deadline and was killed"
        pid = self.process.pid
        if self.memory is not None and pid is not None:
            used = limits.Table.current().residency(pid) / limits.BYTES_PER_GB
            if used > self.memory:
                return (
                    f"{CUT}: the call used {used:.2f} GB, above the "
                    f"{self.memory:.2f} GB memory limit, and was killed"
                )
        if not self.process.is_alive() and not self.channel.poll(0):
            return self.lost()
        return None

    def lost(self) -> str:
        """Why the process stopped answering.

        Returns:
            Its exit code, once it is reaped.
        """
        self.process.join(limits.KILL_SECONDS)
        return f"the served process died (exit code {self.process.exitcode})"

    def stop(self) -> None:
        """Kills the process and every process it started.

        A server never started has nothing to stop.
        """
        if self.process is None:
            return
        if self.process.is_alive():
            if self.process.pid is not None:
                limits.Table.current().reap(self.process.pid)
            self.process.kill()
        self.process.join()
        self.channel.close()
        if self.courier is not None:
            # The killed process closed its end, so the send fails at once.
            self.courier.join(limits.KILL_SECONDS)
        self.process = None
        self.channel = None
        self.courier = None
