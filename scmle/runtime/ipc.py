"""Portable channel to a helper process (Linux, macOS and Windows).

The parent opens an authenticated listener (a Unix socket in a private
directory, or a named pipe on Windows) and starts the helper with the
address as its only argument; the secret key travels over the helper's
standard input, never the command line. Only a process that holds the key
can connect, so unrelated local processes cannot reach the channel.
"""

import dataclasses
import logging
from multiprocessing import connection
import secrets
import subprocess  # nosec B404
import sys
import threading
import time

logger = logging.getLogger(__name__)

KEY_BYTES = 32
CONNECT_SECONDS = 120.0
POLL_SECONDS = 0.05


class StartError(OSError):
    """Raised when a helper process exits or never connects."""


class Rendezvous:
    """Accepts the helper's connection on a listener, in its own thread.

    Attributes:
        listener: The authenticated listener the helper connects to.
        accepted: The accepted connection, once there is one.
        failures: Why accepting failed, if it did.
        thread: The thread that accepts the connection.
    """

    def __init__(self, listener: connection.Listener) -> None:
        """Starts accepting on `listener`.

        Args:
            listener: The authenticated listener the helper connects to.
        """
        self.listener = listener
        self.accepted: list[connection.Connection] = []
        self.failures: list[BaseException] = []
        self.thread = threading.Thread(target=self.accept, daemon=True)
        self.thread.start()

    def accept(self) -> None:
        """Accepts one connection, keeping it or why it failed."""
        try:
            # On Windows accept() yields a PipeConnection, which has the same
            # send/recv/poll/close surface the callers use.
            self.accepted.append(self.listener.accept())  # pyright: ignore[reportArgumentType]  # typeshed lists PipeConnection on every platform
        except BaseException as error:  # noqa: BLE001 -- reported to the caller
            # handled: accept failure appended to failures list reported to
            # caller
            self.failures.append(error)

    def wait(
        self, process: subprocess.Popen[bytes], module: str, deadline: float
    ) -> None:
        """Waits for the thread that accepts the helper's connection.

        Args:
            process: The helper process.
            module: The helper's module name, for the error message.
            deadline: The `time.monotonic()` instant by which it must
                connect.

        Raises:
            StartError: If the helper exits before connecting or the
                deadline passes.
        """
        while self.thread.is_alive():
            self.thread.join(POLL_SECONDS)
            if process.poll() is not None and self.thread.is_alive():
                logger.error(
                    "helper %s exited with code %s before connecting",
                    module,
                    process.returncode,
                )
                raise StartError(
                    f"{module} exited with code {process.returncode} "
                    "before connecting"
                )
            if time.monotonic() > deadline:
                logger.error("helper %s did not connect in time", module)
                raise StartError(f"{module} did not connect in time")


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Helper:
    """A helper process and the parent's end of its channel.

    Attributes:
        process: The helper process.
        channel: The parent end of the authenticated channel.
    """

    process: subprocess.Popen[bytes]
    channel: connection.Connection

    @classmethod
    def launch(cls, module: str) -> "Helper":
        """Starts `python -m module ADDRESS` and connects to it.

        Args:
            module: Module whose `__main__` calls `Helper.attach`.

        Returns:
            The helper process and the parent end of the channel.

        Raises:
            StartError: If the helper exits before connecting, does not
                connect within `CONNECT_SECONDS`, or the connection attempt
                fails. The helper is killed first.
        """
        key = secrets.token_bytes(KEY_BYTES)
        listener = connection.Listener(authkey=key)
        address = str(listener.address)
        process = subprocess.Popen(  # noqa: S603 -- own interpreter, caller's module # nosec B603
            [sys.executable, "-m", module, address], stdin=subprocess.PIPE
        )
        assert process.stdin is not None  # noqa: S101 -- narrows the PIPE type # nosec B101
        process.stdin.write(key.hex().encode("ascii"))
        process.stdin.close()
        rendezvous = Rendezvous(listener)
        deadline = time.monotonic() + CONNECT_SECONDS
        try:
            rendezvous.wait(process, module, deadline)
        except StartError:
            process.kill()
            process.wait()
            raise
        finally:
            if rendezvous.accepted or rendezvous.failures:
                listener.close()
        if rendezvous.failures:
            process.kill()
            process.wait()
            logger.error("helper %s failed to connect", module)
            raise StartError(
                f"{module} failed to connect: {rendezvous.failures[0]}"
            )
        logger.debug("helper %s connected", module)
        return cls(process=process, channel=rendezvous.accepted[0])

    @staticmethod
    def attach() -> connection.Connection:
        """Connects a helper to its parent, from the helper's side.

        Reads the hex secret key from standard input and the listener
        address from the first command-line argument.

        Returns:
            The authenticated connection to the parent process.
        """
        key = bytes.fromhex(sys.stdin.buffer.read().decode("ascii"))
        # Same Windows PipeConnection note as in `Rendezvous.accept`.
        return connection.Client(sys.argv[1], authkey=key)  # pyright: ignore[reportReturnType]  # typeshed lists PipeConnection on every platform
