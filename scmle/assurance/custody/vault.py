"""A separate process that holds the locked test rows until release.

In-process protection can only be a convention: any code running in the
orchestrator process can read any attribute. The vault is an operating-system
boundary. After the split the test rows exist only in the vault process; the
orchestrator keeps their ids. The vault hands the rows over once, to the
holder of the release token, over an authenticated channel whose key only the
parent and the vault hold, so trial processes cannot reach it.
"""

import dataclasses
import logging
from multiprocessing import connection
import secrets
from typing import Any
from typing import Self

import pandas

from scmle.contracts import errors
from scmle.data.splitting import splitters
from scmle.runtime import ipc

logger = logging.getLogger(__name__)

OPEN = "open"
HEADER_LENGTH = 2  # the operation and the presented token; extras follow
BIND = "bind"


@dataclasses.dataclass(slots=True, kw_only=True)
class Worker:
    """The vault process's end: binds once, then releases the rows once.

    Attributes:
        channel: Connection to the caller; the loop ends when it closes.
        token: Secret that every message must present, compared in constant
            time.
        rows: The features and target held in custody and released once.
        released: Whether the rows were released.
        binding: The digest fixed by `bind`, or None before it.
    """

    channel: connection.Connection
    token: str = dataclasses.field(repr=False)
    rows: tuple[pandas.DataFrame, pandas.Series] = dataclasses.field(repr=False)
    released: bool = False
    binding: str | None = None

    @classmethod
    def attach(cls) -> Self:
        """Connects to the parent and receives the token and the rows.

        The parent passes the channel address as the first argument and the
        key on standard input, then sends one message with the token and the
        rows.

        Returns:
            The worker holding the rows.
        """
        channel = ipc.Helper.attach()
        token, rows = channel.recv()
        return cls(channel=channel, token=token, rows=rows)

    def serve(self) -> None:
        """Runs the vault loop until the channel closes.

        Every message is a tuple of an operation, the token and an optional
        argument; each is answered by `answer`.
        """
        while True:
            try:
                message = self.channel.recv()
            except EOFError:
                # handled: channel closed by parent; worker exits
                logger.debug("vault channel closed; the worker exits")
                return
            self.channel.send(self.answer(message))

    def answer(self, message: tuple[Any, ...]) -> tuple[str, Any]:
        """Answers one message of the two-message protocol.

        A message with an unknown operation or a wrong token is answered
        `("denied", "invalid token")`. A `bind` message fixes a digest. From
        then on `open` releases the rows only to a caller that presents the
        same digest, so the release cannot be spent on a selection other
        than the one that was bound.

        Args:
            message: The operation, the presented token and an optional
                argument.

        Returns:
            The status (`ok` or `denied`) and the value or the reason.
        """
        operation, presented = message[0], message[1]
        extra = message[2] if len(message) > HEADER_LENGTH else None
        if operation not in (OPEN, BIND) or not secrets.compare_digest(
            presented, self.token
        ):
            return ("denied", "invalid token")
        if operation == BIND:
            return self.bind(str(extra))
        return self.release(str(extra))

    def bind(self, binding: str) -> tuple[str, Any]:
        """Fixes the digest the single release is for.

        Args:
            binding: The digest a later `open` must present.

        Returns:
            `("ok", None)`, or a denial when already bound or released.
        """
        if self.binding is not None or self.released:
            return ("denied", "already bound or released")
        self.binding = binding
        return ("ok", None)

    def release(self, binding: str) -> tuple[str, Any]:
        """Releases the rows once, to the holder of the bound digest.

        Args:
            binding: The digest presented with `open`.

        Returns:
            `("ok", rows)`, or a denial when already released, never bound
            or bound to another digest.
        """
        if self.released:
            return ("denied", "already released")
        if self.binding is None:
            return ("denied", "not bound to a frozen selection")
        if not secrets.compare_digest(binding.encode(), self.binding.encode()):
            return ("denied", "binding mismatch")
        self.released = True
        logger.info("vault released the rows to the bound selection")
        return ("ok", self.rows)


class Vault(splitters.Lockbox):
    """The locked test set, held by a vault process.

    Attributes:
        ids: Row ids of the test rows (the rows themselves are not here).
        token: Release token, a random hex string.
        opened: Whether the rows were released.
        process: The vault process.
        channel: The parent end of the connection to the vault.
    """

    def __init__(
        self, features: pandas.DataFrame, target: pandas.Series, ids: Any
    ) -> None:
        """Starts the vault and hands it the rows.

        Args:
            features: Test features.
            target: Test labels.
            ids: Row ids of the test rows.
        """
        self.ids = tuple(ids)
        self.token = secrets.token_hex(16)
        self.opened = False
        helper = ipc.Helper.launch("scmle.assurance.custody")
        self.process, parent = helper.process, helper.channel
        self.channel = parent
        parent.send((self.token, (features, target)))

    def mint(self) -> str:
        """Returns the release token; call only once selection is frozen."""
        return self.token

    def bind(self, binding: str) -> None:
        """Tells the vault what the single release is for.

        Args:
            binding: Digest the vault will require at `open`.

        Raises:
            LeakageError: If the rows were already released, the vault
                refuses (already bound or released) or the vault is gone.
        """
        if self.opened:
            raise errors.LeakageError("test set is already bound or used")
        try:
            self.channel.send((BIND, self.token, binding))
            status, value = self.channel.recv()
        except (EOFError, OSError) as error:
            raise errors.LeakageError("the test-set vault is gone") from error
        if status != "ok":
            raise errors.LeakageError(f"test set is locked: {value}")

    def open(
        self, token: str, binding: str | None = None
    ) -> tuple[pandas.DataFrame, pandas.Series]:
        """Asks the vault for the rows, once.

        Args:
            token: The token from `mint`.
            binding: The digest given to `bind`, which must come first.

        On success the vault process is ended after the rows are received.

        Returns:
            Test features and labels.

        Raises:
            LeakageError: If the rows were already released, the vault
                refuses (wrong token, never bound, binding mismatch) or the
                vault is gone.
        """
        if self.opened:
            raise errors.LeakageError(
                "test set was already used for final evaluation"
            )
        try:
            self.channel.send((OPEN, token, binding))
            status, value = self.channel.recv()
        except (EOFError, OSError) as error:
            raise errors.LeakageError("the test-set vault is gone") from error
        if status != "ok":
            raise errors.LeakageError(f"test set is locked: {value}")
        self.opened = True
        self.close()
        rows: tuple[pandas.DataFrame, pandas.Series] = value
        return rows

    def close(self) -> None:
        """Ends the vault process."""
        self.channel.close()
        if self.process.poll() is None:
            self.process.wait(timeout=10)
