"""A file-backed spool that keeps telemetry while its destination is down.

Samples are appended to a JSON-lines file before any send is tried, and are
removed only after the destination accepted them. A process that dies, or a
destination that is unreachable, therefore loses nothing it had accepted
into the spool; on recovery `flush` sends what is left, oldest first.

Delivery is at least once: if the process dies after the destination
accepted a batch and before the spool rewrote its file, that batch is sent
again. Consumers should treat samples as idempotent by (name, labels,
timestamp), which the metric formats here already are.
"""

from collections.abc import Callable
from collections.abc import Sequence
import dataclasses
import json
import logging
import pathlib

from scmle import durability
from scmle.contracts import errors
from scmle.contracts import observability

logger = logging.getLogger(__name__)

Send = Callable[[list[observability.Sample]], int]


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Flush:
    """What a flush did.

    Attributes:
        sent: Samples the destination accepted.
        remaining: Samples still in the spool.
        error: Why the flush stopped early, or None.
    """

    sent: int
    remaining: int
    error: str | None


class Spool:
    """Spools samples to a file and drains them to a destination."""

    def __init__(
        self, path: str | pathlib.Path, send: Send, size: int = 100
    ) -> None:
        """Binds the spool to the file at ``path``.

        Nothing is read or created until samples are added.

        Args:
            path: The spool file.
            send: Called with a batch of samples; returns how many the
                destination accepted.
            size: Number of samples per send.

        Raises:
            errors.InputError: If ``size`` is not positive.
        """
        if size < 1:
            logger.debug("spool refused: batch size %d is not positive", size)
            raise errors.InputError("size must be positive")
        self.path = pathlib.Path(path)
        self.send = send
        self.size = size

    def lines(self) -> list[str]:
        """Reads the spooled lines.

        Returns:
            The non-blank lines of the spool file, in file order (oldest
            first); empty if it does not exist.
        """
        if not self.path.exists():
            return []
        return [
            line
            for line in self.path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    def pending(self) -> int:
        """Samples waiting to be sent.

        Returns:
            The number of spooled samples.
        """
        return len(self.lines())

    def add(self, samples: Sequence[observability.Sample]) -> int:
        """Appends samples to the spool file without sending anything.

        The file and its parent directories are created if missing.

        Args:
            samples: The samples to spool.

        Returns:
            The number of samples spooled.
        """
        text = "".join(
            json.dumps(s.encode(), sort_keys=True) + "\n" for s in samples
        )
        if text:
            durability.disk.append(self.path, text)
        logger.debug("spooled %d samples", len(samples))
        return len(samples)

    def flush(self) -> Flush:
        """Sends batches in order until the spool is empty or a send fails.

        Each batch holds up to ``size`` of the oldest lines. A send
        that raises ``OSError`` or ``ValueError``, or that reports a count
        other than the batch size, stops the flush and leaves the whole
        batch in the spool, so samples a destination only partly accepted
        are sent again. After each accepted batch the file is rewritten
        atomically without it.

        Returns:
            How many samples were sent, how many remain and the error that
            stopped the flush (None if the spool was emptied).

        Raises:
            ValueError: If a spooled line is not valid JSON of a sample.
            KeyError: If a spooled sample lacks a required field.
        """
        sent = 0
        lines = self.lines()
        error: str | None = None
        while lines:
            batch = lines[: self.size]
            samples = [
                observability.Sample.decode(json.loads(line)) for line in batch
            ]
            try:
                accepted = self.send(samples)
            except (OSError, ValueError) as failure:
                # handled: send failure stops flush; error string returned in
                # Flush
                error = f"{type(failure).__name__}: {failure}"
                logger.warning(
                    "spool flush stopped: send raised %s",
                    type(failure).__name__,
                )
                break
            if accepted != len(batch):
                error = f"destination accepted {accepted} of {len(batch)}"
                logger.warning(
                    "spool flush stopped: destination accepted %d of %d",
                    accepted,
                    len(batch),
                )
                break
            lines = lines[len(batch) :]
            sent += len(batch)
            text = "".join(line + "\n" for line in lines)
            durability.disk.write(self.path, text.encode("utf-8"))
        logger.info("spool flush sent %d samples, %d remain", sent, len(lines))
        return Flush(sent=sent, remaining=len(lines), error=error)
