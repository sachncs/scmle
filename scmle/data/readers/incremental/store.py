"""The atomic durable commit boundary for incremental events."""

from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Mapping
import dataclasses
import json
import logging
import pathlib
from typing import Any

from scmle import durability
from scmle.contracts import errors
from scmle.data.readers import sidecar
from scmle.data.readers.incremental import evidence
from scmle.data.readers.incremental import sources
from scmle.data.readers.incremental import timeline

logger = logging.getLogger(__name__)


class Intake(sidecar.Sidecar):
    """The checks and the durable replace a ledger commits through.

    A base without fields, so the slotted `Ledger` keeps its slots.
    """

    __slots__ = ()

    identity: str

    @staticmethod
    def publish(target: pathlib.Path, record: Mapping[str, Any]) -> None:
        """Replaces a JSON file through a durable temporary file.

        The record is serialized before anything is written, so a record
        that is not JSON-compatible leaves the file and its directory as
        they were.

        Args:
            target: The file to replace; its directory is created if missing.
            record: The JSON-compatible content, written with sorted keys and
                a trailing newline.
        """
        content = json.dumps(record, sort_keys=True) + "\n"
        durability.disk.write(target, content.encode("utf-8"))

    def admit(
        self,
        records: tuple[object, ...],
        writer: object,
        acknowledgement: evidence.Acknowledgement | None,
    ) -> None:
        """Checks what `finalize` is given before it takes the lock.

        Args:
            records: The events to commit.
            writer: The sink writer.
            acknowledgement: The acknowledgement to stage, or None.

        Raises:
            TypeError: If `records` holds something other than Event
                values or `writer` is not callable.
            IncrementalError: If the acknowledgement belongs to another
                source (code "acknowledgement_source_mismatch").
        """
        if not all(isinstance(event, timeline.Event) for event in records):
            logger.debug("a value to finalize is not an Event")
            raise errors.KindError("events must contain Event values")
        if not callable(writer):
            logger.debug("the sink writer is not callable")
            raise errors.KindError("writer must be callable")
        if (
            acknowledgement is not None
            and acknowledgement.source != self.identity
        ):
            logger.debug("the acknowledgement does not match the ledger")
            raise timeline.IncrementalError(
                "acknowledgement_source_mismatch",
                "acknowledgement does not match ingestion ledger",
                self.identity,
                {"ack_source_identity": acknowledgement.source},
            )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Ledger(Intake):
    """Atomic durable commit boundary for incremental event processing.

    Attributes:
        path: JSON file holding the committed state.
        identity: Identity of the one source the ledger serves.
    """

    identity: str

    def load(self) -> evidence.Settlement:
        """Loads committed state or initialize an empty source state.

        An unreadable or malformed state file raises the parsing error
        (for example JSONDecodeError or ValueError) unchanged.

        Returns:
            The committed state, or an empty state for this source when the
            state file does not exist.

        Raises:
            IncrementalError: With code "state_source_mismatch" if the stored
                state belongs to another source.
        """
        if not self.path.exists():
            return evidence.Settlement(
                checkpoint=timeline.Checkpoint(source=self.identity)
            )
        record = json.loads(self.path.read_text(encoding="utf-8"))
        state = evidence.Settlement.decode(record)
        if state.checkpoint.source != self.identity:
            logger.debug("the durable state belongs to another source")
            raise timeline.IncrementalError(
                "state_source_mismatch",
                "durable state belongs to another source",
                self.identity,
                {"state_source_identity": state.checkpoint.source},
            )
        return state

    def read(
        self, source: sources.Source, limit: int = 1_000
    ) -> timeline.Batch:
        """Reads an uncommitted batch using the durable deduplication state.

        Args:
            source: The event source to read from.
            limit: Maximum number of new events to return.

        Returns:
            The batch selected by `source.read` from the durable
            checkpoint, skipping already committed event identities.

        Raises:
            IncrementalError: With code "source_mismatch" if the source's
                identity differs from the ledger's.
        """
        if source.identity != self.identity:
            logger.debug("the source does not match the ingestion ledger")
            raise timeline.IncrementalError(
                "source_mismatch",
                "source does not match ingestion ledger",
                self.identity,
                {"source_identity": source.identity},
            )
        state = self.load()
        return source.read(state.checkpoint, state.seen, limit)

    def write(self, state: evidence.Settlement) -> None:
        """Publishes state with a durable temporary-file replacement.

        Callers that combine a read and write must hold ``lock``. This method
        remains public so transports can persist a prepared state explicitly.
        If writing fails, the temporary file is removed and the error
        propagates.

        Args:
            state: The state to persist.

        Raises:
            IncrementalError: With code "state_source_mismatch" if the state's
                checkpoint belongs to another source.
        """
        if state.checkpoint.source != self.identity:
            logger.debug("the state does not match the ingestion ledger")
            raise timeline.IncrementalError(
                "state_source_mismatch",
                "state does not match ingestion ledger",
                self.identity,
                {"state_source_identity": state.checkpoint.source},
            )
        self.publish(self.path, state.encode())

    def earmark(self, acknowledgement: evidence.Acknowledgement) -> None:
        """Stage an acknowledgement with durable atomic replacement.

        If writing fails, the temporary file is removed and the error
        propagates.

        Args:
            acknowledgement: The acknowledgement to stage for delivery.

        Raises:
            IncrementalError: With code "acknowledgement_source_mismatch" if
                the acknowledgement belongs to another source.
        """
        if acknowledgement.source != self.identity:
            logger.debug("the acknowledgement does not match the ledger")
            raise timeline.IncrementalError(
                "acknowledgement_source_mismatch",
                "acknowledgement does not match ingestion ledger",
                self.identity,
                {"ack_source_identity": acknowledgement.source},
            )
        self.publish(self.pending, acknowledgement.encode())

    def reclaim(self) -> evidence.Acknowledgement | None:
        """Loads the acknowledgement that still needs transport delivery.

        Returns:
            The staged acknowledgement, or None if there is none.

        Raises:
            IncrementalError: If the staged file is unreadable or malformed
                (code "invalid_pending_acknowledgement"), or it belongs to
                another source (code "acknowledgement_source_mismatch").
        """
        if not self.pending.exists():
            return None
        try:
            record = json.loads(self.pending.read_text(encoding="utf-8"))
            acknowledgement = evidence.Acknowledgement.decode(record)
        except (OSError, TypeError, ValueError, json.JSONDecodeError) as error:
            logger.debug(
                "the pending acknowledgement is unreadable", exc_info=True
            )
            raise timeline.IncrementalError(
                "invalid_pending_acknowledgement",
                "pending acknowledgement is not valid JSON evidence",
                self.identity,
                {"path": str(self.pending)},
            ) from error
        if acknowledgement.source != self.identity:
            logger.debug(
                "the pending acknowledgement belongs to another source"
            )
            raise timeline.IncrementalError(
                "acknowledgement_source_mismatch",
                "pending acknowledgement belongs to another source",
                self.identity,
                {"ack_source_identity": acknowledgement.source},
            )
        return acknowledgement

    def retract(self) -> None:
        """Removes a delivered acknowledgement and flushes the directory entry.

        Nothing is removed if no acknowledgement is staged.
        """
        self.pending.unlink(missing_ok=True)
        durability.disk.flush(self.pending.parent)

    def commit(self, batch: timeline.Batch) -> evidence.Settlement:
        """Atomically publishes a processed batch's IDs and checkpoint.

        Args:
            batch: The processed batch.

        Returns:
            The state now committed. When every event of the batch is already
            committed and its checkpoint is not ahead of the current one, the
            current state is returned and nothing is written.

        Raises:
            IncrementalError: If the batch belongs to another source (code
                "batch_source_mismatch"), or its checkpoint sequence is behind
                the committed one (code "checkpoint_regression"), or the
                stored state belongs to another source.
        """
        if batch.identity != self.identity:
            logger.debug("the batch does not match the ingestion ledger")
            raise timeline.IncrementalError(
                "batch_source_mismatch",
                "batch does not match ingestion ledger",
                self.identity,
                {"batch_source_identity": batch.identity},
            )
        with self.lock():
            current = self.load()
            if (
                set(batch.identities) <= set(current.seen)
                and batch.checkpoint.sequence <= current.checkpoint.sequence
            ):
                logger.debug("the batch is already committed")
                return current
            if batch.checkpoint.sequence < current.checkpoint.sequence:
                logger.debug(
                    "batch checkpoint %d is behind committed %d",
                    batch.checkpoint.sequence,
                    current.checkpoint.sequence,
                )
                raise timeline.IncrementalError(
                    "checkpoint_regression",
                    "batch checkpoint moves backwards",
                    self.identity,
                    {
                        "current": current.checkpoint.encode(),
                        "candidate": batch.checkpoint.encode(),
                    },
                )
            state = evidence.Settlement(
                checkpoint=batch.checkpoint,
                seen=tuple(sorted(set(current.seen) | set(batch.identities))),
            )
            self.write(state)
            logger.info(
                "committed %d events through sequence %d",
                len(batch.events),
                state.checkpoint.sequence,
            )
            return state

    def finalize(
        self,
        events: Iterable[timeline.Event],
        writer: Callable[[tuple[timeline.Event, ...]], None],
        acknowledgement: evidence.Acknowledgement | None = None,
    ) -> evidence.Ack:
        """Writes unseen events and commit their IDs under one ledger lock.

        The writer receives only events not already present in the durable
        ledger. If it raises, the ledger is unchanged and the caller may
        retry. A process crash after the writer succeeds but before the
        ledger replacement can cause a replay; external writers must accept
        ``event_id`` as an idempotency key. This is an at-least-once boundary,
        not a claim of distributed exactly-once delivery.

        Args:
            events: Events to commit; processed in sequence then identity
                order.
            writer: Callable receiving the tuple of unseen events. It is not
                called when every event is already committed.
            acknowledgement: Acknowledgement to stage, or None. It is staged,
                rebound to the resulting checkpoint, only if it lists at
                least one event identity.

        Returns:
            A receipt listing the sorted identities accepted and the sorted
            identities skipped as duplicates (including repeats within
            `events`), and the resulting checkpoint: advanced to the highest
            sequence and latest event time when anything was accepted,
            otherwise the unchanged current checkpoint.

        Raises:
            TypeError: If `events` holds something other than Event
                values or `writer` is not callable.
            IncrementalError: If the acknowledgement belongs to another source
                (code "acknowledgement_source_mismatch") or the stored state
                belongs to another source.
        """
        records = tuple(events)
        self.admit(records, writer, acknowledgement)
        with self.lock():
            current = self.load()
            accepted, duplicates = current.partition(records)
            identities = tuple(event.identifier for event in accepted)
            checkpoint = current.checkpoint
            if accepted:
                writer(tuple(accepted))
                checkpoint = checkpoint.forward(accepted)
                seen = {*current.seen, *identities}
                self.write(
                    evidence.Settlement(
                        checkpoint=checkpoint, seen=tuple(sorted(seen))
                    )
                )
                logger.info(
                    "finalized %d events through sequence %d",
                    len(accepted),
                    checkpoint.sequence,
                )
            if acknowledgement is not None and acknowledgement.events:
                self.earmark(
                    dataclasses.replace(acknowledgement, checkpoint=checkpoint)
                )
            return evidence.Ack(
                identity=self.identity,
                accepted=tuple(sorted(identities)),
                duplicates=tuple(sorted(duplicates)),
                checkpoint=checkpoint,
            )
