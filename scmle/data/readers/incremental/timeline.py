"""Events, their committed checkpoint and the batches that advance it."""

import abc
from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
import datetime
import enum
import logging
from typing import Any
from typing import ClassVar
from typing import Self

from scmle.contracts import errors
from scmle.contracts import records

logger = logging.getLogger(__name__)


class IncrementalError(errors.DataError):
    """A source cannot safely advance its incremental state.

    Attributes:
        code: Short machine-readable failure code.
        uri: URI (or source identity) of the source involved.
        details: Evidence mapping holding `code`, `uri` and any
            extra detail supplied.
    """

    def __init__(
        self,
        code: str,
        message: str,
        uri: str,
        details: Mapping[str, Any] | None = None,
    ) -> None:
        """Initializes a structured incremental-ingestion failure.

        Args:
            code: Short machine-readable failure code.
            message: Human-readable description of the failure.
            uri: URI (or source identity) of the source involved.
            details: Extra evidence merged into `details` after the code and
                source URI.
        """
        self.code = code
        self.uri = uri
        self.details = {
            "code": code,
            "source_uri": uri,
            **dict(details or {}),
        }
        super().__init__(message, self.details)


class Lateness(enum.StrEnum):
    """Action for an event older than the committed sequence checkpoint.

    Attributes:
        ACCEPT: Keep the event and select it like any other.
        DROP: Discard the event, reporting its identity as late.
        REJECT: Raise an error when such an event is found.
    """

    ACCEPT = "accept"
    DROP = "drop"
    REJECT = "reject"


@dataclasses.dataclass(frozen=True, slots=True)
class Event:
    """One immutable event from an incremental source.

    Attributes:
        identifier: Non-empty, stable identity of the event.
        sequence: Positive integer giving the event's position in the
            source's order.
        occurred: Time the event occurred, as a timezone-aware ISO-8601
            string.
        payload: The event's content; copied into a plain dict on
            construction.
        ingested: Time the system recorded the event, as a timezone-aware
            ISO-8601 string; empty when the source does not report it.
        migrations: The event record's version steps, oldest first.
    """

    migrations: ClassVar[tuple[records.Migration, ...]] = (
        records.Migration(
            renames={
                "event_id": "identifier",
                "event_time": "occurred",
                "ingest_time": "ingested",
            }
        ),
    )

    identifier: str
    sequence: int
    occurred: str
    payload: Mapping[str, Any]
    ingested: str = ""

    def __post_init__(self) -> None:
        """Validates event identity, ordering, time, and payload shape.

        ``ingested`` is when the system recorded the event (transaction
        time). It is empty when the source does not report it; a point-in-
        time reader must then fall back to ``occurred`` plus a declared
        delay and say so.

        Raises:
            ValueError: If the event identity is blank, the sequence is below
                one, or a timestamp is not timezone-aware ISO-8601.
            TypeError: If the sequence is not an integer or the payload is not
                a mapping.
        """
        identifier: object = self.identifier
        if not isinstance(identifier, str) or not identifier.strip():
            logger.debug("an event has no identifier")
            raise errors.InputError("identifier must not be empty")
        if isinstance(self.sequence, bool) or not isinstance(
            self.sequence, int
        ):
            logger.debug("an event sequence is not an integer")
            raise errors.KindError("sequence must be an integer")
        if self.sequence < 1:
            logger.debug("an event sequence is below one")
            raise errors.InputError("sequence must be a positive integer")
        self.parse(self.occurred, "occurred")
        if self.ingested:
            self.parse(self.ingested, "ingested")
        if not isinstance(self.payload, Mapping):
            logger.debug("an event payload is not a mapping")
            raise errors.KindError("payload must be a mapping")
        object.__setattr__(self, "payload", dict(self.payload))

    @staticmethod
    def parse(value: str, field: str) -> datetime.datetime:
        """Parses a timezone-aware ISO-8601 timestamp.

        Args:
            value: ISO-8601 timestamp; a trailing "Z" means UTC.
            field: Name used in the error message.

        Returns:
            The timestamp converted to UTC.

        Raises:
            InputError: If `value` is not a non-blank string, is not
                ISO-8601, or carries no timezone.
        """
        candidate: object = value
        if not isinstance(candidate, str) or not candidate.strip():
            logger.debug("timestamp %s is empty", field)
            raise errors.InputError(f"{field} must not be empty")
        try:
            parsed = datetime.datetime.fromisoformat(value)
        except ValueError as error:
            logger.debug("timestamp %s is not ISO-8601", field, exc_info=True)
            raise errors.InputError(f"{field} must be ISO-8601") from error
        if parsed.tzinfo is None:
            logger.debug("timestamp %s has no timezone", field)
            raise errors.InputError(f"{field} must include a timezone")
        return parsed.astimezone(datetime.UTC)

    def encode(self) -> dict[str, Any]:
        """Returns a JSON-compatible event record.

        Returns:
            A dictionary of the schema version and the event's fields;
            `ingested` is included only when it is non-empty.
        """
        record: dict[str, Any] = {
            "schema_version": records.ORIGIN + len(self.migrations),
            "identifier": self.identifier,
            "sequence": self.sequence,
            "occurred": self.occurred,
            "payload": dict(self.payload),
        }
        if self.ingested:
            record["ingested"] = self.ingested
        return record

    @classmethod
    def decode(cls, record: Mapping[str, Any]) -> Self:
        """Rebuilds an event from a persisted record.

        A record without a schema version is a version-1 record and is
        migrated first.

        Args:
            record: Mapping in the form produced by `encode`.

        Returns:
            The event described by `record`.
        """
        layout = records.History(cls.migrations, "Event").load(record)
        return cls(
            identifier=str(layout["identifier"]),
            sequence=int(layout["sequence"]),
            occurred=str(layout["occurred"]),
            payload=dict(layout["payload"]),
            ingested=str(layout.get("ingested", "")),
        )


@dataclasses.dataclass(frozen=True, slots=True)
class Checkpoint:
    """Committed position and watermark for one incremental source.

    A checkpoint carries no version of its own: the record that holds it is
    versioned and applies `migrations` to it.

    Attributes:
        source: Identity of the source.
        sequence: Highest committed event sequence; 0 when nothing has been
            committed.
        watermark: Greatest committed event time as an ISO-8601 string;
            empty when none.
        migrations: The checkpoint's layout steps, applied by its holder.
    """

    migrations: ClassVar[tuple[records.Migration, ...]] = (
        records.Migration(renames={"source_identity": "source"}),
    )

    source: str
    sequence: int = 0
    watermark: str = ""

    def __post_init__(self) -> None:
        """Validates source identity, sequence, and optional watermark.

        Raises:
            InputError: If the source identity is blank, the sequence is
                negative, or the watermark is not timezone-aware ISO-8601.
            KindError: If the sequence is not an integer.
        """
        if not self.source.strip():
            logger.debug("a checkpoint has no source")
            raise errors.InputError("source must not be empty")
        if isinstance(self.sequence, bool) or not isinstance(
            self.sequence, int
        ):
            logger.debug("a checkpoint sequence is not an integer")
            raise errors.KindError("sequence must be an integer")
        if self.sequence < 0:
            logger.debug("a checkpoint sequence is negative")
            raise errors.InputError("sequence must be a non-negative integer")
        if self.watermark:
            Event.parse(self.watermark, "watermark")

    def bind(self, identity: str) -> "Checkpoint":
        """Binds an uninitialized checkpoint to exactly one source.

        Args:
            identity: Identity of the source the checkpoint must belong to.

        Returns:
            This checkpoint, unchanged.

        Raises:
            InputError: If the checkpoint belongs to a different source.
        """
        if self.source != identity:
            logger.debug("a checkpoint belongs to a different source")
            raise errors.InputError("checkpoint belongs to a different source")
        return self

    def horizon(self, events: Sequence[Event]) -> str:
        """Returns the latest of the events' times and this watermark.

        The event times are parsed before the watermark.

        Args:
            events: Events whose times are compared.

        Returns:
            The latest time as an ISO-8601 UTC string, or empty when there are
            no events and no watermark.
        """
        timestamps = [
            Event.parse(event.occurred, "occurred") for event in events
        ]
        if self.watermark:
            timestamps.append(Event.parse(self.watermark, "watermark"))
        latest = max(timestamps, default=None)
        return latest.isoformat() if latest else ""

    def forward(self, events: Sequence[Event]) -> "Checkpoint":
        """Returns the checkpoint after committing events.

        Args:
            events: The newly committed events; not empty.

        Returns:
            A checkpoint for the same source at the highest of its sequence and
            the events' sequences, with the latest of its watermark and the
            events' times.
        """
        return Checkpoint(
            self.source,
            max(self.sequence, *(event.sequence for event in events)),
            self.horizon(events),
        )

    def encode(self) -> dict[str, Any]:
        """Returns a JSON-compatible checkpoint.

        Returns:
            A dictionary with the three checkpoint fields.
        """
        return {
            "source": self.source,
            "sequence": self.sequence,
            "watermark": self.watermark,
        }

    @classmethod
    def decode(cls, record: Mapping[str, Any]) -> Self:
        """Rebuilds a checkpoint from durable state.

        Args:
            record: Mapping in the form produced by `encode`.

        Returns:
            The checkpoint described by `record`.
        """
        return cls(
            source=str(record["source"]),
            sequence=int(record["sequence"]),
            watermark=str(record.get("watermark", "")),
        )


class Policy(abc.ABC):
    """What a source does with an event at or behind its checkpoint.

    Each subclass handles one `Lateness` value and registers itself under
    it, so `choose` finds the policy without a ladder over the values.

    Attributes:
        lateness: The late-data value the subclass handles.
        kinds: Every registered subclass by the value it handles.
    """

    lateness: ClassVar[Lateness]
    kinds: ClassVar[dict[Lateness, type["Policy"]]] = {}

    def __init_subclass__(cls, **keywords: Any) -> None:
        """Registers a subclass under the late-data value it handles.

        Args:
            **keywords: Passed on to `object.__init_subclass__`.
        """
        super().__init_subclass__(**keywords)
        Policy.kinds[cls.lateness] = cls

    @classmethod
    def choose(cls, lateness: Lateness | str) -> "Policy":
        """Returns the policy for a late-data value.

        Args:
            lateness: A `Lateness` value or its plain string.

        Returns:
            A policy of the subclass registered for `lateness`.

        Raises:
            ValueError: If `lateness` names no `Lateness` value.
        """
        return cls.kinds[Lateness(lateness)]()

    @abc.abstractmethod
    def admit(self, event: Event, checkpoint: Checkpoint, uri: str) -> bool:
        """Decides whether a late event is still selected.

        Args:
            event: An event at or behind the checkpoint's sequence.
            checkpoint: The bound checkpoint.
            uri: URI of the source, for the failure evidence.

        Returns:
            True when the event stays eligible, False when it is dropped.
        """


class Accept(Policy):
    """Keeps a late event and selects it like any other."""

    lateness = Lateness.ACCEPT

    def admit(
        self,
        event: Event,  # noqa: ARG002 -- Policy.admit interface
        checkpoint: Checkpoint,  # noqa: ARG002 -- Policy.admit interface
        uri: str,  # noqa: ARG002 -- Policy.admit interface
    ) -> bool:
        """Keeps the late event.

        Args:
            event: The late event.
            checkpoint: The bound checkpoint.
            uri: URI of the source.

        Returns:
            True.
        """
        return True


class Drop(Policy):
    """Discards a late event, which is still reported as late."""

    lateness = Lateness.DROP

    def admit(
        self,
        event: Event,
        checkpoint: Checkpoint,  # noqa: ARG002 -- Policy.admit interface
        uri: str,  # noqa: ARG002 -- Policy.admit interface
    ) -> bool:
        """Drops the late event.

        Args:
            event: The late event.
            checkpoint: The bound checkpoint.
            uri: URI of the source.

        Returns:
            False.
        """
        logger.debug("dropping a late event at sequence %d", event.sequence)
        return False


class Reject(Policy):
    """Fails the read when a late event is found."""

    lateness = Lateness.REJECT

    def admit(self, event: Event, checkpoint: Checkpoint, uri: str) -> bool:
        """Refuses the late event.

        Args:
            event: The late event.
            checkpoint: The bound checkpoint.
            uri: URI of the source.

        Returns:
            Never; it always raises.

        Raises:
            IncrementalError: Always, with code "late_event".
        """
        logger.debug(
            "an event at sequence %d is behind checkpoint %d",
            event.sequence,
            checkpoint.sequence,
        )
        raise IncrementalError(
            "late_event",
            f"event '{event.identifier}' is older than checkpoint",
            uri,
            {
                "event_id": event.identifier,
                "event_sequence": event.sequence,
                "checkpoint_sequence": checkpoint.sequence,
            },
        )


@dataclasses.dataclass(frozen=True, slots=True)
class Batch:
    """Events selected for processing and the checkpoint they can advance.

    Attributes:
        identity: Identity of the source.
        events: The selected events, in the order they were selected.
        checkpoint: The checkpoint to persist once the batch is
            committed.
        duplicates: Sorted, unique identities of events skipped as
            already seen or repeated.
        late: Sorted, unique identities of events at or behind
            the checkpoint's sequence.
        more: Whether eligible events remain beyond the selected ones.
    """

    identity: str
    events: tuple[Event, ...]
    checkpoint: Checkpoint
    duplicates: tuple[str, ...] = ()
    late: tuple[str, ...] = ()
    more: bool = False

    def __post_init__(self) -> None:
        """Validates batch identity and deterministic event collections.

        Raises:
            InputError: If the checkpoint belongs to another source, or the
                duplicate or late identities are not sorted and unique.
            KindError: If `events` holds something other than Event
                values.
        """
        if self.checkpoint.source != self.identity:
            logger.debug("a batch and its checkpoint name different sources")
            raise errors.InputError(
                "batch and checkpoint source identities differ"
            )
        if any(not isinstance(event, Event) for event in self.events):
            logger.debug("a batch holds a value that is not an Event")
            raise errors.KindError("events must contain Event values")
        if tuple(sorted(set(self.duplicates))) != (self.duplicates):
            logger.debug("batch duplicates are not sorted and unique")
            raise errors.InputError(
                "duplicate_event_ids must be sorted and unique"
            )
        if tuple(sorted(set(self.late))) != self.late:
            logger.debug("batch late identities are not sorted and unique")
            raise errors.InputError("late_event_ids must be sorted and unique")

    @property
    def identities(self) -> tuple[str, ...]:
        """The identities of the selected events, in the order of `events`."""
        return tuple(event.identifier for event in self.events)
