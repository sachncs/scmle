"""Commit receipts, acknowledgements and the durable ledger state."""

from collections.abc import Iterable
from collections.abc import Mapping
import dataclasses
import logging
from typing import Any
from typing import ClassVar
from typing import Self

from scmle.contracts import errors
from scmle.contracts import records
from scmle.data.readers.incremental import timeline

logger = logging.getLogger(__name__)

VERSION = 2
# Version 2 of a record holding a checkpoint renamed the checkpoint's keys.
RELOCATION = records.Nested(
    parts={"checkpoint": timeline.Checkpoint.migrations[0]}
)


@dataclasses.dataclass(frozen=True, slots=True)
class Ack:
    """Result of an idempotent sink commit attempt.

    Attributes:
        identity: Identity of the source.
        accepted: Sorted, unique identities of events written by
            this attempt.
        duplicates: Sorted, unique identities of events skipped
            because they were already committed.
        checkpoint: The checkpoint after the attempt.
        migrations: The receipt's version steps, oldest first: version 2
            renames the checkpoint's keys, version 3 writes `source`,
            `accepted` and `duplicates`.
    """

    migrations: ClassVar[tuple[records.Migration, ...]] = (
        RELOCATION,
        records.Migration(
            renames={
                "source_identity": "source",
                "accepted_event_ids": "accepted",
                "duplicate_event_ids": "duplicates",
            }
        ),
    )

    identity: str
    accepted: tuple[str, ...]
    duplicates: tuple[str, ...]
    checkpoint: timeline.Checkpoint

    def __post_init__(self) -> None:
        """Validates deterministic accepted and duplicate identities.

        Raises:
            ValueError: If the source identity is blank, the checkpoint
                belongs to another source, either identity collection is not
                sorted and unique, or the two collections overlap.
        """
        if not self.identity.strip():
            logger.debug("source_identity must not be empty")
            raise errors.InputError("source_identity must not be empty")
        if self.checkpoint.source != self.identity:
            logger.debug("receipt and checkpoint source identities differ")
            raise errors.InputError(
                "receipt and checkpoint source identities differ"
            )
        for name, values in (
            ("accepted_event_ids", self.accepted),
            ("duplicate_event_ids", self.duplicates),
        ):
            if tuple(sorted(set(values))) != values:
                logger.debug("%s must be sorted and unique", name)
                raise errors.InputError(f"{name} must be sorted and unique")
        if set(self.accepted) & set(self.duplicates):
            logger.debug("accepted and duplicate event IDs must be disjoint")
            raise errors.InputError(
                "accepted and duplicate event IDs must be disjoint"
            )

    def encode(self) -> dict[str, Any]:
        """Returns a JSON-compatible commit receipt.

        Returns:
            A dictionary holding the schema version and the receipt fields
            in the version-3 layout.
        """
        return {
            records.KEY: records.ORIGIN + len(self.migrations),
            **self.migrations[-1].upgrade(
                {
                    "source_identity": self.identity,
                    "accepted_event_ids": list(self.accepted),
                    "duplicate_event_ids": list(self.duplicates),
                    "checkpoint": self.checkpoint.encode(),
                }
            ),
        }


@dataclasses.dataclass(frozen=True, slots=True)
class Acknowledgement:
    """Broker acknowledgement prepared after a durable sink commit.

    The transport adapter owns the actual acknowledgement call. This record
    carries the source, consumer group, event identities, and committed
    checkpoint that the adapter must bind to that call. Persisting it before
    delivery lets a restarted consumer retry an acknowledgement without
    re-running the sink writer.

    Attributes:
        source: Identity of the source.
        consumer: Consumer group the acknowledgement is for.
        events: Sorted, unique identities of the events to acknowledge.
        checkpoint: The committed checkpoint the acknowledgement refers to.
        migrations: The record's version steps, oldest first.
    """

    migrations: ClassVar[tuple[records.Migration, ...]] = (
        records.Nested(
            renames={
                "source_identity": "source",
                "consumer_group": "consumer",
                "event_ids": "events",
            },
            parts=RELOCATION.parts,
        ),
    )

    source: str
    consumer: str
    events: tuple[str, ...]
    checkpoint: timeline.Checkpoint

    def __post_init__(self) -> None:
        """Validates the acknowledgement's source and deterministic IDs.

        Raises:
            ValueError: If the source identity or consumer group is blank, the
                event identities are not sorted and unique, or the checkpoint
                belongs to another source.
        """
        if not self.source.strip():
            logger.debug("source must not be empty")
            raise errors.InputError("source must not be empty")
        if not self.consumer.strip():
            logger.debug("consumer must not be empty")
            raise errors.InputError("consumer must not be empty")
        if tuple(sorted(set(self.events))) != self.events:
            logger.debug("events must be sorted and unique")
            raise errors.InputError("events must be sorted and unique")
        if self.checkpoint.source != self.source:
            logger.debug(
                "acknowledgement and checkpoint source identities differ"
            )
            raise errors.InputError(
                "acknowledgement and checkpoint source identities differ"
            )

    def encode(self) -> dict[str, Any]:
        """Returns a JSON-compatible acknowledgement record.

        Returns:
            A dictionary holding the schema version and the four fields.
        """
        return {
            "schema_version": VERSION,
            "source": self.source,
            "consumer": self.consumer,
            "events": list(self.events),
            "checkpoint": self.checkpoint.encode(),
        }

    @classmethod
    def decode(cls, record: Mapping[str, Any]) -> Self:
        """Rebuilds a staged acknowledgement from durable JSON.

        A version-1 record is migrated first.

        Args:
            record: Mapping in the form produced by `encode`.

        Returns:
            The acknowledgement described by `record`.

        Raises:
            ValueError: If the record's schema version is missing or newer
                than this build.
        """
        if not isinstance(record.get("schema_version"), int):
            logger.debug("unsupported acknowledgement schema version")
            raise errors.InputError(
                "unsupported acknowledgement schema version"
            )
        layout = records.History(cls.migrations, "EventAcknowledgement").load(
            record
        )
        return cls(
            source=str(layout["source"]),
            consumer=str(layout["consumer"]),
            events=tuple(str(value) for value in layout["events"]),
            checkpoint=timeline.Checkpoint.decode(layout["checkpoint"]),
        )


@dataclasses.dataclass(frozen=True, slots=True)
class Consumption:
    """Evidence from one durable consume-and-acknowledge cycle.

    Attributes:
        identity: Identity of the source.
        group: Consumer group that ran the cycle.
        receipt: Receipt of the sink commit.
        acknowledged: Sorted, unique identities of the events
            whose acknowledgement was delivered in this cycle.
        migrations: The evidence's version steps, oldest first: version 2
            changed only the nested receipt (versioned on its own), version
            3 writes `source`, `consumer` and `acknowledged`.
    """

    migrations: ClassVar[tuple[records.Migration, ...]] = (
        records.Migration(),
        records.Migration(
            renames={
                "source_identity": "source",
                "consumer_group": "consumer",
                "acknowledged_event_ids": "acknowledged",
            }
        ),
    )

    identity: str
    group: str
    receipt: Ack
    acknowledged: tuple[str, ...]

    def __post_init__(self) -> None:
        """Validates the result's source, group, and acknowledgement IDs.

        Raises:
            ValueError: If the receipt belongs to another source, the consumer
                group is blank, or the acknowledged identities are not sorted
                and unique.
        """
        if self.receipt.identity != self.identity:
            logger.debug("result and receipt source identities differ")
            raise errors.InputError(
                "result and receipt source identities differ"
            )
        if not self.group.strip():
            logger.debug("consumer_group must not be empty")
            raise errors.InputError("consumer_group must not be empty")
        if tuple(sorted(set(self.acknowledged))) != (self.acknowledged):
            logger.debug("acknowledged_event_ids must be sorted and unique")
            raise errors.InputError(
                "acknowledged_event_ids must be sorted and unique"
            )

    def encode(self) -> dict[str, Any]:
        """Returns JSON-compatible consume evidence.

        Returns:
            A dictionary holding the schema version and the result fields
            in the version-3 layout.
        """
        return {
            records.KEY: records.ORIGIN + len(self.migrations),
            **self.migrations[-1].upgrade(
                {
                    "source_identity": self.identity,
                    "consumer_group": self.group,
                    "receipt": self.receipt.encode(),
                    "acknowledged_event_ids": list(self.acknowledged),
                }
            ),
        }


@dataclasses.dataclass(frozen=True, slots=True)
class Settlement:
    """Durable event IDs and checkpoint after an atomic ingestion commit.

    Attributes:
        checkpoint: Position and watermark after the last commit.
        seen: Sorted, unique identities of all committed events.
        migrations: The record's version steps, oldest first.
    """

    migrations: ClassVar[tuple[records.Migration, ...]] = (
        records.Nested(
            renames={"seen_event_ids": "seen"}, parts=RELOCATION.parts
        ),
    )

    checkpoint: timeline.Checkpoint
    seen: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Validates deterministic deduplication state.

        Raises:
            ValueError: If `seen` is not sorted and unique.
        """
        if tuple(sorted(set(self.seen))) != self.seen:
            logger.debug("seen must be sorted and unique")
            raise errors.InputError("seen must be sorted and unique")

    def partition(
        self, events: Iterable[timeline.Event]
    ) -> tuple[list[timeline.Event], set[str]]:
        """Separates unseen events from duplicates in sequence, identity order.

        Args:
            events: Events to commit.

        Returns:
            The unseen events, each identity once, and the identities skipped as
            already committed. A repeat within `events` of an identity accepted
            here is dropped, not reported as a duplicate, so the two results
            stay disjoint.
        """
        committed = set(self.seen)
        known = set(committed)
        duplicates: set[str] = set()
        accepted: list[timeline.Event] = []
        for event in sorted(
            events, key=lambda value: (value.sequence, value.identifier)
        ):
            if event.identifier in committed:
                duplicates.add(event.identifier)
            elif event.identifier not in known:
                known.add(event.identifier)
                accepted.append(event)
        logger.debug(
            "%d events are new and %d already committed",
            len(accepted),
            len(duplicates),
        )
        return accepted, duplicates

    def encode(self) -> dict[str, Any]:
        """Returns durable state as JSON-compatible data.

        Returns:
            A dictionary holding the schema version, checkpoint and seen event
            identities.
        """
        return {
            "schema_version": VERSION,
            "checkpoint": self.checkpoint.encode(),
            "seen": list(self.seen),
        }

    @classmethod
    def decode(cls, record: Mapping[str, Any]) -> Self:
        """Rebuilds committed state from durable JSON.

        A version-1 record is migrated first.

        Args:
            record: Mapping in the form produced by `encode`.

        Returns:
            The state described by `record`.

        Raises:
            ValueError: If the record's schema version is missing or newer
                than this build.
        """
        if not isinstance(record.get("schema_version"), int):
            logger.debug("unsupported incremental state schema version")
            raise errors.InputError(
                "unsupported incremental state schema version"
            )
        layout = records.History(cls.migrations, "Settlement").load(record)
        return cls(
            checkpoint=timeline.Checkpoint.decode(layout["checkpoint"]),
            seen=tuple(str(item) for item in layout["seen"]),
        )
