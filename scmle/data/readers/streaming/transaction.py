"""Acknowledgements, sink receipts and the durable commit state."""

import abc
from collections.abc import Mapping
import dataclasses
import logging
from typing import Any
from typing import ClassVar
from typing import Self

from scmle.contracts import errors
from scmle.contracts import records
from scmle.data.readers.streaming import failure
from scmle.data.readers.streaming import progress

logger = logging.getLogger(__name__)

STREAM_STATE_SCHEMA = 3
STREAM_ACKNOWLEDGEMENT_SCHEMA = 2
STREAM_TRANSACTION_SCHEMA = 2


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Acknowledgement:
    """Durable evidence awaiting delivery to an external transport.

    Attributes:
        source: Identity of the source.
        consumer: Consumer group the acknowledgement is for.
        batch: Identity of the acknowledged batch.
        checkpoint: Checkpoint reached once the batch is committed.
        migrations: The record's version steps, oldest first.
    """

    migrations: ClassVar[tuple[records.Migration, ...]] = (
        records.Nested(
            renames={
                "source_identity": "source",
                "consumer_group": "consumer",
                "batch_id": "batch",
            },
            parts={"checkpoint": progress.Checkpoint.migrations[0]},
        ),
    )

    source: str
    consumer: str
    batch: str
    checkpoint: progress.Checkpoint

    def __post_init__(self) -> None:
        """Validates acknowledgement identity and checkpoint binding.

        Raises:
            InputError: If the source identity or consumer group is blank, the
                batch identity does not start with "batch_", or the checkpoint
                belongs to another source.
        """
        if not self.source.strip():
            logger.debug("source must not be empty")
            raise errors.InputError("source must not be empty")
        if not self.consumer.strip():
            logger.debug("consumer must not be empty")
            raise errors.InputError("consumer must not be empty")
        if not self.batch.startswith("batch_"):
            logger.debug("batch must be a streaming batch identity")
            raise errors.InputError("batch must be a streaming batch identity")
        if self.checkpoint.source != self.source:
            logger.debug("acknowledgement and checkpoint sources differ")
            raise errors.InputError(
                "acknowledgement and checkpoint sources differ"
            )

    def encode(self) -> dict[str, Any]:
        """Returns JSON-compatible acknowledgement evidence.

        Returns:
            A dictionary holding the schema version and the four fields.
        """
        return {
            "schema_version": STREAM_ACKNOWLEDGEMENT_SCHEMA,
            "source": self.source,
            "consumer": self.consumer,
            "batch": self.batch,
            "checkpoint": self.checkpoint.encode(),
        }

    @classmethod
    def decode(cls, record: Mapping[str, Any]) -> Self:
        """Rebuilds a pending acknowledgement from durable JSON.

        A version-1 record is migrated first.

        Args:
            record: Mapping in the form produced by `encode`.

        Returns:
            The acknowledgement described by `record`.

        Raises:
            InputError: If the record's schema version is missing or newer
                than this build.
        """
        if not isinstance(record.get("schema_version"), int):
            logger.debug("unsupported streaming acknowledgement schema")
            raise errors.InputError(
                "unsupported streaming acknowledgement schema"
            )
        layout = records.History(cls.migrations, "Acknowledgement").load(record)
        return cls(
            source=str(layout["source"]),
            consumer=str(layout["consumer"]),
            batch=str(layout["batch"]),
            checkpoint=progress.Checkpoint.decode(layout["checkpoint"]),
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Voucher:
    """A transport-neutral receipt bound to one streaming batch.

    A voucher carries no version of its own: the `Commitment` that holds it
    is versioned and applies `migrations` to it.

    Attributes:
        source: Identity of the source.
        batch: Identity of the committed batch.
        checkpoint: Checkpoint reached by the commit.
        receipt: Opaque, non-empty receipt text issued by the sink.
        migrations: The voucher's layout steps, applied by its holder.
    """

    migrations: ClassVar[tuple[records.Migration, ...]] = (
        records.Nested(
            renames={"source_identity": "source", "batch_id": "batch"},
            parts={"checkpoint": progress.Checkpoint.migrations[0]},
        ),
    )

    source: str
    batch: str
    checkpoint: progress.Checkpoint
    receipt: str

    def __post_init__(self) -> None:
        """Validates the receipt's basic identities and checkpoint source.

        Raises:
            InputError: If the source identity or receipt text is blank, the
                batch identity does not start with "batch_", or the checkpoint
                belongs to another source.
        """
        if not self.source.strip():
            logger.debug("source must not be empty")
            raise errors.InputError("source must not be empty")
        if not self.batch.startswith("batch_"):
            logger.debug("batch must be a streaming batch identity")
            raise errors.InputError("batch must be a streaming batch identity")
        if not self.receipt.strip():
            logger.debug("receipt must not be empty")
            raise errors.InputError("receipt must not be empty")
        if self.checkpoint.source != self.source:
            logger.debug("receipt and checkpoint sources differ")
            raise errors.InputError("receipt and checkpoint sources differ")

    def encode(self) -> dict[str, Any]:
        """Returns JSON-compatible sink receipt evidence.

        Returns:
            A dictionary with the four receipt fields.
        """
        return {
            "source": self.source,
            "batch": self.batch,
            "checkpoint": self.checkpoint.encode(),
            "receipt": self.receipt,
        }

    @classmethod
    def decode(cls, record: Mapping[str, Any]) -> Self:
        """Rebuilds a sink receipt from durable JSON.

        Args:
            record: Mapping in the form produced by `encode`.

        Returns:
            The receipt described by `record`.
        """
        return cls(
            source=str(record["source"]),
            batch=str(record["batch"]),
            checkpoint=progress.Checkpoint.decode(record["checkpoint"]),
            receipt=str(record["receipt"]),
        )


class Sink(abc.ABC):
    """Caller-owned sink contract for an idempotent streaming commit.

    A sink must commit or deduplicate the supplied ``batch_id`` and return a
    receipt containing the exact source, batch, and checkpoint identities. The
    ledger atomically records that receipt with checkpoint acknowledgement in
    its local JSON state, but this contract does not provide a broker
    transaction or distributed exactly-once delivery.
    """

    @abc.abstractmethod
    def commit(self, batch: progress.Batch) -> Voucher:
        """Commits one batch and returns its transport-owned receipt.

        Args:
            batch: The batch to commit; implementations deduplicate on
                `batch.key`.

        Returns:
            A receipt carrying the batch's source, batch and checkpoint
            identities.
        """


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Commitment:
    """Durable binding of a sink receipt and checkpoint acknowledgement.

    Attributes:
        source: Identity of the source.
        batch: Identity of the committed batch.
        receipt: Receipt issued by the sink for the batch.
        acknowledgement: Acknowledgement bound to the batch; it carries its
            own schema version.
        migrations: The record's version steps, oldest first.
    """

    migrations: ClassVar[tuple[records.Migration, ...]] = (
        records.Nested(
            renames={
                "source_identity": "source",
                "batch_id": "batch",
                "sink_receipt": "receipt",
            },
            parts={"receipt": Voucher.migrations[0]},
        ),
    )

    source: str
    batch: str
    receipt: Voucher
    acknowledgement: Acknowledgement

    def __post_init__(self) -> None:
        """Validates all identities in one durable transaction record.

        Raises:
            InputError: If the receipt or acknowledgement differs from the
                evidence in source or batch, or their checkpoints differ.
        """
        if self.receipt.source != self.source:
            logger.debug("evidence and sink receipt sources differ")
            raise errors.InputError("evidence and sink receipt sources differ")
        if self.acknowledgement.source != self.source:
            logger.debug("evidence and acknowledgement sources differ")
            raise errors.InputError(
                "evidence and acknowledgement sources differ"
            )
        if self.receipt.batch != self.batch:
            logger.debug("evidence and sink receipt batches differ")
            raise errors.InputError("evidence and sink receipt batches differ")
        if self.acknowledgement.batch != self.batch:
            logger.debug("evidence and acknowledgement batches differ")
            raise errors.InputError(
                "evidence and acknowledgement batches differ"
            )
        if self.receipt.checkpoint != self.acknowledgement.checkpoint:
            logger.debug("sink receipt and acknowledgement checkpoints differ")
            raise errors.InputError(
                "sink receipt and acknowledgement checkpoints differ"
            )

    def encode(self) -> dict[str, Any]:
        """Returns JSON-compatible transaction evidence.

        Returns:
            A dictionary holding the schema version and the nested records.
        """
        return {
            "schema_version": STREAM_TRANSACTION_SCHEMA,
            "source": self.source,
            "batch": self.batch,
            "receipt": self.receipt.encode(),
            "acknowledgement": self.acknowledgement.encode(),
        }

    @classmethod
    def decode(cls, record: Mapping[str, Any]) -> Self:
        """Rebuilds transaction evidence from durable JSON.

        A version-1 record is migrated first; its acknowledgement carries
        its own version and migrates itself.

        Args:
            record: Mapping in the form produced by `encode`.

        Returns:
            The evidence described by `record`.

        Raises:
            InputError: If the record's schema version is missing or newer
                than this build.
        """
        if not isinstance(record.get("schema_version"), int):
            logger.debug("unsupported streaming transaction schema")
            raise errors.InputError("unsupported streaming transaction schema")
        layout = records.History(cls.migrations, "Commitment").load(record)
        return cls(
            source=str(layout["source"]),
            batch=str(layout["batch"]),
            receipt=Voucher.decode(layout["receipt"]),
            acknowledgement=Acknowledgement.decode(layout["acknowledgement"]),
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Settlement:
    """Durable idempotency and checkpoint state for one source snapshot.

    Attributes:
        checkpoint: Position after the last committed batch.
        committed: Identities of all committed batches, sorted and unique.
        commitments: Evidence for committed batches, sorted by batch
            identity; may cover only some committed batches. Each carries
            its own schema version.
        migrations: The record's version steps, oldest first. Version 2
            added the commitments (a version-1 state has none).
    """

    migrations: ClassVar[tuple[records.Migration, ...]] = (
        records.Migration(),
        records.Nested(
            renames={
                "committed_batch_ids": "committed",
                "transaction_evidence": "commitments",
            },
            parts={"checkpoint": progress.Checkpoint.migrations[0]},
        ),
    )

    checkpoint: progress.Checkpoint
    committed: tuple[str, ...] = ()
    commitments: tuple[Commitment, ...] = ()

    def __post_init__(self) -> None:
        """Validates deterministic committed batch identities.

        Raises:
            InputError: If the committed identities or the evidence are not
                sorted and unique, or evidence names a batch that is not
                committed.
        """
        if tuple(sorted(set(self.committed))) != self.committed:
            logger.debug("committed must be sorted and unique")
            raise errors.InputError("committed must be sorted and unique")
        batches = tuple(evidence.batch for evidence in self.commitments)
        if tuple(sorted(set(batches))) != batches:
            logger.debug("commitments must be sorted by batch")
            raise errors.InputError("commitments must be sorted by batch")
        if not set(batches).issubset(self.committed):
            logger.debug("transaction evidence must identify committed batches")
            raise errors.InputError(
                "transaction evidence must identify committed batches"
            )

    def encode(self) -> dict[str, Any]:
        """Returns JSON-compatible durable state.

        Returns:
            A dictionary holding the schema version, checkpoint, committed
            batch identities and transaction evidence.
        """
        return {
            "schema_version": STREAM_STATE_SCHEMA,
            "checkpoint": self.checkpoint.encode(),
            "committed": list(self.committed),
            "commitments": [evidence.encode() for evidence in self.commitments],
        }

    @classmethod
    def decode(cls, record: Mapping[str, Any]) -> Self:
        """Rebuilds state from durable JSON.

        Args:
            record: Mapping in the form produced by `encode`. A state stored
                at an older schema version is migrated first.

        Returns:
            The state described by `record`.

        Raises:
            InputError: If the record's schema version is missing or newer
                than this build.
        """
        if not isinstance(record.get("schema_version"), int):
            logger.debug("unsupported streaming state schema")
            raise errors.InputError("unsupported streaming state schema")
        layout = records.History(cls.migrations, "Settlement").load(record)
        return cls(
            checkpoint=progress.Checkpoint.decode(layout["checkpoint"]),
            committed=tuple(str(value) for value in layout["committed"]),
            commitments=tuple(
                Commitment.decode(value)
                for value in layout.get("commitments", [])
            ),
        )

    def adjoin(self, batch: progress.Batch, identity: str) -> None:
        """Rejects a new batch that does not start at the durable checkpoint.

        Args:
            batch: The batch about to be committed.
            identity: Identity of the source, named in the failure.

        Raises:
            StreamingError: With code "checkpoint_mismatch" if the batch
                starts elsewhere.
        """
        if batch.offset != self.checkpoint.offset:
            logger.debug(
                "refused a batch at offset %d against checkpoint %d",
                batch.offset,
                self.checkpoint.offset,
            )
            raise failure.StreamingError(
                "checkpoint_mismatch",
                "batch does not start at the durable checkpoint",
                identity,
                {
                    "batch_start_offset": batch.offset,
                    "checkpoint_offset": self.checkpoint.offset,
                },
            )

    def replay(
        self,
        batch: progress.Batch,
        acknowledgement: Acknowledgement,
        identity: str,
    ) -> "Receipt | None":
        """Answers a retried transactional commit from the stored evidence.

        Args:
            batch: The batch being committed.
            acknowledgement: The acknowledgement the caller binds to it.
            identity: Identity of the source, named in a failure.

        Returns:
            A receipt with `duplicate` set and the stored evidence when the
            batch was committed with an equal acknowledgement, or None when
            the batch has not been committed.

        Raises:
            StreamingError: If the batch is bound to another acknowledgement,
                or it is recorded as committed without transaction evidence.
        """
        evidence = next(
            (item for item in self.commitments if item.batch == batch.key),
            None,
        )
        if evidence is not None:
            if evidence.acknowledgement != acknowledgement:
                logger.debug("refused a batch bound to another acknowledgement")
                raise failure.StreamingError(
                    "acknowledgement_mismatch",
                    "batch is already bound to another acknowledgement",
                    identity,
                    {},
                )
            logger.info("answered a retried commit from stored evidence")
            return Receipt(
                identity=batch.identity,
                batch=batch.key,
                accepted=False,
                duplicate=True,
                checkpoint=evidence.acknowledgement.checkpoint,
                receipt=evidence.receipt,
                acknowledgement=evidence.acknowledgement,
            )
        if batch.key in self.committed:
            logger.debug("a committed batch has no transaction evidence")
            raise failure.StreamingError(
                "transaction_evidence_missing",
                "batch was committed without transactional evidence",
                identity,
                {},
            )
        return None

    def settle(
        self, batch: progress.Batch, evidence: Commitment | None = None
    ) -> Self:
        """Returns the durable state once a batch is committed.

        Args:
            batch: The committed batch.
            evidence: Transaction evidence for the batch, or None to keep the
                current evidence unchanged.

        Returns:
            The state at the batch's next checkpoint with the batch identity
            added, and the evidence added in batch identity order.
        """
        recorded = self.commitments
        if evidence is not None:
            recorded = tuple(
                sorted((*recorded, evidence), key=lambda item: item.batch)
            )
        return type(self)(
            checkpoint=batch.checkpoint,
            committed=tuple(sorted((*self.committed, batch.key))),
            commitments=recorded,
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Receipt:
    """Evidence from one idempotent streaming commit attempt.

    Attributes:
        identity: Identity of the source.
        batch: Identity of the batch.
        accepted: True if this call committed the batch.
        duplicate: True if the batch had already been committed.
        checkpoint: Checkpoint after the batch.
        receipt: Receipt issued by the sink, when one is involved.
        acknowledgement: Acknowledgement bound to the batch, when one is
            involved.
    """

    identity: str
    batch: str
    accepted: bool
    duplicate: bool
    checkpoint: progress.Checkpoint
    receipt: Voucher | None = None
    acknowledgement: Acknowledgement | None = None

    def __post_init__(self) -> None:
        """Validates mutually exclusive commit classification.

        Raises:
            InputError: If `accepted` and `duplicate` are equal, or the
                checkpoint, sink receipt or acknowledgement does not match the
                commit.
        """
        if self.accepted == self.duplicate:
            logger.debug("a commit must be accepted or duplicate")
            raise errors.InputError("a commit must be accepted or duplicate")
        if self.checkpoint.source != self.identity:
            logger.debug("receipt and checkpoint sources differ")
            raise errors.InputError("receipt and checkpoint sources differ")
        if self.receipt is not None and (
            self.receipt.source != self.identity
            or self.receipt.batch != self.batch
            or self.receipt.checkpoint != self.checkpoint
        ):
            logger.debug("receipt does not match the commit")
            raise errors.InputError("receipt does not match the commit")
        if self.acknowledgement is not None and (
            self.acknowledgement.source != self.identity
            or self.acknowledgement.batch != self.batch
            or self.acknowledgement.checkpoint != self.checkpoint
        ):
            logger.debug("acknowledgement does not match the commit")
            raise errors.InputError("acknowledgement does not match the commit")
