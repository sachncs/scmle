"""The atomic local ledger that commits streaming batches once."""

from collections.abc import Callable
import dataclasses
import logging

import pandas

from scmle.contracts import errors
from scmle.data.readers.streaming import archive
from scmle.data.readers.streaming import failure
from scmle.data.readers.streaming import progress
from scmle.data.readers.streaming import transaction

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Journal(archive.Archive):
    """Atomic local ledger for replay-safe streaming evidence.

    This ledger provides a durable idempotency boundary for a caller-owned
    writer and a durable acknowledgement retry record for a caller-owned
    transport callback. It does not provide broker transactions or distributed
    exactly-once delivery; external sinks and transports must honor the batch
    idempotency key themselves.

    Attributes:
        path: JSON file holding the durable state.
        source: The chunked source being consumed.
    """

    def commit(
        self,
        batch: progress.Batch,
        sink: transaction.Sink,
        acknowledgement: transaction.Acknowledgement,
    ) -> transaction.Receipt:
        """Commits a batch and atomically persists its receipt evidence.

        The sink is caller-owned and must deduplicate ``batch.key`` when
        a process fails after the sink commit but before this local JSON state
        is replaced. A matching retry is handled without calling the sink a
        second time. This local transaction binds evidence atomically within
        the ledger only; it is not a broker transaction or a distributed
        exactly-once guarantee. Exceptions raised by the sink propagate and
        leave the state unchanged.

        Args:
            batch: The batch to commit; it must start at the durable
                checkpoint.
            sink: Caller-owned sink that commits the batch.
            acknowledgement: Acknowledgement to bind to the batch; it must
                match the batch's source, identity and next checkpoint.

        Returns:
            A receipt with `accepted` set after a new commit, or with
            `duplicate` set and the stored evidence when the batch was already
            committed with an equal acknowledgement.

        Raises:
            KindError: If `sink` is not a Sink or
                `acknowledgement` is not a Acknowledgement.
            StreamingError: If the batch, acknowledgement or sink receipt does
                not match the source and snapshot, the batch is bound to a
                different acknowledgement, the batch is recorded as committed
                without evidence, the batch does not start at the durable
                checkpoint, or the sink returns something other than a
                Voucher.
        """
        if not isinstance(sink, transaction.Sink):
            logger.debug("refused a sink that does not implement Sink")
            raise errors.KindError("sink must implement Sink")
        if not isinstance(acknowledgement, transaction.Acknowledgement):
            logger.debug("refused an acknowledgement of another kind")
            raise errors.KindError("acknowledgement must be Acknowledgement")
        self.validate(batch)
        self.vouch(batch, acknowledgement)
        with self.lock():
            current = self.load()
            identity = self.source.identify()
            duplicate = current.replay(batch, acknowledgement, identity)
            if duplicate is not None:
                return duplicate
            current.adjoin(batch, identity)
            return self.deliver(current, batch, sink, acknowledgement)

    def deliver(
        self,
        current: transaction.Settlement,
        batch: progress.Batch,
        sink: transaction.Sink,
        acknowledgement: transaction.Acknowledgement,
    ) -> transaction.Receipt:
        """Commits a new batch to the sink and records the evidence.

        The caller holds the ledger lock and has checked that the batch is new
        and starts at the durable checkpoint.

        Args:
            current: The durable state read under the lock.
            batch: The batch to commit.
            sink: Caller-owned sink that commits the batch.
            acknowledgement: Acknowledgement bound to the batch.

        Returns:
            A receipt with `accepted` set, the sink receipt and the
            acknowledgement.

        Raises:
            StreamingError: If the sink returns something other than a
                Voucher, or a receipt for another source, batch or
                checkpoint.
        """
        voucher = sink.commit(batch)
        if not isinstance(voucher, transaction.Voucher):
            logger.debug("the sink returned an invalid receipt")
            raise failure.StreamingError(
                "invalid_sink_receipt",
                "transactional sink returned an invalid receipt",
                self.source.identify(),
                {"type": type(voucher).__name__},
            )
        self.attest(batch, voucher)
        evidence = transaction.Commitment(
            source=batch.identity,
            batch=batch.key,
            receipt=voucher,
            acknowledgement=acknowledgement,
        )
        self.write(current.settle(batch, evidence))
        logger.info("committed batch at offset %d to the sink", batch.offset)
        return transaction.Receipt(
            identity=batch.identity,
            batch=batch.key,
            accepted=True,
            duplicate=False,
            checkpoint=batch.checkpoint,
            receipt=voucher,
            acknowledgement=acknowledgement,
        )

    def admit(
        self,
        batch: progress.Batch,
        writer: object,
        acknowledgement: transaction.Acknowledgement | None,
    ) -> None:
        """Checks what `finalize` is given before it takes the lock.

        Args:
            batch: The batch to commit.
            writer: The sink writer.
            acknowledgement: The acknowledgement to stage, or None.

        Raises:
            KindError: If `writer` is not callable.
            StreamingError: If the batch or acknowledgement does not match
                the source, snapshot or batch.
        """
        if not callable(writer):
            logger.debug("refused a writer that is not callable")
            raise errors.KindError("writer must be callable")
        self.validate(batch)
        if acknowledgement is not None and (
            acknowledgement.source != batch.identity
            or acknowledgement.batch != batch.key
        ):
            logger.debug("refused an acknowledgement of another batch")
            raise failure.StreamingError(
                "acknowledgement_batch_mismatch",
                "acknowledgement does not match the batch",
                self.source.identify(),
                {},
            )

    def finalize(
        self,
        batch: progress.Batch,
        writer: Callable[[pandas.DataFrame, str], None],
        acknowledgement: transaction.Acknowledgement | None = None,
    ) -> transaction.Receipt:
        """Commits a batch once and stages its external acknowledgement.

        The writer receives the stable batch idempotency key. If it succeeds
        and the process fails before the local state replacement, a retry can
        replay the writer; the sink must deduplicate that key. This is an
        explicit at-least-once seam, not a broker SDK exactly-once claim.
        Exceptions raised by the writer propagate and leave the state
        unchanged.

        Args:
            batch: The batch to commit; it must start at the durable
                checkpoint unless it is already committed.
            writer: Callable receiving the batch's frame and its batch
                identity.
            acknowledgement: Acknowledgement to stage for delivery, or None.
                Its source and batch identity must match the batch's. It is
                staged with the batch's next checkpoint.

        Returns:
            A receipt with `accepted` set after a new commit. When the batch
            was already committed, a receipt with `duplicate` set and the
            current checkpoint; the writer is not called again.

        Raises:
            KindError: If `writer` is not callable.
            StreamingError: If the batch or acknowledgement does not match the
                source, snapshot or batch, or a new batch does not start at
                the durable checkpoint.
        """
        self.admit(batch, writer, acknowledgement)
        with self.lock():
            current = self.load()
            if batch.key in current.committed:
                if acknowledgement is not None:
                    self.earmark(acknowledgement)
                logger.info(
                    "batch at offset %d is already committed", batch.offset
                )
                return transaction.Receipt(
                    identity=batch.identity,
                    batch=batch.key,
                    accepted=False,
                    duplicate=True,
                    checkpoint=current.checkpoint,
                )
            current.adjoin(batch, self.source.identify())
            writer(batch.frame, batch.key)
            self.write(current.settle(batch))
            if acknowledgement is not None:
                self.earmark(
                    dataclasses.replace(
                        acknowledgement, checkpoint=batch.checkpoint
                    )
                )
            logger.info("committed batch at offset %d", batch.offset)
            return transaction.Receipt(
                identity=batch.identity,
                batch=batch.key,
                accepted=True,
                duplicate=False,
                checkpoint=batch.checkpoint,
            )
