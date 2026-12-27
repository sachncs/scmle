"""A durable writer coordinated with an external acknowledgement."""

from collections.abc import Callable
import logging

import pandas

from scmle.contracts import errors
from scmle.data.readers.streaming import failure
from scmle.data.readers.streaming import feed
from scmle.data.readers.streaming import journal
from scmle.data.readers.streaming import transaction

logger = logging.getLogger(__name__)


class Consumer:
    """Coordinate a durable writer with an explicit external ack callback.

    Attributes:
        ledger: The ledger holding the durable state.
        group: Non-empty name of the consumer group.
        writer: Callable receiving a batch's frame and batch identity.
        acknowledge: Callable that delivers an acknowledgement to the
            transport.
    """

    def __init__(
        self,
        ledger: journal.Journal,
        group: str,
        writer: Callable[[pandas.DataFrame, str], None],
        acknowledge: Callable[[transaction.Acknowledgement], None],
    ) -> None:
        """Initializes a transport-neutral consumer boundary.

        Args:
            ledger: The ledger holding the durable state.
            group: Non-empty name of the consumer group.
            writer: Callable receiving a batch's frame and batch identity.
            acknowledge: Callable that delivers an acknowledgement to the
                transport.

        Raises:
            InputError: If `group` is blank.
            KindError: If `writer` or `acknowledge` is not callable.
        """
        if not group.strip():
            logger.debug("refused a blank consumer group")
            raise errors.InputError("consumer_group must not be empty")
        callbacks: tuple[object, object] = (writer, acknowledge)
        if not all(callable(callback) for callback in callbacks):
            logger.debug("refused a consumer whose callbacks are not callable")
            raise errors.KindError("writer and acknowledge must be callable")
        self.ledger = ledger
        self.group = group
        self.writer = writer
        self.acknowledge = acknowledge

    def handoff(self) -> str | None:
        """Delivers and clears one staged acknowledgement after restart.

        Returns:
            The batch identity of the acknowledgement delivered, or None if
            none was staged.

        Raises:
            StreamingError: If the staged acknowledgement belongs to another
                consumer group, or the acknowledge callback raises (the
                staged record is kept for retry).
        """
        pending = self.ledger.reclaim()
        if pending is None:
            return None
        if pending.consumer != self.group:
            logger.debug("the staged acknowledgement is for another group")
            raise failure.StreamingError(
                "consumer_group_mismatch",
                "pending acknowledgement belongs to another consumer group",
                self.ledger.source.identify(),
                {"pending_consumer_group": pending.consumer},
            )
        try:
            self.acknowledge(pending)
        except Exception as error:
            logger.debug(
                "the acknowledge callback failed; the record is kept",
                exc_info=True,
            )
            raise failure.StreamingError(
                "acknowledgement_failed",
                "external acknowledgement failed; retry is required",
                self.ledger.source.identify(),
                {"batch_id": pending.batch},
            ) from error
        self.ledger.retract()
        logger.info("delivered a staged acknowledgement")
        return pending.batch

    def consume(
        self,
        rows: int = feed.BATCH_ROWS,
        column: str | None = None,
    ) -> transaction.Receipt:
        """Commits one batch and acknowledges it only after durable state.

        A previously staged acknowledgement is delivered first. Failures from
        reading, committing and delivering propagate unchanged.

        Args:
            rows: Maximum number of rows in the batch.
            column: Column whose greatest timestamp is tracked as the
                watermark.

        Returns:
            The receipt of the ledger commit.
        """
        self.handoff()
        batch = self.ledger.read(rows, column)
        acknowledgement = transaction.Acknowledgement(
            source=batch.identity,
            consumer=self.group,
            batch=batch.key,
            checkpoint=batch.checkpoint,
        )
        receipt = self.ledger.finalize(batch, self.writer, acknowledgement)
        self.handoff()
        return receipt
