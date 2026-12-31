"""The streaming transaction records' refusals and their schema loading."""

import pytest

from scmle.contracts import errors
from scmle.data.readers.streaming import progress
from scmle.data.readers.streaming import transaction

SOURCE = "orders"
BATCH = "batch_1"


class TestMutationTransaction:
    """The mutation transaction tests."""

    @staticmethod
    def checkpoint(
        source: str = SOURCE, offset: int = 1
    ) -> progress.Checkpoint:
        return progress.Checkpoint(
            source=source, digests={"snapshot": "a" * 64}, offset=offset
        )

    @staticmethod
    def voucher(**changes) -> transaction.Voucher:
        values = {
            "source": SOURCE,
            "batch": BATCH,
            "checkpoint": TestMutationTransaction.checkpoint(),
            "receipt": "r-1",
        }
        values.update(changes)
        return transaction.Voucher(**values)

    @staticmethod
    def acknowledgement(**changes) -> transaction.Acknowledgement:
        values = {
            "source": SOURCE,
            "consumer": "group",
            "batch": BATCH,
            "checkpoint": TestMutationTransaction.checkpoint(),
        }
        values.update(changes)
        return transaction.Acknowledgement(**values)

    @staticmethod
    def commitment() -> transaction.Commitment:
        return transaction.Commitment(
            source=SOURCE,
            batch=BATCH,
            receipt=TestMutationTransaction.voucher(),
            acknowledgement=TestMutationTransaction.acknowledgement(),
        )

    @staticmethod
    def receipt(**changes) -> transaction.Receipt:
        values = {
            "identity": SOURCE,
            "batch": BATCH,
            "accepted": True,
            "duplicate": False,
            "checkpoint": TestMutationTransaction.checkpoint(),
        }
        values.update(changes)
        return transaction.Receipt(**values)

    def test_a_blank_acknowledgement_source_is_refused(self) -> None:
        with pytest.raises(
            errors.InputError, match=r"^source must not be empty$"
        ):
            self.acknowledgement(source=" ")

    def test_a_blank_voucher_source_is_refused(self) -> None:
        with pytest.raises(
            errors.InputError, match=r"^source must not be empty$"
        ):
            self.voucher(source=" ")

    def test_a_blank_voucher_receipt_is_refused(self) -> None:
        with pytest.raises(
            errors.InputError, match=r"^receipt must not be empty$"
        ):
            self.voucher(receipt=" ")

    def test_a_newer_commitment_names_its_record_kind(self) -> None:
        record = self.commitment().encode()
        record["schema_version"] = 99
        with pytest.raises(
            errors.InputError, match=r"^Commitment record has schema version 99"
        ):
            transaction.Commitment.decode(record)

    def test_a_newer_settlement_names_its_record_kind(self) -> None:
        record = transaction.Settlement(checkpoint=self.checkpoint()).encode()
        record["schema_version"] = 99
        with pytest.raises(
            errors.InputError, match=r"^Settlement record has schema version 99"
        ):
            transaction.Settlement.decode(record)

    def test_a_settlement_without_commitments_loads_with_none(self) -> None:
        record = transaction.Settlement(
            checkpoint=self.checkpoint(), committed=(BATCH,)
        ).encode()
        del record["commitments"]
        loaded = transaction.Settlement.decode(record)
        assert loaded.committed == (BATCH,)
        assert loaded.commitments == ()

    def test_a_receipt_checkpoint_from_another_source_is_refused(self) -> None:
        with pytest.raises(
            errors.InputError, match=r"^receipt and checkpoint sources differ$"
        ):
            self.receipt(checkpoint=self.checkpoint("other"))

    def test_a_sink_receipt_for_another_batch_is_refused(self) -> None:
        with pytest.raises(
            errors.InputError, match=r"^receipt does not match the commit$"
        ):
            self.receipt(receipt=self.voucher(batch="batch_2"))

    def test_a_matching_acknowledgement_is_accepted(self) -> None:
        found = self.receipt(
            receipt=self.voucher(), acknowledgement=self.acknowledgement()
        )
        assert found.acknowledgement == self.acknowledgement()

    def test_an_acknowledgement_for_another_batch_is_refused(self) -> None:
        with pytest.raises(
            errors.InputError,
            match=r"^acknowledgement does not match the commit$",
        ):
            self.receipt(acknowledgement=self.acknowledgement(batch="batch_2"))
