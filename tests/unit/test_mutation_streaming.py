"""Streaming evidence refusals: exact messages, codes and named sources."""

import dataclasses

import pandas
import pytest

from scmle.contracts import errors
from scmle.data.readers import streaming

OTHER_BATCH = "batch_" + "0" * 64


class Sink(streaming.Sink):
    """A sink that must never be reached."""

    def commit(self, batch):
        """Fails: the ledger refused the batch before sending it."""
        raise AssertionError("the sink was called")


class TestMutationStreaming:
    """The mutation streaming tests."""

    @staticmethod
    def source(path) -> streaming.Csv:
        pandas.DataFrame({"value": [1, 2, 3, 4]}).to_csv(path, index=False)
        return streaming.Csv(path)

    @staticmethod
    def first(tmp_path):
        feed = TestMutationStreaming.source(tmp_path / "events.csv")
        ledger = streaming.Journal(path=tmp_path / "state.json", source=feed)
        return feed, ledger, ledger.read(rows=2)

    @staticmethod
    def acknowledge(batch, batch_id=None) -> streaming.Acknowledgement:
        return streaming.Acknowledgement(
            source=batch.identity,
            consumer="consumer",
            batch=batch_id or batch.key,
            checkpoint=batch.checkpoint,
        )

    @staticmethod
    def voucher(batch) -> streaming.Voucher:
        return streaming.Voucher(
            source=batch.identity,
            batch=batch.key,
            checkpoint=batch.checkpoint,
            receipt="r1",
        )

    def test_a_voucher_from_another_source_is_refused(self, tmp_path) -> None:
        batch = self.first(tmp_path)[2]
        other = dataclasses.replace(batch.checkpoint, source="x")
        with pytest.raises(
            errors.InputError, match=r"^receipt and checkpoint sources differ$"
        ):
            streaming.Voucher(
                source=batch.identity,
                batch=batch.key,
                checkpoint=other,
                receipt="r1",
            )

    def test_a_commitment_for_another_batch_is_refused(self, tmp_path) -> None:
        batch = self.first(tmp_path)[2]
        with pytest.raises(
            errors.InputError,
            match=r"^evidence and acknowledgement batches differ$",
        ):
            streaming.Commitment(
                source=batch.identity,
                batch=batch.key,
                receipt=self.voucher(batch),
                acknowledgement=self.acknowledge(batch, OTHER_BATCH),
            )

    def test_a_receipt_for_another_batch_is_refused(self, tmp_path) -> None:
        batch = self.first(tmp_path)[2]
        with pytest.raises(
            errors.InputError,
            match=r"^acknowledgement does not match the commit$",
        ):
            streaming.Receipt(
                identity=batch.identity,
                batch=batch.key,
                accepted=True,
                duplicate=False,
                checkpoint=batch.checkpoint,
                acknowledgement=self.acknowledge(batch, OTHER_BATCH),
            )

    def test_a_batch_past_the_checkpoint_is_refused(self, tmp_path) -> None:
        feed, ledger, batch = self.first(tmp_path)
        later = feed.read(batch.checkpoint, rows=2)
        with pytest.raises(
            streaming.StreamingError,
            match=r"^batch does not start at the durable checkpoint$",
        ) as raised:
            ledger.commit(later, Sink(), self.acknowledge(later))
        assert raised.value.code == "checkpoint_mismatch"

    def test_state_of_another_source_names_that_source(self, tmp_path) -> None:
        feed, ledger, batch = self.first(tmp_path)
        ledger.finalize(batch, lambda frame, key: None)
        other = self.source(tmp_path / "other.csv")
        with pytest.raises(streaming.StreamingError) as raised:
            streaming.Journal(path=ledger.path, source=other).load()
        assert raised.value.details["state_source_identity"] == (
            feed.identify()
        )

    @pytest.mark.parametrize(
        "change",
        [{"source": "elsewhere"}, {"digests": {"snapshot": "0" * 64}}],
    )
    def test_rebind_names_this_source(self, tmp_path, change) -> None:
        feed, batch = self.first(tmp_path)[::2]
        checkpoint = dataclasses.replace(batch.checkpoint, **change)
        with pytest.raises(streaming.StreamingError) as raised:
            feed.rebind(checkpoint, feed.digest())
        assert raised.value.identity == feed.identify()
        assert raised.value.details["source_identity"] == feed.identify()

    def test_json_lines_report_the_columns_of_the_first_record(
        self, tmp_path
    ) -> None:
        path = tmp_path / "events.jsonl"
        path.write_text('{"a": 1, "b": 2, "c": 3}\n', encoding="utf-8")
        assert streaming.Ndjson(path).shape() == (None, 3)
