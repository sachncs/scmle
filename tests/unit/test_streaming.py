"""Reading and splitting a table that is larger than the memory allowed."""

import dataclasses
import json
import pathlib
import subprocess
import sys
import textwrap

import numpy
import pandas
import pyarrow
import pyarrow.parquet
import pytest

from scmle.contracts import errors
from scmle.data.readers import streaming
import scmle.data.readers.streaming


class RecordingSink(streaming.Sink):
    """Test sink that exposes whether a duplicate called the transport."""

    def __init__(self, receipt):
        self.receipt = receipt
        self.committed_batch_ids = []

    def commit(self, batch):
        self.committed_batch_ids.append(batch.key)
        return self.receipt


class TestStreaming:
    """The streaming tests."""

    @staticmethod
    def write_parquet(path, rows, columns=6, chunk=100_000, seed=0):
        """Writes a Parquet file chunk by chunk, so the writer never holds it all."""
        rng = numpy.random.default_rng(seed)
        writer = None
        for start in range(0, rows, chunk):
            size = min(chunk, rows - start)
            table = pyarrow.table(
                {
                    **{f"x{i}": rng.normal(size=size) for i in range(columns)},
                    "y": rng.integers(0, 2, size),
                }
            )
            writer = writer or pyarrow.parquet.ParquetWriter(path, table.schema)
            writer.write_table(table)
        writer.close()

    def test_the_split_side_depends_only_on_the_position_and_the_seed(self):
        positions = numpy.arange(10_000)

        first = streaming.Sampler(fraction=0.2, seed=3).allot(positions)
        again = streaming.Sampler(fraction=0.2, seed=3).allot(positions)
        other = streaming.Sampler(fraction=0.2, seed=4).allot(positions)

        assert (first == again).all() and (first != other).any()
        assert first.mean() == pytest.approx(0.2, abs=0.02)

    def test_the_sample_does_not_depend_on_the_batch_size(self, tmp_path):
        path = tmp_path / "t.parquet"
        self.write_parquet(path, 30_000, chunk=7_000)

        class Sized(streaming.Chunked):
            rows_per_batch = 4_000

            def batches(self, rows=streaming.BATCH_ROWS):
                return super().batches(self.rows_per_batch)

        sampler = streaming.Sampler(
            fraction=0.2, seed=5, development=3_000, locked=800
        )
        plain = sampler.sweep(streaming.Chunked(path))[0]
        small = sampler.sweep(Sized(path))[0]

        pandas.testing.assert_frame_equal(
            plain.sort_values("x0").reset_index(drop=True),
            small.sort_values("x0").reset_index(drop=True),
        )

    def test_locked_rows_never_enter_the_development_sample(self, tmp_path):
        path = tmp_path / "t.parquet"
        self.write_parquet(path, 20_000)

        sampler = streaming.Sampler(
            fraction=0.2, seed=1, development=2_000, locked=500
        )
        kept, totals = sampler.sweep(streaming.Chunked(path))

        assert totals.rows == 20_000
        assert totals.locked == pytest.approx(4_000, rel=0.1)
        assert (
            kept[streaming.SPLIT_COLUMN] == streaming.DEVELOPMENT
        ).sum() == 2_000
        assert (kept[streaming.SPLIT_COLUMN] == streaming.LOCKED).sum() == 500
        assert len(kept) == totals.sample + totals.locked_sample

    def test_a_file_far_larger_than_the_budget_is_read_in_bounded_memory(
        self, tmp_path
    ):
        path = tmp_path / "big.parquet"
        self.write_parquet(path, 4_000_000, columns=7, chunk=250_000)
        script = textwrap.dedent(
            f"""
        import json, sys
        import numpy as np, pandas as pd
        from scmle.data.readers import streaming
        def peak():
            if sys.platform == "win32":
                import psutil
                return psutil.Process().memory_info().peak_wset / 1e6
            import resource
            value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            return value / (1024 * 1024) if sys.platform == "darwin" else value / 1024
        source = streaming.Chunked(__import__("pathlib").Path({str(path)!r}))
        for batch in source.batches(1000):
            break
        before = peak()
        sampler = streaming.Sampler(
            fraction=0.2, seed=0, development=20000, locked=5000
        )
        kept, totals = sampler.sweep(source)
        print(json.dumps({{"before": before, "after": peak(),
                           "rows": totals.rows, "kept": len(kept)}}))
        """
        )

        done = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            check=False,
            cwd=pathlib.Path(__file__).resolve().parents[2],
        )

        report = json.loads(done.stdout.strip().splitlines()[-1])
        whole_file_mb = 4_000_000 * 8 * 8 / 1e6
        assert report["rows"] == 4_000_000 and report["kept"] == 25_000
        assert report["after"] - report["before"] < whole_file_mb / 2

    def test_unsupported_formats_and_missing_files_are_refused(self, tmp_path):
        (tmp_path / "t.xlsx").write_text("x")

        with pytest.raises(errors.DataError, match="cannot stream"):
            streaming.Feed.locate(tmp_path / "t.xlsx")
        with pytest.raises(errors.DataError, match="not found"):
            streaming.Feed.locate(tmp_path / "missing.parquet")

    def test_json_lines_is_streamed_in_batches(self, tmp_path):
        frame = pandas.DataFrame({"a": range(12), "y": [0, 1] * 6})
        path = tmp_path / "data.jsonl"
        frame.to_json(path, orient="records", lines=True)
        source = streaming.Feed.locate(path)
        batches = list(source.batches(rows=5))
        assert [len(batch) for batch in batches] == [5, 5, 2]
        pandas.testing.assert_frame_equal(
            pandas.concat(batches, ignore_index=True), frame
        )

    def test_sample_sizes_follow_the_memory_budget(self):
        small = streaming.Sampler.budget(10, 0.01, 0.2, 0).development
        large = streaming.Sampler.budget(10, 1.0, 0.2, 0).development

        assert large > small * 50 and small >= streaming.MIN_SAMPLE_ROWS

    @staticmethod
    def write_stream_csv(path):
        """Write a small timestamped source for durable streaming tests."""
        frame = pandas.DataFrame(
            {
                "event_id": ["a", "b", "c", "d"],
                "event_time": [
                    "2026-10-20T10:00:00+00:00",
                    "2026-10-20T10:01:00+00:00",
                    "2026-10-20T10:02:00+00:00",
                    "2026-10-20T10:03:00+00:00",
                ],
                "value": [1, 2, 3, 4],
            }
        )
        frame.to_csv(path, index=False)

    def test_transactional_streaming_contracts_are_public_reader_exports(self):
        assert scmle.data.readers.streaming.Sink is streaming.Sink
        assert scmle.data.readers.streaming.Voucher is streaming.Voucher
        assert scmle.data.readers.streaming.Commitment is streaming.Commitment

    def test_stream_checkpoint_binds_snapshot_offset_and_watermark(
        self, tmp_path
    ):
        path = tmp_path / "events.csv"
        self.write_stream_csv(path)
        source = streaming.Csv(path)

        first = source.read(rows=2, column="event_time")
        second = source.read(first.checkpoint, rows=2, column="event_time")

        assert first.offset == 0
        assert first.checkpoint.offset == 2
        assert first.checkpoint.column == "event_time"
        assert first.checkpoint.watermark.endswith("10:01:00+00:00")
        assert first.more
        assert second.offset == 2
        assert second.checkpoint.offset == 4
        assert second.checkpoint.watermark.endswith("10:03:00+00:00")
        assert not second.more

        changed = dataclasses.replace(
            first.checkpoint, digests={"snapshot": "0" * 64}
        )
        with pytest.raises(
            streaming.StreamingError, match="does not match the checkpoint"
        ):
            source.read(changed, rows=2, column="event_time")

        with pytest.raises(streaming.StreamingError, match="watermark column"):
            source.read(first.checkpoint, rows=2, column="value")

    def test_transactional_sink_binds_receipt_ack_and_checkpoint_durably(
        self,
        tmp_path,
    ):
        # Enforces website/src/pages/docs/data.astro:117.
        path = tmp_path / "events.csv"
        self.write_stream_csv(path)
        source = streaming.Csv(path)
        ledger = streaming.Journal(path=tmp_path / "state.json", source=source)
        batch = ledger.read(rows=2, column="event_time")
        acknowledgement = streaming.Acknowledgement(
            source=batch.identity,
            consumer="events-consumer",
            batch=batch.key,
            checkpoint=batch.checkpoint,
        )
        sink_receipt = streaming.Voucher(
            source=batch.identity,
            batch=batch.key,
            checkpoint=batch.checkpoint,
            receipt="sink-receipt-1",
        )
        sink = RecordingSink(sink_receipt)

        first = ledger.commit(batch, sink, acknowledgement)
        reopened = streaming.Journal(path=ledger.path, source=source)
        retry_sink = RecordingSink(sink_receipt)
        second = reopened.commit(batch, retry_sink, acknowledgement)
        durable = json.loads(ledger.path.read_text(encoding="utf-8"))
        evidence = durable["commitments"][0]

        assert first.accepted and not first.duplicate
        assert second.duplicate and not second.accepted
        assert first.receipt == sink_receipt
        assert second.receipt == sink_receipt
        assert sink.committed_batch_ids == [batch.key]
        assert retry_sink.committed_batch_ids == []
        assert evidence["batch"] == batch.key
        assert evidence["receipt"]["receipt"] == "sink-receipt-1"
        assert evidence["acknowledgement"]["checkpoint"] == (
            batch.checkpoint.encode()
        )

    @pytest.mark.parametrize(
        ("receipt_kind", "expected_code"),
        [
            ("batch", "sink_receipt_batch_mismatch"),
            ("source", "sink_receipt_source_mismatch"),
            ("checkpoint", "sink_receipt_checkpoint_mismatch"),
        ],
    )
    def test_transactional_sink_rejects_receipts_not_bound_to_the_batch(
        self, tmp_path, receipt_kind, expected_code
    ):
        path = tmp_path / "events.csv"
        self.write_stream_csv(path)
        source = streaming.Csv(path)
        ledger = streaming.Journal(path=tmp_path / "state.json", source=source)
        batch = ledger.read(rows=2)
        acknowledgement = streaming.Acknowledgement(
            source=batch.identity,
            consumer="events-consumer",
            batch=batch.key,
            checkpoint=batch.checkpoint,
        )
        if receipt_kind == "batch":
            receipt = streaming.Voucher(
                source=batch.identity,
                batch="batch_" + "0" * 64,
                checkpoint=batch.checkpoint,
                receipt="bad-batch",
            )
        elif receipt_kind == "source":
            other_checkpoint = dataclasses.replace(
                batch.checkpoint, source="other-events.csv"
            )
            receipt = streaming.Voucher(
                source="other-events.csv",
                batch=batch.key,
                checkpoint=other_checkpoint,
                receipt="bad-source",
            )
        else:
            other_checkpoint = dataclasses.replace(
                batch.checkpoint, offset=batch.checkpoint.offset + 1
            )
            receipt = streaming.Voucher(
                source=batch.identity,
                batch=batch.key,
                checkpoint=other_checkpoint,
                receipt="bad-checkpoint",
            )
        sink = RecordingSink(receipt)

        with pytest.raises(streaming.StreamingError) as raised:
            ledger.commit(batch, sink, acknowledgement)

        assert raised.value.code == expected_code
        assert sink.committed_batch_ids == [batch.key]
        assert not ledger.path.exists()

    def test_writer_commit_preserves_previous_transaction_evidence(
        self, tmp_path
    ):
        path = tmp_path / "events.csv"
        self.write_stream_csv(path)
        source = streaming.Csv(path)
        ledger = streaming.Journal(path=tmp_path / "state.json", source=source)
        first_batch = ledger.read(rows=2)
        acknowledgement = streaming.Acknowledgement(
            source=first_batch.identity,
            consumer="events-consumer",
            batch=first_batch.key,
            checkpoint=first_batch.checkpoint,
        )
        sink_receipt = streaming.Voucher(
            source=first_batch.identity,
            batch=first_batch.key,
            checkpoint=first_batch.checkpoint,
            receipt="sink-receipt-1",
        )
        ledger.commit(
            first_batch,
            RecordingSink(sink_receipt),
            acknowledgement,
        )

        second_batch = ledger.read(rows=2)
        ledger.finalize(second_batch, lambda frame, batch_id: None)

        reopened = streaming.Journal(path=ledger.path, source=source)
        retry_sink = RecordingSink(sink_receipt)
        duplicate = reopened.commit(
            first_batch,
            retry_sink,
            acknowledgement,
        )

        assert duplicate.duplicate
        assert retry_sink.committed_batch_ids == []

    def test_stream_ledger_commits_idempotently_and_persists_checkpoint(
        self, tmp_path
    ):
        path = tmp_path / "events.csv"
        self.write_stream_csv(path)
        source = streaming.Csv(path)
        ledger = streaming.Journal(path=tmp_path / "state.json", source=source)
        batch = ledger.read(rows=2, column="event_time")
        written = []

        first = ledger.finalize(
            batch, lambda frame, key: written.append((frame.copy(), key))
        )
        second = ledger.finalize(
            batch, lambda frame, key: written.append((frame.copy(), key))
        )
        reopened = streaming.Journal(path=ledger.path, source=source)

        assert first.accepted and not first.duplicate
        assert second.duplicate and not second.accepted
        assert len(written) == 1
        assert written[0][1] == batch.key
        assert reopened.load().checkpoint.offset == 2
        assert batch.key in reopened.load().committed

    def test_stream_consumer_retries_ack_after_restart_without_replaying_writer(
        self,
        tmp_path,
    ):
        # Enforces website/src/pages/docs/data.astro:151.
        path = tmp_path / "events.csv"
        self.write_stream_csv(path)
        source = streaming.Csv(path)
        ledger_path = tmp_path / "state.json"
        written = []
        acknowledgements = []
        failures = [True]

        def writer(frame, key):
            written.append((frame["event_id"].tolist(), key))

        def flaky_ack(acknowledgement):
            if failures and failures.pop(0):
                raise OSError("transport unavailable")
            acknowledgements.append(acknowledgement)

        first_consumer = streaming.Consumer(
            streaming.Journal(path=ledger_path, source=source),
            "events-consumer",
            writer,
            flaky_ack,
        )
        with pytest.raises(streaming.StreamingError, match="retry is required"):
            first_consumer.consume(rows=2, column="event_time")

        assert len(written) == 1
        assert first_consumer.ledger.pending.exists()

        restarted = streaming.Consumer(
            streaming.Journal(path=ledger_path, source=source),
            "events-consumer",
            writer,
            flaky_ack,
        )
        second = restarted.consume(rows=2, column="event_time")

        assert second.accepted
        assert len(written) == 2
        assert [item.batch for item in acknowledgements] == [
            written[0][1],
            written[1][1],
        ]
        assert not restarted.ledger.pending.exists()

    def test_stream_ledger_refuses_a_changed_source_snapshot(self, tmp_path):
        # Enforces website/src/pages/docs/data.astro:116.
        path = tmp_path / "events.csv"
        self.write_stream_csv(path)
        source = streaming.Csv(path)
        ledger = streaming.Journal(path=tmp_path / "state.json", source=source)
        batch = ledger.read(rows=2)
        ledger.finalize(batch, lambda frame, key: None)

        changed = pandas.read_csv(path)
        changed.loc[0, "value"] = 99
        changed.to_csv(path, index=False)

        with pytest.raises(
            streaming.StreamingError, match="another source snapshot"
        ) as raised:
            ledger.load()
        assert raised.value.code == "source_snapshot_changed"
