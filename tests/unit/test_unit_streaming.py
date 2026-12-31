"""Behavioural tests for streamed reading, sampling and the batch journal."""

import json
import pathlib

import numpy
import pandas
import pytest

from scmle.contracts import errors
from scmle.data.readers.streaming import archive
from scmle.data.readers.streaming import consumer
from scmle.data.readers.streaming import failure
from scmle.data.readers.streaming import feed
from scmle.data.readers.streaming import journal
from scmle.data.readers.streaming import progress
from scmle.data.readers.streaming import sampling
from scmle.data.readers.streaming import transaction


class Sink(transaction.Sink):
    def __init__(self, receipt=None):
        self.calls = []
        self.receipt = receipt

    def commit(self, batch):
        self.calls.append(batch.key)
        if self.receipt is not None:
            return self.receipt
        return transaction.Voucher(
            source=batch.identity,
            batch=batch.key,
            checkpoint=batch.checkpoint,
            receipt="ok",
        )


class Frames(feed.Feed):
    """A feed over given frames, to drive `Feed.pick` directly."""

    def __init__(self, frames):
        super().__init__(pathlib.Path("frames"))
        self.frames = frames

    def batches(self, rows=feed.BATCH_ROWS):
        yield from self.frames

    def shape(self):
        return None, 1

    @classmethod
    def take(cls, frames, position, rows):
        checkpoint = progress.Checkpoint(
            source="s", digests={"snapshot": "a" * 64}, offset=position
        )
        return cls(frames).pick(checkpoint, rows)


class TestUnitStreaming:
    """The unit streaming tests."""

    @staticmethod
    def csv(tmp_path, rows=5, name="t.csv"):
        path = tmp_path / name
        frame = pandas.DataFrame(
            {
                "a": range(rows),
                "t": [f"2026-01-0{1 + i % 9}T00:00:00Z" for i in range(rows)],
            }
        )
        frame.to_csv(path, index=False)
        return feed.Feed.locate(path)

    @staticmethod
    def book(tmp_path, source):
        return journal.Journal(path=tmp_path / "state.json", source=source)

    @staticmethod
    def ack(batch, group="g"):
        return transaction.Acknowledgement(
            source=batch.identity,
            consumer=group,
            batch=batch.key,
            checkpoint=batch.checkpoint,
        )

    # failure

    def test_a_streaming_error_carries_code_and_source(self):
        error = failure.StreamingError("c", "m", "src", {"k": 1})
        assert error.details == {"code": "c", "source_identity": "src", "k": 1}
        assert (error.code, error.identity, str(error)) == ("c", "src", "m")
        assert failure.StreamingError("c", "m", "s").details == {
            "code": "c",
            "source_identity": "s",
        }

    # feed

    def test_locate_picks_the_reader_by_suffix(self, tmp_path):
        for name, kind in (
            ("a.CSV", feed.Csv),
            ("a.csv.gz", feed.Csv),
            ("a.jsonl", feed.Ndjson),
            ("a.ndjson.gz", feed.Ndjson),
            ("a.parquet", feed.Chunked),
            ("a.pq", feed.Chunked),
        ):
            path = tmp_path / name
            path.write_bytes(b"")
            assert isinstance(feed.Feed.locate(path), kind)
        with pytest.raises(errors.DataError, match="dataset not found"):
            feed.Feed.locate(tmp_path / "missing.csv")
        other = tmp_path / "a.xlsx"
        other.write_bytes(b"")
        with pytest.raises(errors.DataError, match=r"cannot stream '\.xlsx'"):
            feed.Feed.locate(other)

    def test_feeds_report_shape_and_footprint(self, tmp_path):
        source = self.csv(tmp_path, 4)
        assert source.shape() == (None, 2)
        assert source.footprint() == source.path.stat().st_size * 4
        parquet = tmp_path / "t.parquet"
        pandas.DataFrame({"a": range(6), "b": range(6)}).to_parquet(
            parquet, row_group_size=2
        )
        chunked = feed.Feed.locate(parquet)
        assert chunked.shape() == (6, 2)
        assert chunked.footprint() == 6 * 2 * 8
        assert sum(len(f) for f in chunked.batches(4)) == 6
        lines = tmp_path / "t.jsonl"
        lines.write_text('{"a": 1, "b": 2}\n{"a": 3, "b": 4}\n')
        assert feed.Feed.locate(lines).shape() == (None, 2)
        assert [len(f) for f in feed.Feed.locate(lines).batches(1)] == [1, 1]
        assert (feed.BATCH_ROWS, feed.CSV_EXPANSION, feed.BYTES_PER_CELL) == (
            50_000,
            4,
            8,
        )

    def test_pick_takes_rows_after_a_position(self):
        frames = [
            pandas.DataFrame({"a": [0, 1]}),
            pandas.DataFrame({"a": [2, 3]}),
        ]
        selected, more = Frames.take(frames, 0, 2)
        assert selected["a"].tolist() == [0, 1]
        assert more
        selected, more = Frames.take(frames, 2, 2)
        assert selected["a"].tolist() == [2, 3]
        assert not more
        selected, more = Frames.take(frames, 1, 1)
        assert selected["a"].tolist() == [1]
        assert more
        selected, more = Frames.take(frames, 3, 5)
        assert selected["a"].tolist() == [3]
        assert not more
        trailing = [*frames, pandas.DataFrame({"a": []})]
        assert not Frames.take(trailing, 2, 2)[1]

    def test_pick_spans_frames_and_skips_empty_ones(self):
        empty = pandas.DataFrame({"a": []})
        frames = [
            pandas.DataFrame({"a": [0, 1]}),
            empty,
            pandas.DataFrame({"a": [2]}),
            empty,
            pandas.DataFrame({"a": [3, 4]}),
        ]
        selected, more = Frames.take(frames, 1, 3)
        assert selected["a"].tolist() == [1, 2, 3]
        assert more
        selected, more = Frames.take(frames, 1, 4)
        assert selected["a"].tolist() == [1, 2, 3, 4]
        assert not more
        selected, more = Frames.take(frames, 0, 3)
        assert selected["a"].tolist() == [0, 1, 2]
        assert more
        assert not Frames.take([*frames, empty], 2, 3)[1]

    def test_pick_refuses_bad_frames_and_the_end_of_the_source(self):
        with pytest.raises(failure.StreamingError) as raised:
            Frames.take(["x"], 0, 1)
        assert raised.value.code == "invalid_batch"
        with pytest.raises(failure.StreamingError) as raised:
            Frames.take([pandas.DataFrame({"a": [1]})], 1, 1)
        assert raised.value.code == "end_of_source"
        assert raised.value.details["offset"] == 1

    def test_a_resumed_read_with_another_batch_size_reports_rows_left(
        self, tmp_path
    ):
        source = self.csv(tmp_path, 6)
        first = source.read(rows=3)
        second = source.read(first.checkpoint, rows=2)
        assert second.frame["a"].tolist() == [3, 4]
        assert second.more

    def test_align_keeps_the_checkpoints_watermark_column(self, tmp_path):
        snapshot = "a" * 64
        fresh = progress.Checkpoint(source="s", digests={"snapshot": snapshot})
        assert fresh.align("t") == "t"
        resumed = progress.Checkpoint(
            source="s", digests={"snapshot": snapshot}, offset=3, column="t"
        )
        assert resumed.align("t") == "t"
        with pytest.raises(failure.StreamingError) as raised:
            resumed.align("u")
        assert raised.value.code == "watermark_mismatch"
        assert raised.value.details["requested_watermark_column"] == "u"

    def test_read_batch_advances_offset_and_watermark(self, tmp_path):
        source = self.csv(tmp_path, 5)
        first = source.read(rows=2, column="t")
        assert first.frame["a"].tolist() == [0, 1]
        assert first.offset == 0
        assert first.more
        assert first.checkpoint.offset == 2
        assert first.checkpoint.watermark == "2026-01-02T00:00:00+00:00"
        assert first.checkpoint.column == "t"
        second = source.read(first.checkpoint, rows=2, column="t")
        assert second.frame["a"].tolist() == [2, 3]
        assert second.checkpoint.watermark == "2026-01-04T00:00:00+00:00"
        last = source.read(second.checkpoint, rows=2, column="t")
        assert last.frame["a"].tolist() == [4]
        assert not last.more
        with pytest.raises(failure.StreamingError) as raised:
            source.read(last.checkpoint, rows=2, column="t")
        assert raised.value.code == "end_of_source"
        with pytest.raises(errors.InputError, match="rows must be positive"):
            source.read(rows=0)

    def test_rebind_rejects_foreign_and_stale_checkpoints(self, tmp_path):
        source = self.csv(tmp_path, 3)
        snapshot = source.digest()
        fresh = source.rebind(None, snapshot)
        assert (fresh.source, fresh.offset) == (source.identify(), 0)
        foreign = progress.Checkpoint(
            source="src_x", digests={"snapshot": snapshot}
        )
        with pytest.raises(failure.StreamingError) as raised:
            source.rebind(foreign, snapshot)
        assert raised.value.code == "checkpoint_source_mismatch"
        with pytest.raises(failure.StreamingError) as raised:
            source.rebind(fresh, "b" * 64)
        assert raised.value.code == "source_snapshot_changed"
        assert source.rebind(fresh, snapshot) is fresh

    def test_snapshot_reports_an_unreadable_file(self, tmp_path):
        source = self.csv(tmp_path, 1)
        source.path.unlink()
        with pytest.raises(failure.StreamingError) as raised:
            source.digest()
        assert raised.value.code == "source_unreadable"

    def test_read_batch_detects_a_change_during_the_read(
        self, tmp_path, monkeypatch
    ):
        source = self.csv(tmp_path, 3)
        digests = iter(["a" * 64, "b" * 64])
        monkeypatch.setattr(source, "digest", lambda: next(digests))
        with pytest.raises(failure.StreamingError) as raised:
            source.read(rows=1)
        assert raised.value.code == "source_snapshot_changed"
        assert raised.value.details["final_snapshot_sha256"] == "b" * 64

    # sampling

    def test_row_hash_is_deterministic_and_seeded(self):
        positions = numpy.arange(1000)
        sampler = sampling.Sampler(fraction=0.2, seed=0)
        first = sampler.scramble(positions)
        assert first.tolist() == sampler.scramble(positions).tolist()
        assert ((first >= 0) & (first < 1)).all()
        assert first.tolist() != sampler.scramble(positions, 1).tolist()
        assert 0.45 < first.mean() < 0.55
        assert len(set(first.tolist())) == 1000

    def test_allot_locks_rows_below_the_fraction(self):
        positions = numpy.arange(10_000)
        sampler = sampling.Sampler(fraction=0.2, seed=3)
        sides = sampler.allot(positions)
        assert set(sides.tolist()) == {0, 1}
        assert 0.18 < sides.mean() < 0.22
        expected = (sampler.scramble(positions) < 0.2).astype(int)
        assert sides.tolist() == expected.tolist()
        assert (
            sampling.Sampler(fraction=0.0, seed=3).allot(positions).sum() == 0
        )
        every = sampling.Sampler(fraction=1.0, seed=3).allot(positions)
        assert every.sum() == 10_000

    def test_budgets_split_half_the_memory(self):
        def caps(columns, gigabytes, fraction):
            sampler = sampling.Sampler.budget(columns, gigabytes, fraction, 0)
            return sampler.development, sampler.locked

        assert caps(10, 1.0, 0.2) == (5_000_000, 1_250_000)
        assert caps(0, 1e-9, 0.5) == (1_000, 250)
        assert caps(1, 0.0008, 0.25) == (37_500, 12_500)

    def test_retain_keeps_the_lowest_priority_rows(self):
        batch = pandas.DataFrame({"x": [1, 2, 3], "priority": [0.9, 0.1, 0.5]})
        kept = sampling.Sampler.retain(None, batch, 2)
        assert kept["x"].tolist() == [2, 3]
        more = pandas.DataFrame({"x": [4], "priority": [0.05]})
        assert sampling.Sampler.retain(kept, more, 2)["x"].tolist() == [4, 2]
        assert len(sampling.Sampler.retain(kept, more, 3)) == 3

    def test_sweep_splits_one_pass_into_two_samples(self, tmp_path):
        source = self.csv(tmp_path, 200)
        sampler = sampling.Sampler(
            fraction=0.3, seed=1, development=1_000, locked=1_000
        )
        kept, totals = sampler.sweep(source)
        assert totals.rows == 200
        assert totals.sample + totals.locked_sample == 200
        assert totals.locked == totals.locked_sample
        sides = sampler.allot(numpy.arange(200))
        assert totals.locked == int(sides.sum())
        assert "priority" not in kept.columns
        assert set(kept[sampling.SPLIT_COLUMN]) == {0, 1}
        capped, totals = sampling.Sampler(
            fraction=0.3, seed=1, development=10, locked=5
        ).sweep(source)
        assert (totals.sample, totals.locked_sample) == (10, 5)
        assert len(capped) == 15
        with pytest.raises(errors.DataError, match="too small to split"):
            sampling.Sampler(
                fraction=0.5, seed=0, development=10, locked=10
            ).sweep(self.csv(tmp_path, 1, "one.csv"))

    # archive and journal

    def test_an_archive_starts_empty_and_round_trips_state(self, tmp_path):
        source = self.csv(tmp_path, 3)
        ledger = self.book(tmp_path, source)
        state = ledger.load()
        assert state.checkpoint.offset == 0
        assert state.checkpoint.digests == {"snapshot": source.digest()}
        batch = ledger.read(rows=2)
        ledger.write(state.settle(batch))
        reloaded = ledger.load()
        assert reloaded.checkpoint.offset == 2
        assert reloaded.committed == (batch.key,)

    def test_an_archive_fails_closed_on_bad_state(self, tmp_path):
        source = self.csv(tmp_path, 3)
        ledger = self.book(tmp_path, source)
        ledger.path.write_text("{bad")
        with pytest.raises(failure.StreamingError) as raised:
            ledger.load()
        assert raised.value.code == "invalid_state"
        other = self.csv(tmp_path, 3, "other.csv")
        foreign = transaction.Settlement(
            checkpoint=progress.Checkpoint(
                source=other.identify(), digests={"snapshot": other.digest()}
            )
        )
        ledger.path.write_text(json.dumps(foreign.encode()))
        with pytest.raises(failure.StreamingError) as raised:
            ledger.load()
        assert raised.value.code == "checkpoint_source_mismatch"
        with pytest.raises(failure.StreamingError) as raised:
            ledger.write(foreign)
        assert raised.value.code == "checkpoint_source_mismatch"
        stale = transaction.Settlement(
            checkpoint=progress.Checkpoint(
                source=source.identify(), digests={"snapshot": "c" * 64}
            )
        )
        ledger.path.write_text(json.dumps(stale.encode()))
        with pytest.raises(failure.StreamingError) as raised:
            ledger.load()
        assert raised.value.code == "source_snapshot_changed"
        with pytest.raises(failure.StreamingError) as raised:
            ledger.write(stale)
        assert raised.value.code == "source_snapshot_changed"

    def test_confine_checks_identity_then_snapshot(self, tmp_path):
        source = self.csv(tmp_path, 1)
        keeper = archive.Archive(path=tmp_path / "state.json", source=source)
        keeper.confine(
            source.identify(),
            source.digest(),
            "c",
            ("x", "y"),
        )
        with pytest.raises(failure.StreamingError, match="x") as raised:
            keeper.confine("src_z", "a" * 64, "c", ("x", "y"))
        assert raised.value.code == "c"
        with pytest.raises(failure.StreamingError, match="y") as raised:
            keeper.confine(source.identify(), "a" * 64, "c", ("x", "y"))
        assert raised.value.code == "source_snapshot_changed"

    def test_staged_acknowledgements_round_trip(self, tmp_path):
        source = self.csv(tmp_path, 3)
        ledger = self.book(tmp_path, source)
        assert ledger.reclaim() is None
        batch = ledger.read(rows=1)
        ledger.earmark(self.ack(batch))
        assert ledger.reclaim() == self.ack(batch)
        ledger.retract()
        assert ledger.reclaim() is None
        ledger.retract()
        ledger.pending.write_text("nope")
        with pytest.raises(failure.StreamingError) as raised:
            ledger.reclaim()
        assert raised.value.code == "invalid_acknowledgement"

    def test_vouch_and_attest_compare_with_the_batch(self, tmp_path):
        source = self.csv(tmp_path, 3)
        ledger = self.book(tmp_path, source)
        batch = ledger.read(rows=1)
        other = source.read(batch.checkpoint, rows=1)
        ledger.vouch(batch, self.ack(batch))
        with pytest.raises(failure.StreamingError) as raised:
            ledger.vouch(batch, self.ack(other))
        assert raised.value.code == "acknowledgement_batch_mismatch"
        shifted = transaction.Acknowledgement(
            source=batch.identity,
            consumer="g",
            batch=batch.key,
            checkpoint=other.checkpoint,
        )
        with pytest.raises(failure.StreamingError) as raised:
            ledger.vouch(batch, shifted)
        assert raised.value.code == "acknowledgement_checkpoint_mismatch"
        voucher = transaction.Voucher(
            source=batch.identity,
            batch=other.key,
            checkpoint=batch.checkpoint,
            receipt="r",
        )
        with pytest.raises(failure.StreamingError) as raised:
            ledger.attest(batch, voucher)
        assert raised.value.code == "sink_receipt_batch_mismatch"
        moved = transaction.Voucher(
            source=batch.identity,
            batch=batch.key,
            checkpoint=other.checkpoint,
            receipt="r",
        )
        with pytest.raises(failure.StreamingError) as raised:
            ledger.attest(batch, moved)
        assert raised.value.code == "sink_receipt_checkpoint_mismatch"

    def test_finalize_commits_once_and_stages_the_acknowledgement(
        self, tmp_path
    ):
        source = self.csv(tmp_path, 3)
        ledger = self.book(tmp_path, source)
        batch = ledger.read(rows=2)
        written = []
        receipt = ledger.finalize(
            batch, lambda frame, key: written.append(key), self.ack(batch)
        )
        assert receipt.accepted and not receipt.duplicate
        assert receipt.checkpoint == batch.checkpoint
        assert written == [batch.key]
        assert ledger.reclaim().checkpoint == batch.checkpoint
        again = ledger.finalize(batch, lambda frame, key: written.append(key))
        assert again.duplicate and not again.accepted
        assert written == [batch.key]
        assert ledger.load().committed == (batch.key,)

    def test_finalize_refuses_mismatches(self, tmp_path):
        source = self.csv(tmp_path, 4)
        ledger = self.book(tmp_path, source)
        first = ledger.read(rows=1)
        later = source.read(first.checkpoint, rows=1)
        with pytest.raises(failure.StreamingError) as raised:
            ledger.finalize(later, lambda frame, key: None)
        assert raised.value.code == "checkpoint_mismatch"
        with pytest.raises(failure.StreamingError) as raised:
            ledger.finalize(first, lambda frame, key: None, self.ack(later))
        assert raised.value.code == "acknowledgement_batch_mismatch"
        with pytest.raises(errors.KindError, match="writer"):
            ledger.finalize(first, None)

        def failing(frame, key):
            raise RuntimeError("sink")

        with pytest.raises(RuntimeError, match="sink"):
            ledger.finalize(first, failing)
        assert not ledger.path.exists()

    def test_commit_transaction_records_and_replays_evidence(self, tmp_path):
        # Enforces website/src/pages/docs/data.astro:117.
        source = self.csv(tmp_path, 3)
        ledger = self.book(tmp_path, source)
        batch = ledger.read(rows=2)
        sink = Sink()
        receipt = ledger.commit(batch, sink, self.ack(batch))
        assert receipt.accepted
        assert receipt.receipt.receipt == "ok"
        retry = ledger.commit(batch, sink, self.ack(batch))
        assert retry.duplicate
        assert retry.receipt == receipt.receipt
        assert sink.calls == [batch.key]
        with pytest.raises(failure.StreamingError) as raised:
            ledger.commit(batch, sink, self.ack(batch, "other"))
        assert raised.value.code == "acknowledgement_mismatch"
        state = ledger.load()
        assert [c.batch for c in state.commitments] == [batch.key]

    def test_commit_transaction_validates_its_parts(self, tmp_path):
        source = self.csv(tmp_path, 3)
        ledger = self.book(tmp_path, source)
        batch = ledger.read(rows=1)
        with pytest.raises(errors.KindError, match="Sink"):
            ledger.commit(batch, object(), self.ack(batch))
        with pytest.raises(errors.KindError, match="Acknowledgement"):
            ledger.commit(batch, Sink(), "ack")
        with pytest.raises(failure.StreamingError) as raised:
            ledger.commit(batch, Sink(receipt="x"), self.ack(batch))
        assert raised.value.code == "invalid_sink_receipt"
        ledger.finalize(batch, lambda frame, key: None)
        with pytest.raises(failure.StreamingError) as raised:
            ledger.commit(batch, Sink(), self.ack(batch))
        assert raised.value.code == "transaction_evidence_missing"

    def test_settle_adds_the_batch_and_sorted_evidence(self, tmp_path):
        source = self.csv(tmp_path, 3)
        ledger = self.book(tmp_path, source)
        state = ledger.load()
        batch = ledger.read(rows=1)
        settled = state.settle(batch)
        assert settled.committed == (batch.key,)
        assert settled.commitments == ()
        assert settled.checkpoint == batch.checkpoint

    def test_a_consumer_validates_its_configuration(self, tmp_path):
        ledger = self.book(tmp_path, self.csv(tmp_path, 1))
        with pytest.raises(errors.InputError, match="consumer_group"):
            consumer.Consumer(ledger, " ", print, print)
        with pytest.raises(errors.KindError, match="callable"):
            consumer.Consumer(ledger, "g", None, print)
        with pytest.raises(errors.KindError, match="callable"):
            consumer.Consumer(ledger, "g", print, None)

    def test_a_consumer_commits_then_acknowledges(self, tmp_path):
        ledger = self.book(tmp_path, self.csv(tmp_path, 3))
        written, delivered = [], []
        reader = consumer.Consumer(
            ledger,
            "g",
            lambda frame, key: written.append(frame["a"].tolist()),
            lambda acknowledgement: delivered.append(acknowledgement.batch),
        )
        first = reader.consume(rows=2)
        assert first.accepted
        assert written == [[0, 1]]
        assert delivered == [first.batch]
        second = reader.consume(rows=2)
        assert written == [[0, 1], [2]]
        assert delivered == [first.batch, second.batch]
        assert ledger.reclaim() is None
        assert reader.handoff() is None

    def test_a_failed_acknowledgement_is_retried_later(self, tmp_path):
        # Enforces website/src/pages/docs/data.astro:17.
        ledger = self.book(tmp_path, self.csv(tmp_path, 3))
        state = {"fail": True}
        delivered = []

        def acknowledge(acknowledgement):
            if state["fail"]:
                raise ConnectionError
            delivered.append(acknowledgement.batch)

        reader = consumer.Consumer(ledger, "g", lambda f, k: None, acknowledge)
        with pytest.raises(failure.StreamingError) as raised:
            reader.consume(rows=1)
        assert raised.value.code == "acknowledgement_failed"
        pending = ledger.reclaim()
        assert raised.value.details["batch_id"] == pending.batch
        state["fail"] = False
        assert reader.handoff() == pending.batch
        assert delivered == [pending.batch]

    def test_a_consumer_refuses_another_groups_acknowledgement(self, tmp_path):
        # Enforces website/src/pages/docs/data.astro:17.
        # Enforces website/src/pages/docs/data.astro:116.
        ledger = self.book(tmp_path, self.csv(tmp_path, 3))
        batch = ledger.read(rows=1)
        ledger.earmark(self.ack(batch, "other"))
        reader = consumer.Consumer(ledger, "g", print, print)
        with pytest.raises(failure.StreamingError) as raised:
            reader.handoff()
        assert raised.value.code == "consumer_group_mismatch"
        assert raised.value.details["pending_consumer_group"] == "other"
