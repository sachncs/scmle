"""Golden tests of `scmle.data.readers.incremental` and `.streaming`."""

import dataclasses
import json

import numpy
import pandas

from scmle.data.readers import connectors
from scmle.data.readers import incremental
from scmle.data.readers import streaming
from scmle.data.readers.incremental import evidence
from scmle.data.readers.incremental import store
from scmle.data.readers.incremental import timeline
from scmle.data.readers.streaming import archive
from scmle.data.readers.streaming import feed
from scmle.data.readers.streaming import journal
from scmle.data.readers.streaming import progress
from scmle.data.readers.streaming import sampling
from scmle.data.readers.streaming import transaction

IDENTITIES = r"\b(src|batch|snap|ack|receipt|commit)_[0-9a-f]{64}\b"


class Events:
    """Deterministic incremental events and stream files."""

    @staticmethod
    def event(identifier, sequence, minute, value=None):
        """One incremental event."""
        return incremental.Event(
            identifier=identifier,
            sequence=sequence,
            occurred=f"2026-10-20T10:{minute:02d}:00+00:00",
            payload={"value": sequence if value is None else value},
        )

    @staticmethod
    def csv(path):
        """Writes a small timestamped stream source."""
        pandas.DataFrame(
            {
                "event_id": ["a", "b", "c", "d"],
                "event_time": [f"2026-10-20T10:0{i}:00+00:00" for i in range(4)],
                "value": [1, 2, 3, 4],
            }
        ).to_csv(path, index=False)
        return path


class Recorder(streaming.Sink):
    """A sink that returns a fixed voucher and records commits."""

    def __init__(self, voucher):
        self.voucher = voucher
        self.keys = []

    def commit(self, batch):
        self.keys.append(batch.key)
        return self.voucher


class TestTimeline:
    """`incremental.timeline`: events, checkpoints and batches."""

    def testtimeline(self, golden):
        events = [Events.event("a", 1, 0), Events.event("b", 2, 3), Events.event("c", 3, 1)]
        source = incremental.Replay("memory://events", events).identity
        checkpoint = incremental.Checkpoint(source, 1, "2026-10-20T10:00:00+00:00")
        observed = {
            "parse": [golden.capture(timeline.parse, value, "t") for value in
                      ("2026-10-20T10:00:00Z", "2026-10-20T12:00:00+02:00", "2026-10-20", " ", 5)],
            "event": [item.to_dict() for item in events],
            "fromdict": incremental.Event.from_dict(events[0].to_dict()) == events[0],
            "badevent": [
                golden.capture(incremental.Event, "", 1, "2026-10-20T10:00:00Z"),
                golden.capture(incremental.Event, "x", -1, "2026-10-20T10:00:00Z"),
                golden.capture(incremental.Event, "x", 1, "bad"),
            ],
            "checkpoint": checkpoint.to_dict(),
            "checkpointfromdict": incremental.Checkpoint.from_dict(checkpoint.to_dict()) == checkpoint,
            "bind": golden.capture(lambda: incremental.Checkpoint("").bind(source)),
            "bindsame": checkpoint.bind(source).to_dict(),
            "bindother": golden.capture(checkpoint.bind, "src_" + "0" * 64),
            "horizon": [timeline.horizon(events, ""), timeline.horizon(events, "2026-10-20T11:00:00+00:00")],
            "forward": timeline.forward(checkpoint, events).to_dict(),
            "batch": incremental.Batch(source, tuple(events), checkpoint).identities,
            "lateness": [item.value for item in incremental.Lateness],
        }
        golden.check("timeline", observed)


class TestIncremental:
    """`incremental`: replay and stream sources, ledger and ingestor."""

    def testsources(self, golden):
        replay = incremental.Replay("memory://events", [
            Events.event("a", 1, 0), Events.event("b", 2, 1), Events.event("b", 3, 2), Events.event("c", 4, 3)])
        first = replay.read(limit=2)
        second = replay.read(first.checkpoint, first.identities, limit=2)
        records = [Events.event("late", 1, 0), Events.event("fresh", 3, 2)]
        identity = incremental.Replay("memory://events", records).identity
        checkpoint = incremental.Checkpoint(identity, sequence=2, watermark="2026-10-20T10:01:00+00:00")
        calls = []
        pages = {0: (Events.event("a", 1, 0), Events.event("b", 2, 1)), 2: (Events.event("c", 3, 2),)}

        def poll(uri, position, limit):
            calls.append((uri, position.sequence, limit))
            if len(calls) == 1:
                raise OSError("unavailable")
            return pages.get(position.sequence, ())

        broker = incremental.Stream("kafka://cluster/orders", poll, budget=connectors.Retries(limit=1))
        polled = broker.read(limit=2)
        unbounded = incremental.Stream("pulsar://c/t", lambda uri, position, limit: (Events.event("a", 1, 0), Events.event("b", 2, 1)))
        observed = {
            "identity": replay.identity,
            "first": first,
            "second": second,
            "unconsumed": list(replay.unconsumed()),
            "policies": {
                policy.value: golden.capture(incremental.Replay("memory://events", records, policy).read, checkpoint)
                for policy in incremental.Lateness
            },
            "stream": [polled, broker.read(polled.checkpoint, polled.identities, limit=2)],
            "calls": calls,
            "unconsumedstream": golden.capture(unbounded.unconsumed),
            "oversized": golden.capture(unbounded.read, limit=1),
            "crossed": golden.capture(broker.read, incremental.Checkpoint(identity)),
        }
        golden.check("sources", observed)

    def testledger(self, golden, tmp_path):
        source = incremental.Replay("memory://events", [Events.event("a", 1, 0), Events.event("b", 2, 1)])
        ledger = incremental.Ledger(tmp_path / "ingestion.json", source.identity)
        batch = ledger.read(source, limit=1)
        committed = ledger.commit(batch)
        retried = ledger.commit(batch)
        sink = incremental.Ledger(tmp_path / "sink.json", source.identity)
        written = []
        accepted = sink.finalize((Events.event("b", 2, 1), Events.event("a", 1, 0)), written.extend)
        repeated = sink.finalize((Events.event("a", 1, 0), Events.event("b", 2, 1)), written.extend)
        other = incremental.Replay("memory://other", [Events.event("z", 1, 0)])
        observed = {
            "batch": batch,
            "committed": committed.to_dict(),
            "same": committed == retried == incremental.Ledger(ledger.path, source.identity).load(),
            "next": ledger.read(source),
            "stored": json.loads(ledger.path.read_text()),
            "finalize": [accepted.to_dict(), repeated.to_dict()],
            "written": [item.identifier for item in written],
            "crossed": golden.capture(ledger.read, other),
            "reclaim": ledger.reclaim(),
            "publish": golden.capture(store.publish, tmp_path / "p.json", {"b": 1, "a": [1]}),
            "published": (tmp_path / "p.json").read_text(),
            "partition": store.partition([Events.event("a", 1, 0), Events.event("b", 2, 1), Events.event("a", 3, 2)], ["b"]),
            "settlement": evidence.Settlement.from_dict(committed.to_dict()) == committed,
            "lift": golden.capture(evidence.lift, {"checkpoint": {"source_identity": "s", "sequence": 1}}),
            "lower": golden.capture(evidence.lower, {"checkpoint": {"source": "s", "sequence": 1}}),
            "shift": golden.capture(evidence.shift, {"checkpoint": {"a": 1}}, lambda part: {**part, "b": 2}),
        }
        golden.check("ledger", observed)

    def testingestor(self, golden, tmp_path):
        source = incremental.Replay("memory://events", [Events.event("a", 1, 0), Events.event("b", 2, 1)])
        ledger = incremental.Ledger(tmp_path / "consumer.json", source.identity)
        written, acknowledged = [], []
        consumer = incremental.Ingestor(source, ledger, "orders-worker", written.extend, acknowledged.append)
        result = consumer.consume(limit=2)
        failing = incremental.Ledger(tmp_path / "failing.json", source.identity)

        def refuse(acknowledgement):
            raise OSError("ack transport down")

        broken = incremental.Ingestor(source, failing, "orders-worker", lambda items: None, refuse)
        observed = {
            "result": result.to_dict(),
            "written": [item.identifier for item in written],
            "acknowledged": [item.to_dict() for item in acknowledged],
            "handoff": consumer.handoff(),
            "again": consumer.consume(limit=2).to_dict(),
            "broken": golden.capture(broken.consume, limit=2),
            "pending": failing.pending.exists(),
            "reclaimed": failing.reclaim(),
            "ackfromdict": golden.capture(
                lambda: evidence.Acknowledgement.from_dict(acknowledged[0].to_dict()) == acknowledged[0]
            ),
        }
        golden.check("ingestor", observed)


class TestProgress:
    """`streaming.progress` and `.sampling`: checkpoints and hashing samples."""

    def testprogress(self, golden):
        frame = pandas.DataFrame({"t": ["2026-10-20T10:00:00+00:00", "2026-10-20T10:05:00+00:00"], "v": [1, 2]})
        checkpoint = progress.Checkpoint("src_" + "1" * 64, {"snapshot": "a" * 64}, 2, "2026-10-20T10:00:00+00:00", "t")
        observed = {
            "assay": [golden.capture(progress.assay, value, "d") for value in ("a" * 64, "A" * 64, "a" * 3, "g" * 64)],
            "validate": [golden.capture(progress.validate, value, "w") for value in
                         ("2026-10-20T10:00:00Z", "2026-10-20T10:00:00", "", "x")],
            "nest": golden.capture(progress.nest, {"snapshot_sha256": "a" * 64, "offset": 1}),
            "flatten": golden.capture(progress.flatten, {"digests": {"snapshot": "a" * 64}, "offset": 1}),
            "shift": golden.capture(progress.shift, {"checkpoint": {"x": 1}}, "checkpoint", lambda part: {**part, "y": 2}),
            "advance": [
                golden.capture(progress.advance, frame, "t", "", "src"),
                golden.capture(progress.advance, frame, "t", "2026-10-21T00:00:00+00:00", "src"),
                golden.capture(progress.advance, frame, None, "", "src"),
                golden.capture(progress.advance, frame, "v", "", "src"),
            ],
            "checkpoint": checkpoint.to_dict(),
            "fromdict": progress.Checkpoint.from_dict(checkpoint.to_dict()) == checkpoint,
            "transactionlift": golden.capture(transaction.lift, {"checkpoint": {"snapshot_sha256": "a" * 64}}),
            "transactionlower": golden.capture(transaction.lower, {"checkpoint": {"digests": {"snapshot": "a" * 64}}}),
        }
        golden.check("progress", observed)

    def testsampling(self, golden, tmp_path):
        positions = numpy.arange(10, dtype=numpy.int64)
        path = tmp_path / "s.parquet"
        pandas.DataFrame({"a": numpy.arange(200), "y": numpy.arange(200) % 2}).to_parquet(path, index=False)
        kept, totals = sampling.sweep(streaming.Chunked(path), 50, 20, 0.2, 3)
        buffer = pandas.DataFrame({"priority": [0.5, 0.01]})
        observed = {
            "scramble": sampling.scramble(positions, 7),
            "allot": sampling.allot(positions, 0.3, 7),
            "budgets": [sampling.budgets(10, 0.01, 0.2), sampling.budgets(10, 1.0, 0.2), sampling.budgets(500, 0.5, 0.1)],
            "retain": golden.capture(sampling.retain, None, pandas.DataFrame({"priority": [0.3, 0.1, 0.2]}), 2),
            "retainbuffer": golden.capture(sampling.retain, buffer, pandas.DataFrame({"priority": [0.05]}), 2),
            "retainmissing": golden.capture(sampling.retain, None, pandas.DataFrame({"x": [3, 1, 2]}), 2),
            "sweep": [kept.sort_index(), totals],
            "constants": [sampling.DEVELOPMENT, sampling.LOCKED, sampling.MIN_SAMPLE_ROWS, sampling.SPLIT_COLUMN],
        }
        golden.check("sampling", observed)


class TestFeed:
    """`streaming.feed`: chunked file readers and checkpointed reads."""

    def testfeed(self, golden, tmp_path):
        golden.mask(IDENTITIES, r"<\1>")
        path = Events.csv(tmp_path / "events.csv")
        frame = pandas.read_csv(path)
        frame.to_json(tmp_path / "events.jsonl", orient="records", lines=True)
        frame.to_parquet(tmp_path / "events.parquet", index=False)
        (tmp_path / "t.xlsx").write_text("x")
        source = streaming.Csv(path)
        first = source.read(rows=2, watermark_column="event_time")
        second = source.read(first.checkpoint, rows=2, watermark_column="event_time")
        changed = dataclasses.replace(first.checkpoint, digests={"snapshot": "0" * 64})
        observed = {
            "locate": {
                name: golden.capture(lambda n: type(feed.locate(tmp_path / n)).__name__, name)
                for name in ("events.csv", "events.jsonl", "events.parquet", "t.xlsx", "none.parquet")
            },
            "batches": {
                name: [len(batch) for batch in feed.locate(tmp_path / name).batches(rows=3)]
                for name in ("events.csv", "events.jsonl", "events.parquet")
            },
            "shape": {name: feed.locate(tmp_path / name).shape() for name in ("events.csv", "events.jsonl", "events.parquet")},
            "footprint": feed.locate(tmp_path / "events.parquet").footprint(),
            "digest": source.digest(),
            "first": [first.offset, first.checkpoint.to_dict(), first.more, first.frame],
            "second": [second.offset, second.checkpoint.to_dict(), second.more],
            "changed": golden.capture(source.read, changed, rows=2, watermark_column="event_time"),
            "column": golden.capture(source.read, first.checkpoint, rows=2, watermark_column="value"),
            "align": [
                golden.capture(feed.align, None, first.checkpoint, "event_time", "src"),
                golden.capture(feed.align, first.checkpoint, first.checkpoint, None, "src"),
                golden.capture(feed.align, first.checkpoint, first.checkpoint, "other", "src"),
            ],
            "pick": golden.capture(feed.pick, iter([frame.iloc[:2], frame.iloc[2:]]), 1, 2, "src"),
            "pickend": golden.capture(feed.pick, iter([frame]), 4, 2, "src"),
            "rebind": golden.capture(lambda: source.rebind(None, source.digest()).to_dict()),
            "rebindother": golden.capture(
                source.rebind, progress.Checkpoint("src_" + "0" * 64, {"snapshot": "a" * 64}), source.digest()
            ),
        }
        golden.check("feed", observed)

    def testjournal(self, golden, tmp_path):
        golden.mask(IDENTITIES, r"<\1>")
        path = Events.csv(tmp_path / "events.csv")
        source = streaming.Csv(path)
        ledger = streaming.Journal(tmp_path / "state.json", source)
        batch = ledger.read(rows=2, watermark_column="event_time")
        acknowledgement = streaming.Acknowledgement(batch.identity, "events-consumer", batch.key, batch.checkpoint)
        voucher = streaming.Voucher(batch.identity, batch.key, batch.checkpoint, "sink-receipt-1")
        sink = Recorder(voucher)
        first = ledger.commit(batch, sink, acknowledgement)
        before = streaming.Journal(ledger.path, source).load()
        second = streaming.Journal(ledger.path, source).commit(batch, Recorder(voucher), acknowledgement)
        state = streaming.Journal(ledger.path, source).load()
        wrong = streaming.Voucher(batch.identity, "batch_" + "0" * 64, batch.checkpoint, "bad")
        fresh = streaming.Journal(tmp_path / "fresh.json", source)
        early = fresh.read(rows=2)
        observed = {
            "batch": [batch.offset, batch.more, batch.checkpoint.to_dict(), batch.frame],
            "first": first,
            "second": second,
            "keys": sink.keys,
            "durable": json.loads(ledger.path.read_text()),
            "acknowledgement": acknowledgement.to_dict(),
            "ackroundtrip": streaming.Acknowledgement.from_dict(acknowledgement.to_dict()) == acknowledgement,
            "voucher": voucher.to_dict(),
            "voucherroundtrip": streaming.Voucher.from_dict(voucher.to_dict()) == voucher,
            "state": state.to_dict(),
            "stateroundtrip": transaction.Settlement.from_dict(state.to_dict()) == state,
            "wrongreceipt": golden.capture(
                fresh.commit, early, Recorder(wrong),
                streaming.Acknowledgement(early.identity, "g", early.key, early.checkpoint),
            ),
            "adjoin": golden.capture(journal.adjoin, state, batch, source),
            "replay": golden.capture(journal.replay, before, batch, acknowledgement, source),
            "settle": golden.capture(lambda: journal.settle(before, batch).to_dict()),
            "confine": [
                golden.capture(archive.confine, source, source.identify(), source.digest(), "c", ("m1", "m2")),
                golden.capture(archive.confine, source, "src_" + "0" * 64, source.digest(), "c", ("m1", "m2")),
                golden.capture(archive.confine, source, source.identify(), "0" * 64, "c", ("m1", "m2")),
            ],
            "validate": golden.capture(ledger.validate, batch),
            "reclaim": ledger.reclaim(),
        }
        golden.check("journal", observed)

    def testconsumer(self, golden, tmp_path):
        golden.mask(IDENTITIES, r"<\1>")
        path = Events.csv(tmp_path / "events.csv")
        source = streaming.Csv(path)
        written, acknowledged = [], []
        failures = [True]

        def writer(frame, key):
            written.append((frame["event_id"].tolist(), key))

        def flaky(acknowledgement):
            if failures and failures.pop(0):
                raise OSError("transport unavailable")
            acknowledged.append(acknowledgement.to_dict())

        first = streaming.Consumer(streaming.Journal(tmp_path / "state.json", source), "events-consumer", writer, flaky)
        failed = golden.capture(first.consume, rows=2, watermark_column="event_time")
        restarted = streaming.Consumer(streaming.Journal(tmp_path / "state.json", source), "events-consumer", writer, flaky)
        handoff = restarted.handoff()
        second = restarted.consume(rows=2, watermark_column="event_time")
        final = streaming.Journal(tmp_path / "final.json", source)
        finalized = final.finalize(final.read(rows=4), lambda frame, key: None)
        pandas.DataFrame({"event_id": ["z"], "event_time": ["2026-10-20T11:00:00+00:00"], "value": [9]}).to_csv(path, index=False)
        observed = {
            "failed": failed,
            "handoff": handoff,
            "second": second,
            "written": written,
            "acknowledged": acknowledged,
            "finalized": finalized,
            "changed": golden.capture(final.read, rows=2),
        }
        golden.check("consumer", observed)
