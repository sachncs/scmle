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
from scmle.data.readers.streaming import feed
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
                "event_time": [
                    f"2026-10-20T10:0{i}:00+00:00" for i in range(4)
                ],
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
        events = [
            Events.event("a", 1, 0),
            Events.event("b", 2, 3),
            Events.event("c", 3, 1),
        ]
        source = incremental.Replay("memory://events", events).identity
        checkpoint = incremental.Checkpoint(
            source=source, sequence=1, watermark="2026-10-20T10:00:00+00:00"
        )
        observed = {
            "parse": [
                golden.capture(timeline.Event.parse, value, "t")
                for value in (
                    "2026-10-20T10:00:00Z",
                    "2026-10-20T12:00:00+02:00",
                    "2026-10-20",
                    " ",
                    5,
                )
            ],
            "event": [item.encode() for item in events],
            "fromdict": incremental.Event.decode(events[0].encode())
            == events[0],
            "badevent": [
                golden.capture(
                    incremental.Event,
                    identifier="",
                    sequence=1,
                    occurred="2026-10-20T10:00:00Z",
                ),
                golden.capture(
                    incremental.Event,
                    identifier="x",
                    sequence=-1,
                    occurred="2026-10-20T10:00:00Z",
                ),
                golden.capture(
                    incremental.Event,
                    identifier="x",
                    sequence=1,
                    occurred="bad",
                ),
            ],
            "checkpoint": checkpoint.encode(),
            "checkpointfromdict": incremental.Checkpoint.decode(
                checkpoint.encode()
            )
            == checkpoint,
            "bind": golden.capture(
                lambda: incremental.Checkpoint(source="").bind(source)
            ),
            "bindsame": checkpoint.bind(source).encode(),
            "bindother": golden.capture(checkpoint.bind, "src_" + "0" * 64),
            "horizon": [
                incremental.Checkpoint(source=source).horizon(events),
                incremental.Checkpoint(
                    source=source, watermark="2026-10-20T11:00:00+00:00"
                ).horizon(events),
            ],
            "forward": checkpoint.forward(events).encode(),
            "batch": incremental.Batch(
                identity=source, events=tuple(events), checkpoint=checkpoint
            ).identities,
            "lateness": [item.value for item in incremental.Lateness],
        }
        golden.check("timeline", observed)


class TestIncremental:
    """`incremental`: replay and stream sources, ledger and ingestor."""

    def testsources(self, golden):
        replay = incremental.Replay(
            "memory://events",
            [
                Events.event("a", 1, 0),
                Events.event("b", 2, 1),
                Events.event("b", 3, 2),
                Events.event("c", 4, 3),
            ],
        )
        first = replay.read(limit=2)
        second = replay.read(first.checkpoint, first.identities, limit=2)
        records = [Events.event("late", 1, 0), Events.event("fresh", 3, 2)]
        identity = incremental.Replay("memory://events", records).identity
        checkpoint = incremental.Checkpoint(
            source=identity, sequence=2, watermark="2026-10-20T10:01:00+00:00"
        )
        calls = []
        pages = {
            0: (Events.event("a", 1, 0), Events.event("b", 2, 1)),
            2: (Events.event("c", 3, 2),),
        }

        def poll(uri, position, limit):
            calls.append((uri, position.sequence, limit))
            if len(calls) == 1:
                raise OSError("unavailable")
            return pages.get(position.sequence, ())

        broker = incremental.Stream(
            "kafka://cluster/orders", poll, budget=connectors.Retries(limit=1)
        )
        polled = broker.read(limit=2)
        unbounded = incremental.Stream(
            "pulsar://c/t",
            lambda uri, position, limit: (
                Events.event("a", 1, 0),
                Events.event("b", 2, 1),
            ),
        )
        observed = {
            "identity": replay.identity,
            "first": first,
            "second": second,
            "unconsumed": list(replay.unconsumed()),
            "policies": {
                policy.value: golden.capture(
                    incremental.Replay("memory://events", records, policy).read,
                    checkpoint,
                )
                for policy in incremental.Lateness
            },
            "stream": [
                polled,
                broker.read(polled.checkpoint, polled.identities, limit=2),
            ],
            "calls": calls,
            "unconsumedstream": golden.capture(unbounded.unconsumed),
            "oversized": golden.capture(unbounded.read, limit=1),
            "crossed": golden.capture(
                broker.read, incremental.Checkpoint(source=identity)
            ),
        }
        golden.check("sources", observed)

    def testledger(self, golden, tmp_path):
        source = incremental.Replay(
            "memory://events",
            [Events.event("a", 1, 0), Events.event("b", 2, 1)],
        )
        ledger = incremental.Ledger(
            path=tmp_path / "ingestion.json", identity=source.identity
        )
        batch = ledger.read(source, limit=1)
        committed = ledger.commit(batch)
        retried = ledger.commit(batch)
        sink = incremental.Ledger(
            path=tmp_path / "sink.json", identity=source.identity
        )
        written = []
        accepted = sink.finalize(
            (Events.event("b", 2, 1), Events.event("a", 1, 0)), written.extend
        )
        repeated = sink.finalize(
            (Events.event("a", 1, 0), Events.event("b", 2, 1)), written.extend
        )
        other = incremental.Replay("memory://other", [Events.event("z", 1, 0)])

        observed = {
            "batch": batch,
            "committed": committed.encode(),
            "same": committed
            == retried
            == incremental.Ledger(
                path=ledger.path, identity=source.identity
            ).load(),
            "next": ledger.read(source),
            "stored": json.loads(ledger.path.read_text()),
            "finalize": [accepted.encode(), repeated.encode()],
            "written": [item.identifier for item in written],
            "crossed": golden.capture(ledger.read, other),
            "reclaim": ledger.reclaim(),
            "publish": golden.capture(
                store.Ledger.publish, tmp_path / "p.json", {"b": 1, "a": [1]}
            ),
            "published": (tmp_path / "p.json").read_text(),
            "partition": evidence.Settlement(
                checkpoint=incremental.Checkpoint(source=source.identity),
                seen=("b",),
            ).partition(
                [
                    Events.event("a", 1, 0),
                    Events.event("b", 2, 1),
                    Events.event("a", 3, 2),
                ]
            ),
            "settlement": evidence.Settlement.decode(committed.encode())
            == committed,
        }
        golden.check("ledger", observed)

    def testingestor(self, golden, tmp_path):
        source = incremental.Replay(
            "memory://events",
            [Events.event("a", 1, 0), Events.event("b", 2, 1)],
        )
        ledger = incremental.Ledger(
            path=tmp_path / "consumer.json", identity=source.identity
        )
        written, acknowledged = [], []
        consumer = incremental.Ingestor(
            source, ledger, "orders-worker", written.extend, acknowledged.append
        )
        result = consumer.consume(limit=2)
        failing = incremental.Ledger(
            path=tmp_path / "failing.json", identity=source.identity
        )

        def refuse(acknowledgement):
            raise OSError("ack transport down")

        broken = incremental.Ingestor(
            source, failing, "orders-worker", lambda items: None, refuse
        )
        observed = {
            "result": result.encode(),
            "written": [item.identifier for item in written],
            "acknowledged": [item.encode() for item in acknowledged],
            "handoff": consumer.handoff(),
            "again": consumer.consume(limit=2).encode(),
            "broken": golden.capture(broken.consume, limit=2),
            "pending": failing.pending.exists(),
            "reclaimed": failing.reclaim(),
            "ackfromdict": golden.capture(
                lambda: (
                    evidence.Acknowledgement.decode(acknowledged[0].encode())
                    == acknowledged[0]
                )
            ),
        }
        golden.check("ingestor", observed)


class TestProgress:
    """`streaming.progress` and `.sampling`: checkpoints and hashing samples."""

    def testprogress(self, golden):
        frame = pandas.DataFrame(
            {
                "t": ["2026-10-20T10:00:00+00:00", "2026-10-20T10:05:00+00:00"],
                "v": [1, 2],
            }
        )
        checkpoint = progress.Checkpoint(
            source="src_" + "1" * 64,
            digests={"snapshot": "a" * 64},
            offset=2,
            watermark="2026-10-20T10:00:00+00:00",
            column="t",
        )
        origin = progress.Checkpoint(
            source="src", digests={"snapshot": "a" * 64}
        )
        observed = {
            "assay": [
                golden.capture(progress.Checkpoint.assay, value, "d")
                for value in ("a" * 64, "A" * 64, "a" * 3, "g" * 64)
            ],
            "validate": [
                golden.capture(progress.Checkpoint.parse, value, "w")
                for value in (
                    "2026-10-20T10:00:00Z",
                    "2026-10-20T10:00:00",
                    "",
                    "x",
                )
            ],
            "advance": [
                golden.capture(origin.advance, frame, "t"),
                golden.capture(
                    dataclasses.replace(
                        origin, watermark="2026-10-21T00:00:00+00:00"
                    ).advance,
                    frame,
                    "t",
                ),
                golden.capture(origin.advance, frame, None),
                golden.capture(origin.advance, frame, "v"),
            ],
            "checkpoint": checkpoint.encode(),
            "fromdict": progress.Checkpoint.decode(checkpoint.encode())
            == checkpoint,
        }
        golden.check("progress", observed)

    def testsampling(self, golden, tmp_path):
        positions = numpy.arange(10, dtype=numpy.int64)
        path = tmp_path / "s.parquet"
        pandas.DataFrame(
            {"a": numpy.arange(200), "y": numpy.arange(200) % 2}
        ).to_parquet(path, index=False)
        kept, totals = sampling.Sampler(
            fraction=0.2, seed=3, development=50, locked=20
        ).sweep(streaming.Chunked(path))
        buffer = pandas.DataFrame({"priority": [0.5, 0.01]})
        observed = {
            "scramble": sampling.Sampler(fraction=0.3, seed=7).scramble(
                positions
            ),
            "allot": sampling.Sampler(fraction=0.3, seed=7).allot(positions),
            "budgets": [
                (sampler.development, sampler.locked)
                for sampler in (
                    sampling.Sampler.budget(10, 0.01, 0.2, 0),
                    sampling.Sampler.budget(10, 1.0, 0.2, 0),
                    sampling.Sampler.budget(500, 0.5, 0.1, 0),
                )
            ],
            "retain": golden.capture(
                sampling.Sampler.retain,
                None,
                pandas.DataFrame({"priority": [0.3, 0.1, 0.2]}),
                2,
            ),
            "retainbuffer": golden.capture(
                sampling.Sampler.retain,
                buffer,
                pandas.DataFrame({"priority": [0.05]}),
                2,
            ),
            "retainmissing": golden.capture(
                sampling.Sampler.retain,
                None,
                pandas.DataFrame({"x": [3, 1, 2]}),
                2,
            ),
            "sweep": [kept.sort_index(), totals],
            "constants": [
                sampling.DEVELOPMENT,
                sampling.LOCKED,
                sampling.MIN_SAMPLE_ROWS,
                sampling.SPLIT_COLUMN,
            ],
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
        first = source.read(rows=2, column="event_time")
        second = source.read(first.checkpoint, rows=2, column="event_time")
        start = source.rebind(None, source.digest())
        changed = dataclasses.replace(
            first.checkpoint, digests={"snapshot": "0" * 64}
        )
        observed = {
            "locate": {
                name: golden.capture(
                    lambda n: type(feed.Feed.locate(tmp_path / n)).__name__,
                    name,
                )
                for name in (
                    "events.csv",
                    "events.jsonl",
                    "events.parquet",
                    "t.xlsx",
                    "none.parquet",
                )
            },
            "batches": {
                name: [
                    len(batch)
                    for batch in feed.Feed.locate(tmp_path / name).batches(
                        rows=3
                    )
                ]
                for name in ("events.csv", "events.jsonl", "events.parquet")
            },
            "shape": {
                name: feed.Feed.locate(tmp_path / name).shape()
                for name in ("events.csv", "events.jsonl", "events.parquet")
            },
            "footprint": feed.Feed.locate(
                tmp_path / "events.parquet"
            ).footprint(),
            "digest": source.digest(),
            "first": [
                first.offset,
                first.checkpoint.encode(),
                first.more,
                first.frame,
            ],
            "second": [second.offset, second.checkpoint.encode(), second.more],
            "changed": golden.capture(
                source.read, changed, rows=2, column="event_time"
            ),
            "column": golden.capture(
                source.read, first.checkpoint, rows=2, column="value"
            ),
            "align": [
                golden.capture(start.align, "event_time"),
                golden.capture(first.checkpoint.align, None),
                golden.capture(first.checkpoint.align, "other"),
            ],
            "pick": golden.capture(
                source.pick, dataclasses.replace(start, offset=1), 2
            ),
            "pickend": golden.capture(
                source.pick, dataclasses.replace(start, offset=4), 2
            ),
            "rebind": golden.capture(
                lambda: source.rebind(None, source.digest()).encode()
            ),
            "rebindother": golden.capture(
                source.rebind,
                progress.Checkpoint(
                    source="src_" + "0" * 64, digests={"snapshot": "a" * 64}
                ),
                source.digest(),
            ),
        }
        golden.check("feed", observed)

    def testjournal(self, golden, tmp_path):
        golden.mask(IDENTITIES, r"<\1>")
        path = Events.csv(tmp_path / "events.csv")
        source = streaming.Csv(path)
        ledger = streaming.Journal(path=tmp_path / "state.json", source=source)
        batch = ledger.read(rows=2, column="event_time")
        acknowledgement = streaming.Acknowledgement(
            source=batch.identity,
            consumer="events-consumer",
            batch=batch.key,
            checkpoint=batch.checkpoint,
        )
        voucher = streaming.Voucher(
            source=batch.identity,
            batch=batch.key,
            checkpoint=batch.checkpoint,
            receipt="sink-receipt-1",
        )
        sink = Recorder(voucher)
        first = ledger.commit(batch, sink, acknowledgement)
        before = streaming.Journal(path=ledger.path, source=source).load()
        second = streaming.Journal(path=ledger.path, source=source).commit(
            batch, Recorder(voucher), acknowledgement
        )
        state = streaming.Journal(path=ledger.path, source=source).load()
        wrong = streaming.Voucher(
            source=batch.identity,
            batch="batch_" + "0" * 64,
            checkpoint=batch.checkpoint,
            receipt="bad",
        )
        fresh = streaming.Journal(path=tmp_path / "fresh.json", source=source)
        early = fresh.read(rows=2)
        observed = {
            "batch": [
                batch.offset,
                batch.more,
                batch.checkpoint.encode(),
                batch.frame,
            ],
            "first": first,
            "second": second,
            "keys": sink.keys,
            "durable": json.loads(ledger.path.read_text()),
            "acknowledgement": acknowledgement.encode(),
            "ackroundtrip": streaming.Acknowledgement.decode(
                acknowledgement.encode()
            )
            == acknowledgement,
            "voucher": voucher.encode(),
            "voucherroundtrip": streaming.Voucher.decode(voucher.encode())
            == voucher,
            "state": state.encode(),
            "stateroundtrip": transaction.Settlement.decode(state.encode())
            == state,
            "wrongreceipt": golden.capture(
                fresh.commit,
                early,
                Recorder(wrong),
                streaming.Acknowledgement(
                    source=early.identity,
                    consumer="g",
                    batch=early.key,
                    checkpoint=early.checkpoint,
                ),
            ),
            "adjoin": golden.capture(state.adjoin, batch, source.identify()),
            "replay": golden.capture(
                before.replay, batch, acknowledgement, source.identify()
            ),
            "settle": golden.capture(lambda: before.settle(batch).encode()),
            "confine": [
                golden.capture(
                    ledger.confine,
                    source.identify(),
                    source.digest(),
                    "c",
                    ("m1", "m2"),
                ),
                golden.capture(
                    ledger.confine,
                    "src_" + "0" * 64,
                    source.digest(),
                    "c",
                    ("m1", "m2"),
                ),
                golden.capture(
                    ledger.confine,
                    source.identify(),
                    "0" * 64,
                    "c",
                    ("m1", "m2"),
                ),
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
            acknowledged.append(acknowledgement.encode())

        first = streaming.Consumer(
            streaming.Journal(path=tmp_path / "state.json", source=source),
            "events-consumer",
            writer,
            flaky,
        )
        failed = golden.capture(first.consume, rows=2, column="event_time")
        restarted = streaming.Consumer(
            streaming.Journal(path=tmp_path / "state.json", source=source),
            "events-consumer",
            writer,
            flaky,
        )
        handoff = restarted.handoff()
        second = restarted.consume(rows=2, column="event_time")
        final = streaming.Journal(path=tmp_path / "final.json", source=source)
        finalized = final.finalize(final.read(rows=4), lambda frame, key: None)
        pandas.DataFrame(
            {
                "event_id": ["z"],
                "event_time": ["2026-10-20T11:00:00+00:00"],
                "value": [9],
            }
        ).to_csv(path, index=False)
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
