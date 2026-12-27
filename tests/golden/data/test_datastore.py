"""Golden tests of `scmle.data.store`: snapshots, quality gates, processing."""

import datetime

import pandas

from scmle.data.store import processing
from scmle.data.store import quality
from scmle.data.store import snapshot
from scmle.storage import objectstore

CONTRACT = snapshot.Contract(
    name="orders",
    schema_version="2",
    columns={"id": "int", "amount": "float", "region": "string"},
    max_age_seconds=7200,
    keys=("id",),
)
CSV = "id,amount,region\n1,10.5,north\n2,20.0,south\n3,5.25,north\n"
TIMES = r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(\.\d+)?([+-]\d{2}:\d{2}|Z)?"


class Store:
    """Object store helpers."""

    @staticmethod
    def reader(store, key, hours=0.0):
        """A reader whose clock is `hours` after the object was modified."""
        now = snapshot.Reader.parse(
            store.head(key).modified
        ) + datetime.timedelta(hours=hours)
        return snapshot.Reader(store, clock=lambda: now)

    @staticmethod
    def prepared(store, text=CSV, hours=0.0):
        """Writes a CSV object and reads it under the contract."""
        store.put("o.csv", text.encode())
        return Store.reader(store, "o.csv", hours).read("o.csv", CONTRACT)


class TestSnapshot:
    """`snapshot`: contracts, governed reads and the read log."""

    def testsnapshot(self, golden, tmp_path):
        golden.mask(TIMES, "<time>")
        golden.mask(r"snap-[0-9a-f]{16,}", "<snapshot>")
        store = objectstore.Disk(tmp_path / "root")
        store.put("in/orders.csv", CSV.encode())
        frame, record = Store.reader(store, "in/orders.csv").read(
            "in/orders.csv", CONTRACT
        )
        child = Store.reader(store, "in/orders.csv").read(
            "in/orders.csv", CONTRACT, parents=[record]
        )[1]
        store.put("o.csv", CSV.encode())
        stale = Store.reader(store, "o.csv", hours=5).read("o.csv", CONTRACT)[1]
        store.put("d.csv", b"id,amount\n1,2.0\n")
        drifted = Store.reader(store, "d.csv").read("d.csv", CONTRACT)[1]
        free = Store.reader(store, "d.csv").read(
            "d.csv",
            snapshot.Contract(
                name="x", schema_version="1", columns={"id": "int"}
            ),
        )[1]
        store.put("x.bin", b"\x00\x01")
        log = snapshot.Log(tmp_path / "reads.jsonl")
        logged = snapshot.Reader(store, log)
        raw = logged.read("in/orders.csv", CONTRACT)[1]
        clean = logged.read("o.csv", CONTRACT, parents=[raw])[1]
        bad = [
            {"name": "", "schema_version": "1", "columns": {"a": "int"}},
            {"name": "n", "schema_version": "1", "columns": {"a": "decimal"}},
            {
                "name": "n",
                "schema_version": "1",
                "columns": {"a": "int"},
                "keys": ("b",),
            },
            {
                "name": "n",
                "schema_version": "1",
                "columns": {"a": "int"},
                "max_age_seconds": 0,
            },
        ]
        mixed = pandas.DataFrame(
            {
                "i": [1],
                "f": [1.5],
                "s": ["x"],
                "b": [True],
                "t": pandas.to_datetime(["2026-01-01"]),
                "o": [object()],
            }
        )
        observed = {
            "frame": frame,
            "record": record.encode(),
            "child": child.lineage == (record.identifier,),
            "stale": [stale.freshness, stale.age],
            "drifted": [
                drifted.conforms,
                drifted.schema_digest == CONTRACT.digest,
            ],
            "free": free.freshness,
            "unreadable": golden.capture(
                Store.reader(store, "x.bin").read, "x.bin", CONTRACT
            ),
            "missing": golden.capture(
                snapshot.Reader(store).read, "missing.csv", CONTRACT
            ),
            "trace": [
                item.identifier == expected.identifier
                for item, expected in zip(
                    log.trace(clean.identifier), (clean, raw), strict=True
                )
            ],
            "traceunknown": golden.capture(log.trace, "snap-unknown"),
            "logged": len((tmp_path / "reads.jsonl").read_text().splitlines()),
            "contract": [
                CONTRACT.digest,
                CONTRACT.mismatches(frame),
                CONTRACT.mismatches(frame.drop(columns="region")),
            ],
            "badcontracts": [
                golden.capture(lambda b: snapshot.Contract(**b), item)
                for item in bad
            ],
            "categorize": {
                name: snapshot.Contract.categorize(mixed[name])
                for name in mixed.columns
            },
            "dtypes": snapshot.Contract.dtypes(mixed),
            "fingerprint": [
                snapshot.Contract.fingerprint({"a": "int", "b": "float"}),
                snapshot.Contract.fingerprint({"b": "float", "a": "int"}),
            ],
            "parse": [
                golden.capture(snapshot.Reader.parse, text)
                for text in (
                    "2026-01-01T00:00:00Z",
                    "2026-01-01T00:00:00+02:00",
                    "nope",
                )
            ],
            "adapt": snapshot.Fetcher(store)(store.uri("in/orders.csv")),
        }
        golden.check("snapshot", observed)


class TestQuality:
    """`quality`: gates, rules, quarantine and policies."""

    def testquality(self, golden, tmp_path):
        golden.mask(TIMES, "<time>")
        golden.mask(r"snap-[0-9a-f]{16,}", "<snapshot>")
        store = objectstore.Disk(tmp_path / "root")
        observed = {}
        frame, record = Store.prepared(store)
        gate = quality.Gate(
            [
                quality.Schema(),
                quality.Freshness(),
                quality.Rows(3),
                quality.Keys(),
            ],
            store,
        )
        observed["clean"] = {
            stage.value: gate.run(
                frame, record, CONTRACT, stage
            ).report.encode()
            for stage in quality.Stage
        }
        frame, record = Store.prepared(store, hours=9)
        observed["stale"] = golden.capture(
            quality.Gate(
                [quality.Freshness(policy=quality.Severity.FAIL)], store
            ).run,
            frame,
            record,
            CONTRACT,
            quality.Stage.TRAIN,
        )
        frame, record = Store.prepared(
            store, CSV + "2,20.0,south\n4,-5.0,north\n5,5000.0,north\n"
        )
        rows = quality.Gate(
            [
                quality.Keys(policy=quality.Severity.QUARANTINE),
                quality.Range(
                    "amount", 0, 1000, policy=quality.Severity.QUARANTINE
                ),
            ],
            store,
        )
        result = rows.run(frame, record, CONTRACT, quality.Stage.INFERENCE)
        observed["quarantine"] = {
            "frame": result.frame,
            "report": result.report.encode(),
            "held": store.get(
                f"quarantine/{record.identifier}/rows-inference.csv"
            )[0],
        }
        frame, record = Store.prepared(store, "id,amount,region\n1,1.0,north\n")
        held = quality.Gate(
            [quality.Rows(5, policy=quality.Severity.QUARANTINE)], store
        )
        permissive = quality.Gate([quality.Rows(1)], store)
        observed["dataset"] = {
            "held": golden.capture(
                held.run, frame, record, CONTRACT, quality.Stage.TRAIN
            ),
            "blocked": golden.capture(
                permissive.run, frame, record, CONTRACT, quality.Stage.TRAIN
            ),
            "locate": permissive.locate(record.identifier),
            "release": golden.capture(permissive.release, record.identifier),
            "after": permissive.run(
                frame, record, CONTRACT, quality.Stage.TRAIN
            ).report.encode(),
        }
        frame, record = Store.prepared(
            store, "id,amount,region\n1,,north\n2,2.0,south\n"
        )
        warned = quality.Gate(
            [
                quality.Nulls("amount", 0.1, policy=quality.Severity.WARN),
                quality.Complete("amount", policy=quality.Severity.WARN),
            ],
            store,
        )
        observed["warn"] = warned.run(
            frame, record, CONTRACT, quality.Stage.TRAIN
        ).report.encode()
        frame, record = Store.prepared(store, CSV + "6,1.0,mars\n")
        member = quality.Gate(
            [
                quality.Membership(
                    "region",
                    ["north", "south"],
                    policy=quality.Severity.QUARANTINE,
                )
            ],
            store,
        )
        observed["membership"] = member.run(
            frame, record, CONTRACT, quality.Stage.TRAIN
        ).report.encode()
        observed["stages"] = golden.capture(
            quality.Gate(
                [quality.Rows(10, stages=[quality.Stage.TRAIN])], store
            ).run,
            frame,
            record,
            CONTRACT,
            quality.Stage.INFERENCE,
        )
        observed["errors"] = [
            golden.capture(quality.Gate, []),
            golden.capture(quality.Rows, 1, policy="explode"),
        ]
        observed["enums"] = [
            [item.value for item in quality.Severity],
            [item.value for item in quality.Stage],
        ]
        golden.check("quality", observed)


class TestProcessing:
    """`processing`: idempotent incremental processing."""

    def testprocessing(self, golden, tmp_path):
        golden.mask(TIMES, "<time>")
        store = objectstore.Disk(tmp_path / "root")

        def upper(frame):
            return frame.assign(region=frame["region"].str.upper())

        def make(**options):
            options.setdefault("sleep", lambda seconds: None)
            return processing.Processor(store, CONTRACT, upper, **options)

        store.put("input/a.csv", CSV.encode())
        store.put(
            "input/b.csv",
            b"id,amount,region\n3,5.25,north\n4,8.0,south\n4,8.0,south\n5,1.0,north\n",
        )
        first = make().run()
        second = make().run()
        store.put(
            "input/c.csv", b"id,amount,region\n6,2.0,south\n1,10.5,north\n"
        )
        third = make().run(limit=1)
        fourth = make().run()
        store.put("input/a-copy.csv", CSV.encode())
        copied = make().run()
        outputs = {
            item.key: store.get(item.key)[0]
            for item in store.catalog("output/")
        }
        checkpoint = make().restore()
        store.put("input/a.csv", (CSV + "7,1.0,south\n").encode())
        observed = {
            "runs": [
                item.encode() for item in (first, second, third, fourth, copied)
            ],
            "outputs": outputs,
            "checkpoint": checkpoint,
            "encoded": processing.Checkpoint.decode(checkpoint.encode())
            == checkpoint,
            "changed": golden.capture(make().run),
            "decodebad": golden.capture(processing.Checkpoint.decode, b"{}"),
            "matches": [
                golden.capture(
                    processing.Checkpoint.matches, "a", "a", {"format": 1}
                ),
                golden.capture(processing.Checkpoint.matches, "a", "b", {}),
            ],
        }
        golden.check("processing", observed)
