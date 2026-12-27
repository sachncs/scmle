"""Golden tests of `scmle.data.readers`: delimited, stream, tabular, registry."""

import bz2
import gzip
import lzma

import numpy
import pandas
import pyarrow

from scmle.data.readers import delimited
from scmle.data.readers import interchange
from scmle.data.readers import registry
from scmle.data.readers import sidecar
from scmle.data.readers import stream
from scmle.data.readers import tabular

BIG = 2**53 + 1
BODIES = {
    "comma": "a,b,c\n1,2,3\n4,5,6\n",
    "semicolon": "a;b\n1,5;2\n3,5;4\n",
    "pipe": "a|b|c\n1|2|3\n4|5|6\n",
    "tab": "a\tb\n1\tx\n2\ty\n",
    "thousands": "a;b\n1,500;2\n3,250;4\n",
    "ambiguous": "a,b;c\n1,2;3\n",
    "duplicate": "a,a\n1,2\n",
    "ragged": "a,b\n1,2,3\n",
    "padded": "code,v\n007,1\n010,2\n",
    "big": f"a,b\n{BIG},1\n2,2\n",
    "bigmixed": f"a\n{BIG}\n2.5\n",
    "gaps": "a,b\n1,\n,x\n3,y\n",
    "quoted": 'a,b\n"x,1",2\n"y\n2",3\n',
    "empty": "",
    "header": "a,b\n",
}


class TestDelimited:
    """`delimited`: decoding, sniffing, checking and parsing text."""

    def testtext(self, golden):
        observed = {}
        for name, body in BODIES.items():
            delimiter = golden.capture(
                lambda body=body: delimited.Delimited.sniff(body).delimiter
            )
            entry = {"sniff": delimiter}
            if isinstance(delimiter, str):
                table = delimited.Delimited(text=body, delimiter=delimiter)
                entry["records"] = golden.capture(
                    lambda table=table: list(table.records())
                )
                entry["check"] = golden.capture(table.check)
                entry["parse"] = golden.capture(table.parse)
            observed[name] = entry
        golden.check("text", observed)

    def testdecode(self, golden):
        payloads = {
            "utf8": "café,ü\n".encode(),
            "bom": "\ufeffa,b\n".encode(),
            "utf16": "a,b\n".encode("utf-16"),
            "cp1252": "caf\xe9,na\xefve\n".encode("cp1252"),
            "binary": bytes(range(256)),
            "ascii": b"a,b\n",
        }
        observed = {
            name: {
                "decode": golden.capture(
                    delimited.Payload(data=payload).decode
                ),
                "latin1": golden.capture(
                    delimited.Payload(data=payload).decode, "latin-1"
                ),
                "strict": golden.capture(
                    delimited.Payload(data=payload).strict, "utf-8"
                ),
            }
            for name, payload in payloads.items()
        }
        observed["plausible"] = [
            delimited.Payload.plausible(text)
            for text in ("café", "Ã©Ã¨", "plain", "€uro", "\x81\x8d")
        ]
        raw = pandas.Series(["1", "2", None], name="n")
        observed["settle"] = [
            golden.capture(
                delimited.Delimited.settle,
                pandas.Series([1.0, 2.0, numpy.nan], name="n"),
                raw,
            ),
            golden.capture(
                delimited.Delimited.settle,
                pandas.Series(["007", "1"], name="p"),
                pandas.Series(["007", "1"]),
            ),
            golden.capture(
                delimited.Delimited.settle,
                pandas.Series([1.5, 2.0], name="c"),
                pandas.Series(["1,500", "2,000"]),
                ",",
            ),
            golden.capture(
                delimited.Delimited.settle,
                pandas.Series([float(BIG), 1.0], name="b"),
                pandas.Series([str(BIG), "1"]),
            ),
            golden.capture(
                delimited.Delimited.settle,
                pandas.Series([float(BIG), 2.5], name="m"),
                pandas.Series([str(BIG), "2.5"]),
            ),
        ]
        golden.check("decode", observed)

    def testinflate(self, golden, tmp_path):
        body = BODIES["comma"].encode()
        writers = {
            ".csv": bytes,
            ".gz": gzip.compress,
            ".bz2": bz2.compress,
            ".xz": lzma.compress,
        }
        observed = {}
        for suffix, writer in writers.items():
            path = tmp_path / f"data{suffix}"
            path.write_bytes(writer(body))
            observed[suffix] = golden.capture(
                lambda path=path: delimited.Payload.inflate(path).data
            )
        bad = tmp_path / "bad.gz"
        bad.write_bytes(b"not gzip")
        observed["bad"] = golden.capture(
            lambda: delimited.Payload.inflate(bad).data
        )
        golden.check("inflate", observed)


class TestChunks:
    """`stream`: chunked delimited reads."""

    def teststream(self, golden, tmp_path):
        body = "a,b\n" + "".join(f"{i},{i % 3}\n" for i in range(7))
        plain = tmp_path / "s.csv"
        plain.write_text(body)
        packed = tmp_path / "s.csv.gz"
        packed.write_bytes(gzip.compress(body.encode()))
        with stream.Chunks(path=packed, rows=1).opened() as handle:
            head = handle.read(8)
        observed = {
            "opened": head,
            "detect": [
                golden.capture(
                    stream.Chunks(
                        path=plain,
                        rows=1,
                        delimiter=None,
                        **dict(zip(("encoding",), rest, strict=False)),
                    ).detect,
                    value,
                )
                for value, *rest in (
                    (b"a,b",),
                    ("\ufeffa".encode(),),
                    ("a".encode("utf-16"),),
                    (b"\xe9t\xe9",),
                    (b"x", "latin-1"),
                )
            ],
            "frames": golden.capture(
                lambda: list(stream.Chunks(path=plain, rows=3).frames())
            ),
            "gzipframes": golden.capture(
                lambda: list(
                    stream.Chunks(
                        path=packed, rows=4, delimiter=";" if False else None
                    ).frames()
                )
            ),
            "delimiter": golden.capture(
                lambda: list(
                    stream.Chunks(path=plain, rows=10, delimiter=",").frames()
                )
            ),
            "zero": golden.capture(
                lambda: list(stream.Chunks(path=plain, rows=0).frames())
            ),
            "split": golden.capture(
                lambda: list(
                    stream.Chunks(path=plain, rows=2).split(
                        iter([["a", "b"], ["1", "2"], ["3", "4"], ["5", "6"]])
                    )
                )
            ),
            "render": stream.Chunks.render(
                ["a", "b"], [["1", "x,y"], ["2", 'q"']], ","
            ),
        }
        golden.check("stream", observed)


class TestTabular:
    """`tabular`: file readers, hashes and manifests."""

    def testformats(self, golden, tmp_path):
        frame = pandas.DataFrame(
            {"a": [1, 2, 3], "b": ["x", "y", None], "c": [0.5, numpy.inf, -1.0]}
        )
        frame.to_csv(tmp_path / "f.csv", index=False)
        frame.to_csv(tmp_path / "f.tsv", index=False, sep="\t")
        frame.to_json(tmp_path / "f.json", orient="records")
        frame.to_json(tmp_path / "f.jsonl", orient="records", lines=True)
        frame.to_parquet(tmp_path / "f.parquet", index=False)
        frame.to_feather(tmp_path / "f.feather")
        (tmp_path / "f.txt").write_text("x")
        (tmp_path / "empty.csv").write_text("a,b\n")
        loader = tabular.Loader()
        names = [
            "f.csv",
            "f.tsv",
            "f.json",
            "f.jsonl",
            "f.parquet",
            "f.feather",
            "f.txt",
            "empty.csv",
            "missing.csv",
        ]
        observed = {
            "extensions": loader.extensions(),
            "pick": {
                name: golden.capture(
                    lambda n: type(loader.pick(tmp_path / n)).__name__, name
                )
                for name in names
            },
            "read": {
                name: golden.capture(tabular.Loader().load, tmp_path / name)
                for name in names
            },
            "stream": {
                name: golden.capture(
                    lambda n: list(loader.stream(tmp_path / n, 2)), name
                )
                for name in ("f.csv", "f.jsonl", "f.parquet", "f.json")
            },
            "streamzero": golden.capture(
                lambda: list(loader.stream(tmp_path / "f.csv", 0))
            ),
            "rawhash": tabular.Location.parse(tmp_path / "f.csv").digest(),
            "rawhashremote": tabular.Location.parse("s3://b/k.csv").digest(),
            "rawhashmissing": tabular.Location.parse(
                tmp_path / "none.csv"
            ).digest(),
        }
        golden.check("formats", observed)

    def testidentity(self, golden):
        frame = pandas.DataFrame(
            {"a": [1, 2], "b": ["x", "y"], "c": [numpy.inf, 1.0]}
        )
        manifest = tabular.Snapshot(
            frame=frame, uri="s3://bucket/data.csv"
        ).manifest("a")
        observed = {
            "schemahash": tabular.Snapshot(frame=frame).schema(),
            "datahash": tabular.Snapshot(frame=frame).content(),
            "datahashindex": tabular.Snapshot(
                frame=frame.set_axis([5, 6])
            ).content(),
            "canonicalize": {
                uri: tabular.Location.parse(uri).uri
                for uri in (
                    "",
                    "<memory>",
                    "<in-memory>",
                    "S3://B/k",
                    "https://h/p?q",
                )
            },
            "semantic": {
                uri: tabular.Location.parse(uri).semantic()
                for uri in ("", "S3://B/k", "/abs/path.csv", "gs://x")
            },
            "identify": tabular.Snapshot(
                frame=frame, uri="s3://bucket/data.csv"
            ).identify(),
            "identifymemory": tabular.Snapshot(frame=frame, uri="").identify(),
            "manifest": manifest,
            "manifestmemory": tabular.Snapshot(frame=frame).manifest(
                "a", "image"
            ),
            "sanitize": tabular.Snapshot(frame=frame).sanitize(),
        }
        golden.check("identity", observed)


class TestInterchange:
    """`interchange`: in-memory table conversion."""

    def testinterchange(self, golden):
        frame = pandas.DataFrame({"a": [1, 2], "b": ["x", "y"]})
        table = pyarrow.table({"a": [1, 2], "b": ["x", "y"]})
        observed = {
            "tablelike": [
                interchange.Table(data=value).tabular()
                for value in (frame, table, [1], "path.csv", {"a": 1})
            ],
            "frame": [
                golden.capture(interchange.Table(data=value).frame)
                for value in (frame, table, [1, 2], "x")
            ],
        }
        golden.check("interchange", observed)


class TestRegistry:
    """`registry`: source snapshots, compatibility and the durable store."""

    def testregistry(self, golden, tmp_path):
        frame = pandas.DataFrame({"a": [1, 2], "b": ["x", "y"]})
        manifest = tabular.Snapshot(
            frame=frame, uri="s3://bucket/data.csv"
        ).manifest("a")
        first = registry.Observation.restore(
            manifest, {"a": "int64", "b": "object"}, "2026-01-01T00:00:00+00:00"
        )
        wider = frame.assign(c=[1.0, 2.0]).drop(columns="b")
        second = registry.Observation.restore(
            tabular.Snapshot(frame=wider, uri="s3://bucket/data.csv").manifest(
                "a"
            ),
            {"a": "float64", "c": "float64"},
            "2026-01-02T00:00:00+00:00",
        )
        sources = registry.Sources()
        sources.register(first)
        sources.register(first)
        store = registry.Registry(path=tmp_path / "registry.json")
        compatibility = store.register(first)
        update = store.register(second)
        (tmp_path / "bad.json").write_text("{")
        observed = {
            "first": first.encode(),
            "fromdict": registry.Observation.decode(first.encode()) == first,
            "diffnew": registry.Compatibility.diff(None, first).encode(),
            "diff": registry.Compatibility.diff(first, second).encode(),
            "diffsame": registry.Compatibility.diff(first, first).encode(),
            "status": [
                registry.Compatibility.diff(first, second).status,
                registry.Compatibility.diff(first, second).compatible,
            ],
            "latest": sources.latest(first.source),
            "latestnone": sources.latest("unknown"),
            "compatibility": sources.compatibility(second).encode(),
            "sources": sources.encode(),
            "json": sources.canonical(),
            "parse": registry.Sources.parse(sources.canonical()) == sources,
            "parsebad": golden.capture(registry.Sources.parse, "[]"),
            "store": [compatibility.encode(), update.encode()],
            "load": store.load().encode(),
            "loadbad": golden.capture(
                registry.Registry(path=tmp_path / "bad.json").load
            ),
            "conflict": golden.capture(
                sources.register,
                registry.Observation.restore(
                    manifest, {"a": "int8"}, "2026-01-03T00:00:00+00:00"
                ),
            ),
        }
        golden.check("registry", observed)

    def testsidecar(self, golden, tmp_path):
        car = sidecar.Sidecar(path=tmp_path / "state.json")
        with car.lock():
            locked = car.lockfile.exists()
        golden.check(
            "sidecar",
            {
                "lockfile": car.lockfile,
                "pending": car.pending,
                "locked": locked,
            },
        )
