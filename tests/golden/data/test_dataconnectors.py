"""Golden tests of `scmle.data.readers.connectors`."""

import gzip
import hashlib
import io
import sqlite3

import pandas

from scmle.data.readers import connectors
from scmle.data.readers.connectors import bucket
from scmle.data.readers.connectors import database
from scmle.data.readers.connectors import failure
from scmle.data.readers.connectors import filesystem
from scmle.data.readers.connectors import locator
from scmle.data.readers.connectors import stream

FRAME = pandas.DataFrame({"id": [1, 2, 3, 4], "label": ["a", "b", "c", "d"]})


class Pages:
    """Path-independent summaries of connector pages."""

    @staticmethod
    def summary(page):
        """The schema, rows, flags and offset of one page."""
        return {
            "schema": page.schema.encode(),
            "rows": page.rows,
            "more": page.more,
            "offset": page.checkpoint.offset,
            "digest": page.digest,
        }

    @staticmethod
    def gone(uri):
        """An object read that always fails."""
        raise OSError(f"gone: {uri}")

    @staticmethod
    def walk(connector, limit=2):
        """Reads every page of a connector."""
        pages = [connector.read(limit=limit)]
        while pages[-1].more:
            pages.append(connector.read(pages[-1].checkpoint, limit=limit))
        return pages


class TestLocator:
    """`locator`: URIs, identities and bookmarks."""

    def testlocator(self, golden):
        uris = [
            "s3://Bucket/Key.csv",
            "HTTPS://example.test/a/../b.csv",
            "gs://b/k?x=1",
            "warehouse://db/t",
        ]
        identity = locator.Locator.canonicalize(
            "s3://bucket/key.csv"
        ).identify()
        cursor = locator.Bookmark(offset=7, identity=identity).encode()
        mark = connectors.Bookmark(offset=2)
        observed = {
            "canonicalize": {
                uri: golden.capture(
                    lambda uri=uri: locator.Locator.canonicalize(uri).uri
                )
                for uri in [*uris, ""]
            },
            "identify": {
                uri: golden.capture(
                    lambda uri=uri: locator.Locator.canonicalize(uri).identify()
                )
                for uri in uris
            },
            "bookmark": cursor,
            "unwrap": [
                golden.capture(
                    lambda value=value: (
                        (parsed := locator.Bookmark.decode(value)).identity,
                        parsed.offset,
                    )
                )
                for value in (cursor, "garbage", "")
            ],
            "badbookmark": [
                golden.capture(
                    lambda: locator.Bookmark(
                        offset=-1, identity=identity
                    ).encode()
                ),
                golden.capture(
                    lambda: locator.Bookmark(offset=1, identity="x").encode()
                ),
            ],
            "mark": mark,
            "bind": golden.capture(mark.bind, identity),
            "seal": golden.capture(mark.bind(identity).seal, "ab" * 32),
            "advance": golden.capture(mark.advance, 3),
            "advancenegative": golden.capture(mark.advance, -1),
            "badmark": golden.capture(connectors.Bookmark, offset=-1),
        }
        golden.check("locator", observed)


class TestFailure:
    """`failure`: connector errors and retries."""

    def testfailure(self, golden):
        calls = []

        def flaky():
            calls.append(1)
            if len(calls) < 3:
                raise OSError("transient")
            return "ok"

        def broken():
            raise OSError("down")

        def refused():
            raise connectors.ConnectorError("refused", "nope", "s3://b/k")

        error = connectors.ConnectorError(
            "code", "message", "s3://b/k", {"n": 1}
        )
        observed = {
            "retries": [
                failure.Retries(),
                golden.capture(failure.Retries, limit=-1),
                golden.capture(failure.Retries, limit=1, delay=-1.0),
            ],
            "attempts": failure.Retries(limit=3).attempts,
            "flaky": [
                golden.capture(
                    failure.Retries(limit=2).persevere, flaky, "op", "s3://b/k"
                ),
                len(calls),
            ],
            "broken": golden.capture(
                failure.Retries(limit=1).persevere, broken, "op", "s3://b/k"
            ),
            "brokenserialized": golden.capture(
                lambda: failure.Retries(limit=0).persevere(
                    broken, "op", "s3://b/k"
                )
            ),
            "refused": golden.capture(
                failure.Retries(limit=3).persevere, refused, "op", "s3://b/k"
            ),
            "serialize": error.encode(),
            "retryerror": connectors.RetryError(
                "s3://b/k", "op", 2, OSError("x")
            ).encode(),
            "scheme": connectors.SchemeError(
                "ftp://x", "ftp", ("s3", "gs")
            ).encode(),
            "checkpoint": connectors.CheckpointError(
                "bad", "bad cursor", "s3://b/k", {"offset": 1}
            ).encode(),
        }
        golden.check("failure", observed)


class TestFilesystem:
    """`filesystem`: local file connector."""

    def testfilesystem(self, golden, tmp_path):
        csv = tmp_path / "source.csv"
        FRAME.to_csv(csv, index=False)
        parquet = tmp_path / "source.parquet"
        FRAME.to_parquet(parquet, index=False)
        connector = connectors.Filesystem(csv)
        observed = {
            "checksum": filesystem.Filesystem(csv).digest(),
            "checksumsmall": filesystem.Filesystem(csv).digest(chunk=3),
            "schema": connector.schema().encode(),
            "digest": connector.digest(),
            "pages": [Pages.summary(page) for page in Pages.walk(connector)],
            "parquet": [
                Pages.summary(page)
                for page in Pages.walk(connectors.Filesystem(parquet), 3)
            ],
            "remote": golden.capture(
                connectors.Filesystem, "s3://bucket/source.csv"
            ),
            "missing": golden.capture(
                lambda: connectors.Filesystem(tmp_path / "none.csv").schema()
            ),
            "badlimit": golden.capture(connector.read, limit=0),
            "sameidentity": connectors.Filesystem(csv).identity
            == connectors.Filesystem(csv.as_uri()).identity,
        }
        first = connector.read(limit=2)
        csv.write_text("id,label\n9,z\n")
        observed["changed"] = golden.capture(
            connector.read, first.checkpoint, limit=2
        )
        other = tmp_path / "other.csv"
        FRAME.to_csv(other, index=False)
        observed["crossed"] = golden.capture(
            connectors.Filesystem(other).read, first.checkpoint, limit=2
        )
        golden.check("filesystem", observed)


class TestBucket:
    """`bucket`: object-store connector and decoding."""

    def testbucket(self, golden):
        payload = FRAME.to_csv(index=False).encode()
        buffer = io.BytesIO()
        FRAME.to_parquet(buffer, index=False)
        connector = connectors.Bucket(
            "s3://bucket/source.csv", lambda uri: payload
        )
        observed = {
            "unpack": {
                name: golden.capture(bucket.Bucket.unpack, uri, data)
                for name, (uri, data) in {
                    "csv": ("s3://b/x.csv", payload),
                    "gzip": ("s3://b/x.csv.gz", gzip.compress(payload)),
                    "tsv": (
                        "s3://b/x.tsv",
                        FRAME.to_csv(index=False, sep="\t").encode(),
                    ),
                    "jsonl": (
                        "s3://b/x.jsonl",
                        FRAME.to_json(orient="records", lines=True).encode(),
                    ),
                    "json": (
                        "s3://b/x.json",
                        FRAME.to_json(orient="records").encode(),
                    ),
                    "parquet": ("s3://b/x.parquet", buffer.getvalue()),
                    "xls": ("s3://b/x.xls", b"data"),
                    "corrupt": ("s3://b/x.parquet", b"junk"),
                }.items()
            },
            "identity": connector.identity,
            "schema": connector.schema().encode(),
            "load": connector.load(),
            "fetch": connector.fetch(),
            "pages": [Pages.summary(page) for page in Pages.walk(connector)],
            "scheme": golden.capture(
                connectors.Bucket, "ftp://x/y.csv", lambda uri: payload
            ),
            "failing": golden.capture(
                lambda: connectors.Bucket("s3://b/x.csv", Pages.gone).schema()
            ),
            "notbytes": golden.capture(
                lambda: connectors.Bucket(
                    "s3://b/x.csv", lambda uri: "text"
                ).schema()
            ),
        }
        golden.check("bucket", observed)


class TestDatabase:
    """`database`: DB-API connector and its guards."""

    def testdatabase(self, golden, tmp_path):
        path = tmp_path / "source.sqlite"
        with sqlite3.connect(path) as connection:
            connection.execute("CREATE TABLE records (id INTEGER, label TEXT)")
            connection.executemany(
                "INSERT INTO records VALUES (?, ?)",
                [(1, "a"), (2, "b"), (3, "c")],
            )
        connection.close()
        connector = connectors.Database(
            "sqlite://source",
            "SELECT id, label FROM records ORDER BY id",
            lambda: sqlite3.connect(path),
        )
        hasher = hashlib.sha256()
        database.Database.feed(hasher, [(1, "a"), (None, 2.5)])
        queries = [
            "SELECT 1",
            "with t as (select 1) select * from t",
            "DELETE FROM x",
            "SELECT 1; SELECT 2",
            "select 'drop table' from x",
            "-- comment\nselect 1",
            "INSERT INTO x VALUES (1)",
            "",
        ]
        observed = {
            "readonly": {
                query: golden.capture(
                    database.Database.readonly, query, "sqlite://s"
                )
                for query in queries
            },
            "feed": hasher.hexdigest(),
            "release": golden.capture(database.Database.release, None, None),
            "identity": connector.identity,
            "schema": connector.schema().encode(),
            "introspect": connector.introspect().encode(),
            "snapshot": connector.snapshot(),
            "fingerprint": connector.fingerprint(),
            "pages": [Pages.summary(page) for page in Pages.walk(connector)],
            "scheme": golden.capture(
                connectors.Database,
                "s3://bucket/source",
                "SELECT 1",
                lambda: None,
            ),
            "write": golden.capture(
                connectors.Database,
                "sqlite://s",
                "DROP TABLE records",
                lambda: None,
            ),
        }
        golden.check("database", observed)


class TestRanged:
    """`stream`: ranged JSON-lines connector."""

    def teststream(self, golden):
        payload = b'{"id":1,"label":"a"}\n{"id":2,"label":"b"}\n{"id":3,"label":"c"}\n'
        connector = connectors.Stream(
            "s3://bucket/events.jsonl",
            lambda uri, start, end: payload[start:end],
            lambda uri: len(payload),
            chunk=10,
        )
        observed = {
            "classify": [
                stream.Stream.classify(value)
                for value in (1, 1.5, "x", True, None, [1], {"a": 1})
            ],
            "interpret": [
                golden.capture(stream.Stream.interpret, records, "s3://b/k")
                for records in (
                    [(b'{"a":1}', 0), (b'{"a":2}', 8)],
                    [(b'{"a":1}', 0), (b'{"b":2}', 8)],
                    [(b"nope", 0)],
                    [(b"[1]", 0)],
                )
            ],
            "identity": connector.identity,
            "measure": connector.measure(),
            "fetch": connector.fetch(0, 10),
            "schema": connector.schema().encode(),
            "pages": [Pages.summary(page) for page in Pages.walk(connector)],
        }
        for name, data in (
            ("corrupt", b'{"id":1}\nnot-json\n'),
            ("changed", b'{"id":1}\n{"label":"a"}\n'),
        ):
            broken = connectors.Stream(
                "https://example.test/e.ndjson",
                lambda uri, s, e, data=data: data[s:e],
                lambda uri, data=data: len(data),
            )
            observed[name] = golden.capture(broken.read, limit=2)
        oversized = b'{"id":"' + b"x" * 12 + b'"}'
        observed["oversized"] = golden.capture(
            connectors.Stream(
                "s3://b/e.jsonl",
                lambda uri, s, e: oversized[s:e],
                lambda uri: len(oversized),
                chunk=4,
                limit=8,
            ).read,
            limit=1,
        )
        golden.check("stream", observed)


class TestLakehouse:
    """`lakehouse`: injected warehouse engine connector."""

    def testlakehouse(self, golden):
        schema = connectors.Columns.infer(FRAME)

        def batch(query, offset, limit):
            selected = FRAME.iloc[offset : offset + limit]
            rows = tuple(selected.itertuples(index=False, name=None))
            return schema, rows, offset + len(rows) < len(FRAME)

        connector = connectors.Lakehouse(
            "warehouse://analytics/records",
            "select * from records",
            lambda query: schema,
            batch,
        )
        observed = {
            "identity": connector.identity,
            "schema": connector.schema().encode(),
            "pages": [Pages.summary(page) for page in Pages.walk(connector)],
            "vet": golden.capture(connector.vet, schema),
            "badrows": golden.capture(
                connectors.Lakehouse(
                    "lakehouse://b/r",
                    "q",
                    lambda query: schema,
                    lambda query, offset, limit: (schema, ((1,),), False),
                ).read,
                limit=2,
            ),
            "columns": [
                golden.capture(connectors.Columns, columns=()),
                golden.capture(
                    connectors.Columns,
                    columns=(connectors.Field(name="a", kind="int"),) * 2,
                ),
                golden.capture(connectors.Field, name="", kind="int"),
            ],
            "abstract": golden.capture(connectors.Adapter, "file:///x.csv"),
        }
        golden.check("lakehouse", observed)
