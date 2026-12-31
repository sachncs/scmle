"""Focused tests for dependency-free source connectors."""

import contextlib
import hashlib
import sqlite3
from urllib.parse import urlsplit

import pandas
import pytest

from scmle.data.readers import connectors


class TestConnectors:
    """The connectors tests."""

    @pytest.fixture
    def frame(self) -> pandas.DataFrame:
        """Returns a small deterministic source table."""
        return pandas.DataFrame(
            {"id": [1, 2, 3, 4], "label": ["a", "b", "c", "d"]}
        )

    def test_source_connector_is_an_abstract_public_contract(self):
        """The contract cannot be used without schema and row behavior."""
        with pytest.raises(TypeError):
            connectors.Adapter("file:///tmp/source.csv")

    def test_local_file_connector_returns_schema_rows_and_resume_checkpoint(
        self, tmp_path, frame
    ):
        """Local reads return bounded rows and portable cursor checkpoints."""
        path = tmp_path / "source.csv"
        frame.to_csv(path, index=False)
        connector = connectors.Filesystem(path)

        schema = connector.schema()
        first = connector.read(limit=2)
        second = connector.read(first.checkpoint, limit=2)

        assert [column.name for column in schema.columns] == ["id", "label"]
        assert first.rows == ((1, "a"), (2, "b"))
        assert first.more
        assert first.checkpoint.offset == 2
        assert first.checkpoint.cursor
        assert second.rows == ((3, "c"), (4, "d"))
        assert not second.more
        assert second.checkpoint.offset == 4
        assert first.digest == connector.digest()
        assert second.digest == first.digest

    def test_local_file_checkpoint_rejects_changed_raw_snapshot(
        self, tmp_path, frame
    ):
        """A local resume cannot silently mix two file snapshots.

        Also enforces website/src/pages/docs/data.astro:12.
        Also enforces website/src/pages/docs/recovery.astro:29.
        """
        path = tmp_path / "source.csv"
        frame.to_csv(path, index=False)
        connector = connectors.Filesystem(path)
        first = connector.read(limit=2)

        frame.assign(label=["changed"] * len(frame)).to_csv(path, index=False)

        with pytest.raises(
            connectors.ConnectorError, match="content changed"
        ) as raised:
            connector.read(first.checkpoint, limit=2)

        assert raised.value.code == "source_snapshot_changed"
        assert raised.value.details["checkpoint_content_sha256"] == (
            first.digest
        )

    def test_local_file_identity_is_deterministic_for_path_and_file_uri(
        self, tmp_path
    ):
        """Equivalent local URI spellings identify the same logical source."""
        path = tmp_path / "source.csv"
        path.write_text("id\n1\n")

        first = connectors.Filesystem(path)
        second = connectors.Filesystem(path.as_uri())

        assert first.uri == second.uri
        assert first.identity == second.identity

    def test_local_connector_rejects_object_store_uri_without_fake_support(
        self,
    ):
        """An object-store URI fails closed instead of pretending to be local."""
        with pytest.raises(connectors.SchemeError) as raised:
            connectors.Filesystem("s3://bucket/source.csv")

        assert raised.value.code == "unsupported_uri_scheme"
        assert raised.value.details["scheme"] == "s3"
        assert raised.value.encode()["category"] == "data"

    def test_object_store_connector_reads_bounded_tabular_objects_and_resumes(
        self,
        frame,
    ):
        """Injected object transport supports schema and checkpointed batches."""
        payload = frame.to_csv(index=False).encode("utf-8")
        connector = connectors.Bucket(
            "s3://bucket/source.csv", lambda uri: payload
        )

        first = connector.read(limit=2)
        second = connector.read(first.checkpoint, limit=2)

        assert connector.schema().columns[0].name == "id"
        assert first.rows == ((1, "a"), (2, "b"))
        assert second.rows == ((3, "c"), (4, "d"))
        assert not second.more
        assert first.digest == hashlib.sha256(payload).hexdigest()
        assert second.digest == first.digest

    def test_object_store_checkpoint_rejects_changed_raw_snapshot(self, frame):
        """A resumed object read cannot silently mix two raw snapshots.

        Also enforces website/src/pages/docs/data.astro:184.
        """
        payloads = [
            frame.to_csv(index=False).encode("utf-8"),
            frame.assign(label=["changed"] * len(frame))
            .to_csv(index=False)
            .encode("utf-8"),
        ]

        def read_object(uri: str) -> bytes:
            return payloads.pop(0)

        connector = connectors.Bucket("s3://bucket/source.csv", read_object)
        first = connector.read(limit=2)

        with pytest.raises(
            connectors.ConnectorError, match="content changed"
        ) as raised:
            connector.read(first.checkpoint, limit=2)

        assert raised.value.code == "source_snapshot_changed"
        assert raised.value.details["checkpoint_content_sha256"] == (
            first.digest
        )

    def test_object_store_connector_accepts_a_caller_owned_versioned_decoder(
        self,
    ):
        """A custom decoder admits formats outside the built-in tabular set.

        Also enforces website/src/pages/docs/data.astro:19.
        """
        calls = []

        def decode(uri: str, payload: bytes) -> pandas.DataFrame:
            calls.append((uri, payload))
            return pandas.DataFrame({"payload_length": [len(payload)]})

        connector = connectors.Bucket(
            "s3://bucket/sample.custom",
            lambda uri: b"custom-format",
            decoder=decode,
            codec="custom-v2",
        )

        batch = connector.read(limit=1)

        assert batch.rows == ((13,),)
        assert batch.schema.columns[0].name == "payload_length"
        assert (
            connector.identity
            == connectors.Locator.canonicalize(
                "s3://bucket/sample.custom|decoder=custom-v2"
            ).identify()
        )
        assert calls == [(connector.uri, b"custom-format")]

    def test_object_store_connector_requires_decoder_identity_for_custom_formats(
        self,
    ):
        """Custom decoding must be bound to a reproducible source identity.

        Also enforces website/src/pages/docs/data.astro:19.
        """
        with pytest.raises(ValueError, match="codec"):
            connectors.Bucket(
                "s3://bucket/sample.custom",
                lambda uri: b"custom-format",
                decoder=lambda uri, payload: pandas.DataFrame({"value": [1]}),
            )

    def test_object_store_connector_reports_decoder_contract_failures(self):
        """Decoder errors are structured rather than leaked as implementation detail."""

        def fail(uri: str, payload: bytes) -> pandas.DataFrame:
            raise RuntimeError("bad payload")

        failing = connectors.Bucket(
            "s3://bucket/sample.custom",
            lambda uri: b"custom-format",
            decoder=fail,
            codec="custom-v2",
        )

        with pytest.raises(connectors.ConnectorError) as raised:
            failing.schema()

        assert raised.value.code == "decoder_failed"
        assert raised.value.details["decoder"] == "custom-v2"

        invalid = connectors.Bucket(
            "s3://bucket/sample.custom",
            lambda uri: b"custom-format",
            decoder=lambda uri, payload: {"value": 1},
            codec="custom-v2",
        )
        with pytest.raises(connectors.ConnectorError) as raised:
            invalid.schema()
        assert raised.value.code == "invalid_decoded_object"

    def test_object_store_connector_rejects_large_payloads_and_bad_formats(
        self,
    ):
        """Bounded object support fails closed instead of hiding memory risk.

        Also enforces website/src/pages/docs/data.astro:184.
        """
        with pytest.raises(connectors.ConnectorError, match="max_bytes"):
            connectors.Bucket(
                "gs://bucket/source.csv", lambda uri: b"id\n1\n", limit=1
            ).schema()

    def test_streaming_object_connector_reads_ranges_and_resumes_by_byte_offset(
        self,
    ):
        """JSONL range reads do not redownload preceding records."""
        payload = b'{"id":1,"label":"a"}\n{"id":2,"label":"b"}\n{"id":3,"label":"c"}\n'
        requests: list[tuple[int, int]] = []

        def read_range(uri: str, start: int, end: int) -> bytes:
            assert urlsplit(uri).scheme == "s3"
            requests.append((start, end))
            return payload[start:end]

        connector = connectors.Stream(
            "s3://bucket/events.jsonl",
            read_range,
            lambda uri: len(payload),
            chunk=10,
        )

        first = connector.read(limit=2)
        second = connector.read(first.checkpoint, limit=2)

        assert first.rows == ((1, "a"), (2, "b"))
        assert second.rows == ((3, "c"),)
        assert first.checkpoint.offset == payload.index(b'{"id":3')
        assert not second.more
        assert requests[0][0] == 0
        assert requests[-1][0] >= first.checkpoint.offset

    def test_streaming_object_connector_rejects_corrupt_and_changed_records(
        self,
    ):
        """Malformed JSON and in-object schema drift fail with structured codes."""
        corrupt = b'{"id":1}\nnot-json\n'
        corrupt_connector = connectors.Stream(
            "https://example.test/events.ndjson",
            lambda uri, start, end: corrupt[start:end],
            lambda uri: len(corrupt),
        )
        with pytest.raises(connectors.ConnectorError) as corrupt_failure:
            corrupt_connector.read(limit=2)
        assert corrupt_failure.value.code == "invalid_json_record"

        changed = b'{"id":1}\n{"label":"a"}\n'
        changed_connector = connectors.Stream(
            "https://example.test/events.ndjson",
            lambda uri, start, end: changed[start:end],
            lambda uri: len(changed),
        )
        with pytest.raises(connectors.ConnectorError) as changed_failure:
            changed_connector.read(limit=2)
        assert changed_failure.value.code == "schema_changed"

    def test_streaming_object_connector_rejects_oversized_records(self):
        """A missing newline cannot grow the in-memory record buffer forever."""
        payload = b'{"id":"' + b"x" * 12 + b'"}'
        connector = connectors.Stream(
            "s3://bucket/events.jsonl",
            lambda uri, start, end: payload[start:end],
            lambda uri: len(payload),
            chunk=4,
            limit=8,
        )

        with pytest.raises(connectors.ConnectorError, match="max_record_bytes"):
            connector.read(limit=1)

        with pytest.raises(connectors.ConnectorError, match="unsupported"):
            connectors.Bucket(
                "az://bucket/source.xls", lambda uri: b"data"
            ).schema()

    def test_checkpoint_cannot_cross_source_boundaries(self, tmp_path):
        """A checkpoint from one source cannot silently read another source.

        Also enforces website/src/pages/docs/data.astro:116.
        """
        first_path = tmp_path / "first.csv"
        second_path = tmp_path / "second.csv"
        first_path.write_text("id\n1\n")
        second_path.write_text("id\n2\n")
        first = connectors.Filesystem(first_path)
        second = connectors.Filesystem(second_path)

        checkpoint = first.checkpoint(offset=1)
        with pytest.raises(connectors.CheckpointError) as raised:
            second.read(checkpoint)

        assert raised.value.code == "checkpoint_mismatch"
        assert raised.value.details["offset"] == 1

    def test_dbapi_connector_retrieves_schema_and_resumes_by_cursor(
        self, tmp_path
    ):
        """Injected SQLite connections exercise generic DB-API behavior."""
        database = tmp_path / "source.sqlite"
        with (
            contextlib.closing(sqlite3.connect(database)) as connection,
            connection,
        ):
            connection.execute("CREATE TABLE records (id INTEGER, label TEXT)")
            connection.executemany(
                "INSERT INTO records VALUES (?, ?)",
                [(1, "a"), (2, "b"), (3, "c")],
            )

        def connection_factory():
            return sqlite3.connect(database)

        connector = connectors.Database(
            "sqlite://source",
            "SELECT id, label FROM records ORDER BY id",
            connection_factory,
        )
        first = connector.read(limit=2)
        second = connector.read(first.checkpoint, limit=2)

        assert connector.schema().columns[0].name == "id"
        assert first.rows == ((1, "a"), (2, "b"))
        assert second.rows == ((3, "c"),)
        assert not second.more

    def test_dbapi_connector_rejects_unsupported_uri_scheme(self):
        """The generic DB-API adapter does not claim HTTP or object stores."""
        with pytest.raises(connectors.SchemeError):
            connectors.Database(
                "s3://bucket/source",
                "SELECT 1",
                lambda: None,
            )

    def test_warehouse_connector_reads_bounded_batches_through_injected_engine(
        self,
        frame,
    ):
        """Warehouse reads preserve query identity and portable checkpoints."""
        schema = connectors.Columns.infer(frame)

        def read_schema(query):
            assert query == "select * from records"
            return schema

        def read_batch(query, offset, limit):
            assert query == "select * from records"
            selected = frame.iloc[offset : offset + limit]
            rows = tuple(selected.itertuples(index=False, name=None))
            return schema, rows, offset + len(rows) < len(frame)

        connector = connectors.Lakehouse(
            "warehouse://analytics/records",
            "select * from records",
            read_schema,
            read_batch,
        )
        first = connector.read(limit=2)
        second = connector.read(first.checkpoint, limit=2)

        assert connector.schema() == schema
        assert first.rows == ((1, "a"), (2, "b"))
        assert second.rows == ((3, "c"), (4, "d"))
        assert second.checkpoint.identity == connector.identity
        assert not second.more

    def test_warehouse_connector_retries_and_rejects_invalid_callback_rows(
        self, frame
    ):
        """Engine failures retry, while unsafe callback results fail closed.

        Also enforces website/src/pages/docs/api.astro:136.
        """
        attempts = []

        def read_schema(query):
            attempts.append(query)
            if len(attempts) == 1:
                raise OSError("warehouse unavailable")
            return connectors.Columns.infer(frame)

        connector = connectors.Lakehouse(
            "lakehouse://bronze/records",
            "records",
            read_schema,
            lambda query, offset, limit: (
                connectors.Columns.infer(frame),
                ((1,),),
                False,
            ),
            connectors.Retries(limit=1),
        )

        assert connector.schema().columns[0].name == "id"
        with pytest.raises(connectors.ConnectorError, match="row width"):
            connector.read(limit=1)

    def test_dbapi_connector_retries_transient_factory_failure(self, tmp_path):
        """The retry budget counts retries after the initial operation."""
        database = tmp_path / "source.sqlite"
        with (
            contextlib.closing(sqlite3.connect(database)) as connection,
            connection,
        ):
            connection.execute("CREATE TABLE records (id INTEGER)")
            connection.execute("INSERT INTO records VALUES (1)")

        attempts = 0

        def flaky_factory():
            nonlocal attempts
            attempts += 1
            if attempts < 3:
                raise sqlite3.OperationalError("temporary failure")
            return sqlite3.connect(database)

        connector = connectors.Database(
            "sqlite://source",
            "SELECT id FROM records",
            flaky_factory,
            connectors.Retries(limit=2),
        )

        assert connector.schema().columns[0].name == "id"
        assert attempts == 3

    def test_dbapi_connector_reports_structured_retry_exhaustion(self):
        """Exhausted retries preserve machine-readable operation evidence."""
        attempts = 0

        def failing_factory():
            nonlocal attempts
            attempts += 1
            raise sqlite3.OperationalError("database unavailable")

        connector = connectors.Database(
            "dbapi://warehouse/source",
            "SELECT 1",
            failing_factory,
            connectors.Retries(limit=1),
        )

        with pytest.raises(connectors.RetryError) as raised:
            connector.schema()

        assert attempts == 2
        assert raised.value.code == "retry_exhausted"
        assert raised.value.attempts == 2
        assert raised.value.details["operation"] == "schema"
        assert raised.value.details["last_error_type"] == "OperationalError"

    def test_cursor_is_deterministic_and_round_trips(self):
        """Cursor tokens are stable and preserve source identity and offset."""
        identity = connectors.Locator.canonicalize(
            "dbapi://warehouse/source"
        ).identify()
        cursor = connectors.Bookmark(offset=17, identity=identity).encode()

        assert (
            connectors.Bookmark(offset=17, identity=identity).encode() == cursor
        )
        decoded = connectors.Bookmark.decode(cursor)
        assert (decoded.identity, decoded.offset) == (identity, 17)
        assert connectors.Bookmark(cursor=cursor).offset == 17

    def test_retry_budget_rejects_invalid_values(self):
        """Invalid retry policy cannot create an unbounded or unsafe connector."""
        with pytest.raises(ValueError, match="max_retries"):
            connectors.Retries(limit=-1)
        with pytest.raises(ValueError, match="delay_seconds"):
            connectors.Retries(delay=-0.1)

    def test_windows_drive_path_is_a_path_not_a_uri_scheme(self):
        """`C:\\data\\a.csv` must keep its drive letter.

        `urlsplit` reads the `C` as a URI scheme and leaves `\\data\\a.csv`,
        which Windows then resolves against the current drive (D:\\data\\a.csv).
        """
        connector = connectors.Filesystem("C:\\data\\a.csv")

        assert str(connector.path).endswith("C:\\data\\a.csv")
