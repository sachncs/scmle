"""Snapshot-consistent batches, enforced read-only, and event ingest time."""

import sqlite3

import pytest

from scmle.data.readers import connectors
from scmle.data.readers import incremental

URI = "sqlite://memory/t"
QUERY = "SELECT id, v FROM t ORDER BY id"


class Shared:
    """A connection whose close is a no-op so the in-memory db survives."""

    def __init__(self, db: sqlite3.Connection) -> None:
        self.db = db

    def cursor(self):
        return self.db.cursor()

    def close(self) -> None:
        return None


class TestConnectorConsistency:
    """The connector consistency tests."""

    @staticmethod
    def make_db(rows: int = 10) -> sqlite3.Connection:
        db = sqlite3.connect(":memory:", check_same_thread=False)
        db.execute("CREATE TABLE t (id INTEGER, v INTEGER)")
        db.executemany(
            "INSERT INTO t VALUES (?, ?)", [(i, i) for i in range(rows)]
        )
        db.commit()
        return db

    @staticmethod
    def connector(db: sqlite3.Connection, **kwargs) -> connectors.Database:
        return connectors.Database(URI, QUERY, lambda: db, **kwargs)

    def test_batches_are_disjoint_and_complete_on_static_data(self):
        db = self.make_db(10)
        conn = connectors.Database(URI, QUERY, lambda: Shared(db))
        seen, checkpoint = [], None
        while True:
            batch = conn.read(checkpoint, limit=3)
            seen += [row[0] for row in batch.rows]
            checkpoint = batch.checkpoint
            if not batch.more:
                break
        assert seen == list(range(10))
        assert checkpoint.digest is not None

    @pytest.mark.parametrize(
        "mutation",
        [
            "DELETE FROM t WHERE id = 0",
            "UPDATE t SET v = 99 WHERE id = 1",
            "INSERT INTO t VALUES (-1, -1)",
        ],
    )
    def test_change_before_the_offset_is_refused(self, mutation):
        db = self.make_db(10)
        conn = connectors.Database(URI, QUERY, lambda: Shared(db))
        first = conn.read(None, limit=3)
        db.execute(mutation)
        db.commit()
        with pytest.raises(connectors.CheckpointError) as caught:
            conn.read(first.checkpoint, limit=3)
        assert caught.value.code == "source_changed"

    def test_rows_deleted_below_the_offset_are_refused(self):
        db = self.make_db(10)
        conn = connectors.Database(URI, QUERY, lambda: Shared(db))
        first = conn.read(None, limit=8)
        db.execute("DELETE FROM t WHERE id >= 2")
        db.commit()
        with pytest.raises(connectors.CheckpointError) as caught:
            conn.read(first.checkpoint, limit=3)
        assert caught.value.code == "source_changed"

    def test_snapshot_token_tracks_content(self):
        db = self.make_db(5)
        conn = connectors.Database(URI, QUERY, lambda: Shared(db))
        before = conn.snapshot()
        assert conn.snapshot() == before
        db.execute("UPDATE t SET v = 7 WHERE id = 4")
        db.commit()
        assert conn.snapshot() != before

    def test_snapshot_query_is_the_token_source(self):
        db = self.make_db(5)
        conn = connectors.Database(
            URI,
            QUERY,
            lambda: Shared(db),
            probe="SELECT max(id) FROM t",
        )
        before = conn.snapshot()
        db.execute("UPDATE t SET v = 7 WHERE id = 1")
        db.commit()
        assert conn.snapshot() == before
        db.execute("INSERT INTO t VALUES (50, 1)")
        db.commit()
        assert conn.snapshot() != before

    @pytest.mark.parametrize(
        "query",
        [
            "DELETE FROM t",
            "INSERT INTO t VALUES (1, 1)",
            "UPDATE t SET v = 1",
            "DROP TABLE t",
            "SELECT 1; DROP TABLE t",
            "SELECT * INTO copy FROM t",
            "WITH x AS (DELETE FROM t RETURNING id) SELECT * FROM x",
            "PRAGMA writable_schema = 1",
            "-- comment\nCREATE TABLE z (a)",
        ],
    )
    def test_write_statements_are_refused_at_construction(self, query):
        with pytest.raises(connectors.ConnectorError) as caught:
            connectors.Database(URI, query, self.make_db)
        assert caught.value.code == "write_statement_refused"

    def test_reads_with_quoted_keywords_are_allowed(self):
        connectors.Database.readonly(
            "SELECT 'delete' AS a, \"update\" FROM t -- drop\n;", URI
        )
        connectors.Database.readonly(
            "WITH x AS (SELECT 1) SELECT * FROM x", URI
        )

    def test_session_is_query_only(self, tmp_path):
        path = tmp_path / "t.db"
        setup = sqlite3.connect(path)
        setup.execute("CREATE TABLE t (id INTEGER, v INTEGER)")
        setup.commit()
        setup.close()
        conn = connectors.Database(URI, QUERY, lambda: sqlite3.connect(path))
        with (
            conn.session("SELECT 1") as cursor,
            pytest.raises(sqlite3.OperationalError),
        ):
            cursor.connection.execute("INSERT INTO t VALUES (1, 1)")

    def test_read_only_statement_runs_before_the_query(self):
        log = []

        class Recording(Shared):
            def cursor(self):
                outer = self.db.cursor()

                class Wrapped:
                    description = None

                    def execute(self, sql, *args):
                        log.append(sql)
                        outer.execute(sql, *args)
                        self.description = outer.description

                    def fetchmany(self, n):
                        return outer.fetchmany(n)

                    def close(self):
                        outer.close()

                return Wrapped()

        db = self.make_db(3)
        conn = connectors.Database(
            URI,
            QUERY,
            lambda: Recording(db),
            preamble="SELECT 42",
        )
        conn.read(None, limit=2)
        assert log[:2] == ["SELECT 42", QUERY]

    def test_warehouse_snapshot_token_change_is_refused(self):
        schema = connectors.Columns(
            columns=(connectors.Field(name="a", kind="int"),)
        )
        token = ["v1"]

        def reader(query, offset, limit):
            rows = [(i,) for i in range(offset, min(offset + limit, 6))]
            return schema, rows, offset + limit < 6

        conn = connectors.Lakehouse(
            "warehouse://x/t",
            "select a from t",
            lambda query: schema,
            reader,
            snapshot_reader=lambda query: token[0],
        )
        first = conn.read(None, limit=2)
        assert conn.read(first.checkpoint, limit=2).rows == ((2,), (3,))
        token[0] = "v2"
        with pytest.raises(connectors.CheckpointError):
            conn.read(first.checkpoint, limit=2)

    def test_event_ingested_round_trips_and_is_validated(self):
        event = incremental.Event(
            identifier="e1",
            sequence=1,
            occurred="2024-01-01T00:00:00Z",
            payload={"a": 1},
            ingested="2024-01-02T00:00:00Z",
        )
        assert incremental.Event.decode(event.encode()) == event
        legacy = incremental.Event(
            identifier="e1",
            sequence=1,
            occurred="2024-01-01T00:00:00Z",
            payload={"a": 1},
        )
        assert "ingested" not in legacy.encode()
        assert incremental.Event.decode(legacy.encode()) == legacy
        with pytest.raises(ValueError):
            incremental.Event(
                identifier="e1",
                sequence=1,
                occurred="2024-01-01T00:00:00Z",
                payload={},
                ingested="no",
            )
        with pytest.raises(ValueError):
            incremental.Event(
                identifier="e1",
                sequence=1,
                occurred="2024-01-01T00:00:00Z",
                payload={},
                ingested="2024-01-01",
            )
