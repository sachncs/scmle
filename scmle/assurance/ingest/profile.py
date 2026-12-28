"""Push-down profile and consistent reads.

Uniqueness and inclusion are universal statements: a sample can refute them
but cannot confirm them. So every statistic here is an aggregate query run in
the source, and rows are pulled only by `Reading.untorn`, which needs a total
order and compares a snapshot token before and after the read. A read whose
token or row count changed is rejected as torn.

Honest limits. The token is only as good as the source: for a `Database`
without a `snapshot_query` it is a digest of the whole result (exact, but a
full scan); a source that offers no token is read as `verified=False`.
Read-only enforcement is a textual allow-list plus a query-only session, not a
privilege boundary.
"""

from collections.abc import Callable
from collections.abc import Sequence
import dataclasses
import hashlib
import json
import logging
import re
from typing import Any
from typing import ClassVar
from typing import Self

import pandas

from scmle.assurance.ingest import budget
from scmle.contracts import errors
from scmle.data.readers import connectors

logger = logging.getLogger(__name__)

ORDER_BY = re.compile(r"\border\s+by\b", re.IGNORECASE)


class Sql:
    """Read-only SQL access that counts queries and charges a budget.

    Every statement passes the connector allow-list (`readonly`) and
    runs in a query-only session where the driver supports it.
    """

    def __init__(
        self,
        factory: Callable[[], Any],
        meter: budget.Meter | None = None,
        uri: str = "sqlite://ingest",
        preamble: str | None = None,
    ) -> None:
        """Initializes the source around an injected DB-API factory.

        Args:
            factory: Callable returning a DB-API connection.
            meter: Budget meter to charge, or None for no budget.
            uri: Source URI, used in error messages.
            preamble: Statement that puts the session in
                query-only mode, or None to use the connector's default.
        """
        self.connector = connectors.Database(
            uri,
            "SELECT 1",
            factory,
            preamble=preamble,
        )
        self.meter = meter
        self.queries = 0

    @staticmethod
    def quote(name: str) -> str:
        """Quotes one SQL identifier.

        Args:
            name: The identifier.

        Returns:
            The identifier wrapped in double quotes.

        Raises:
            InputError: On an empty name or one with a NUL or double quote.
        """
        if not name or "\x00" in name or '"' in name:
            logger.debug("refused an unsafe SQL identifier")
            raise errors.InputError(f"unsafe identifier: {name!r}")
        return f'"{name}"'

    @classmethod
    def quoting(cls, names: Sequence[str]) -> str:
        """Quotes several SQL identifiers and joins them.

        An unsafe name makes `quote` raise `InputError`, which propagates.

        Args:
            names: The identifiers.

        Returns:
            The quoted identifiers separated by commas.
        """
        return ", ".join(cls.quote(name) for name in names)

    @staticmethod
    def statement(template: str, **parts: str) -> str:
        """Fills a SQL template with identifiers quoted by `quote`/`quoting`.

        Only identifiers and clauses built from them are ever interpolated,
        never values, so the string-built statement cannot be injected.

        Args:
            template: SQL text with `{name}` placeholders.
            **parts: Text for each placeholder, already quoted.

        Returns:
            The statement with the placeholders filled.
        """
        return template.format(**parts)  # nosec B608

    def fetch(
        self,
        sql: str,
        stage: str = "",
        unit: str = "",
        cost: int = 0,
    ) -> list[tuple[Any, ...]] | None:
        """Runs one read-only query.

        A statement that is not a single read-only query is refused by
        `connectors.Database.readonly`, whose `ConnectorError` propagates.

        Args:
            sql: The statement.
            stage: Budget stage to charge; with no stage nothing is charged.
            unit: What the query covers, for the stop boundary.
            cost: Rows the query is estimated to scan.

        Returns:
            The rows as tuples, or None when the budget refused the step
            (the boundary is on the meter).
        """
        connectors.Database.readonly(sql, self.connector.uri)
        if (
            self.meter is not None
            and stage
            and not self.meter.admit(stage, unit, cost)
        ):
            logger.debug("budget refused a query of stage %s", stage)
            return None
        self.queries += 1
        with self.connector.session(sql) as cursor:
            return [tuple(row) for row in cursor.fetchall()]

    def scalar(self, sql: str, stage: str = "", unit: str = "") -> Any | None:
        """Runs a query and takes its first cell.

        Args:
            sql: The statement.
            stage: Budget stage to charge.
            unit: What the query covers.

        Returns:
            The first cell of the first row, or None if the budget refused
            the query or it returned no rows.
        """
        rows = self.fetch(sql, stage, unit)
        return rows[0][0] if rows else None

    def columns(self, table: str, stage: str = "") -> tuple[str, ...]:
        """Reads the column names of a table with one metadata query.

        An unsafe table name makes `quote` raise `InputError`, which
        propagates.

        Args:
            table: The table name.
            stage: Budget stage to charge; with no stage nothing is charged.

        Returns:
            The column names in table order, or an empty tuple if the budget
            refused the query.
        """
        sql = self.statement(
            "SELECT * FROM {t} WHERE 1 = 0", t=self.quote(table)
        )
        connectors.Database.readonly(sql, self.connector.uri)
        if (
            self.meter is not None
            and stage
            and not self.meter.admit(stage, table, 0)
        ):
            return ()
        self.queries += 1
        with self.connector.session(sql) as cursor:
            return tuple(str(item[0]) for item in cursor.description)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Aggregates:
    """Exact aggregates of one column at the snapshot read.

    Attributes:
        name: Column name.
        kind: `number`, `text`, `other` or `empty`.
        present: Count of non-null values.
        distinct: Count of distinct non-null values.
        minimum: Smallest value, as text, or None.
        maximum: Largest value, as text, or None.
        current: The one schema version the kind reads and writes.
    """

    current: ClassVar[int] = 2

    name: str
    kind: str
    present: int
    distinct: int
    minimum: str | None
    maximum: str | None

    @staticmethod
    def classify(value: Any) -> str:
        """Classifies the kind of a column from its minimum value.

        The value is whatever the driver returned, a builtin scalar, so
        its type is read directly rather than dispatched on.

        Args:
            value: The column's minimum, as returned by the source.

        Returns:
            `empty` for None, `number` for a non-boolean int or float,
            `text` for a string, otherwise `other`.
        """
        if value is None:
            return "empty"
        if isinstance(value, bool):
            return "other"
        if isinstance(value, int | float):
            return "number"
        if isinstance(value, str):
            return "text"
        return "other"

    def encode(self) -> dict[str, Any]:
        """Serializes the profile.

        Returns:
            A JSON-ready mapping of the fields.
        """
        return dataclasses.asdict(self)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Census:
    """Row count and column profiles of one table.

    Attributes:
        name: Table name.
        rows: Number of rows.
        columns: Profile of each column, in table order.
    """

    name: str
    rows: int
    columns: tuple[Aggregates, ...]

    @classmethod
    def survey(
        cls, source: Sql, table: str, stage: str = "profile"
    ) -> Self | None:
        """Profiles one table by aggregate queries.

        Args:
            source: The source to query.
            table: Table name.
            stage: Budget stage to charge.

        Returns:
            The table profile, or None if the budget stopped any of its
            queries.
        """
        quoted = Sql.quote(table)
        count = source.scalar(
            Sql.statement("SELECT COUNT(*) FROM {t}", t=quoted),
            stage,
            table,
        )
        if count is None:
            return None
        rows = int(count)
        profiles = []
        names = source.columns(table, stage)
        if not names:
            return None
        for name in names:
            column = Sql.quote(name)
            found = source.fetch(
                Sql.statement(
                    "SELECT COUNT({c}), COUNT(DISTINCT {c}), "
                    "MIN({c}), MAX({c}) FROM {t}",
                    c=column,
                    t=quoted,
                ),
                stage,
                f"{table}.{name}",
                rows,
            )
            if found is None:
                return None
            present, distinct, low, high = found[0]
            profiles.append(
                Aggregates(
                    name=name,
                    kind=Aggregates.classify(low),
                    present=int(present),
                    distinct=int(distinct),
                    minimum=None if low is None else str(low),
                    maximum=None if high is None else str(high),
                )
            )
        return cls(name=table, rows=rows, columns=tuple(profiles))

    def column(self, name: str) -> Aggregates:
        """Looks up the profile of one column.

        Args:
            name: Column name.

        Returns:
            The profile of that column.

        Raises:
            KeyError: If the table has no such column.
        """
        for item in self.columns:
            if item.name == name:
                return item
        raise KeyError(f"{self.name} has no column {name!r}")

    def encode(self) -> dict[str, Any]:
        """Serializes the table profile.

        Returns:
            A JSON-ready mapping with the name, row count and column
            records.
        """
        return {
            "name": self.name,
            "rows": self.rows,
            "columns": [c.encode() for c in self.columns],
        }


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Catalog:
    """Profiles of the profiled tables, as `ingest_catalog.json`.

    Attributes:
        tables: One profile per table that was profiled.
        partial: True when the budget stopped profiling before every table.
        fingerprint: Digest of the aggregates. It detects a change in any
            profiled count, distinct count or extreme; it is not a content
            hash, so a change that preserves them is not seen.
    """

    tables: tuple[Census, ...]
    partial: bool = False

    @classmethod
    def inventory(
        cls, source: Sql, tables: Sequence[str], stage: str = "profile"
    ) -> Self:
        """Profiles tables in the order given, stopping at a table boundary.

        A table whose profile the budget cannot finish is left out whole, so
        every profile in the catalog is complete; `partial` says some were
        not done.

        Args:
            source: The source to query.
            tables: Table names, profiled in this order.
            stage: Budget stage to charge.

        Returns:
            The catalog of the tables profiled before any stop.
        """
        done = []
        partial = False
        for table in tables:
            census = Census.survey(source, table, stage)
            if census is None:
                partial = True
                logger.info(
                    "profiling stopped by the budget after %d of %d tables",
                    len(done),
                    len(tables),
                )
                break
            done.append(census)
        return cls(tables=tuple(done), partial=partial)

    @property
    def fingerprint(self) -> str:
        """The SHA-256 hex digest of the aggregates in this catalog."""
        document = json.dumps([t.encode() for t in self.tables], sort_keys=True)
        return hashlib.sha256(document.encode("utf-8")).hexdigest()

    def table(self, name: str) -> Census:
        """Looks up the profile of one table.

        Args:
            name: Table name.

        Returns:
            The profile of that table.

        Raises:
            KeyError: If the table was not profiled.
        """
        for item in self.tables:
            if item.name == name:
                return item
        raise KeyError(f"table {name!r} was not profiled")

    def encode(self) -> dict[str, Any]:
        """Serializes the catalog, for `ingest_catalog.json`.

        Returns:
            A JSON-ready mapping with `partial`, the fingerprint and the
            table records.
        """
        return {
            "partial": self.partial,
            "fingerprint": self.fingerprint,
            "tables": [t.encode() for t in self.tables],
        }


class TornError(connectors.ConnectorError):
    """The source changed while it was being read."""

    def __init__(self, uri: str, attempts: int, reason: str) -> None:
        """Records how many attempts were made and why the last failed.

        Args:
            uri: URI of the source that changed.
            attempts: Number of reads attempted.
            reason: Why the last attempt was rejected.
        """
        super().__init__(
            "torn_read",
            f"source changed during the read ({reason}) after "
            f"{attempts} attempt(s)",
            uri,
            {"attempts": attempts, "reason": reason},
        )
        self.attempts = attempts
        self.reason = reason


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Reading:
    """Rows read under a snapshot check.

    Attributes:
        frame: The rows.
        token: Snapshot token before and after the read, or None.
        verified: True only when a token was compared before and after.
        attempts: Reads made, including torn ones.
    """

    frame: pandas.DataFrame
    token: str | None
    verified: bool
    attempts: int

    @staticmethod
    def deterministic(query: str) -> bool:
        """Checks for a total order in a query.

        Args:
            query: The SQL text.

        Returns:
            True if `ORDER BY` appears outside quoted text and comments.
        """
        cleaned = connectors.LITERALS_AND_COMMENTS.sub(" ", query)
        return ORDER_BY.search(cleaned) is not None

    @staticmethod
    def slurp(connector: connectors.Adapter, size: int) -> pandas.DataFrame:
        """Reads every batch of a connector into one frame.

        Args:
            connector: The source to read.
            size: Rows per batch.

        Returns:
            All rows, with the column names of the source schema.
        """
        rows: list[tuple[Any, ...]] = []
        checkpoint = None
        names: list[str] = []
        while True:
            batch = connector.read(checkpoint, size)
            names = [c.name for c in batch.schema.columns]
            rows.extend(batch.rows)
            checkpoint = batch.checkpoint
            if not batch.more:
                break
        return pandas.DataFrame(rows, columns=names)

    @classmethod
    def untorn(
        cls,
        connector: connectors.Adapter,
        size: int = 1_000,
        token: Callable[[], str] | None = None,
        attempts: int = 2,
        ordered: bool = True,
    ) -> Self:
        """Reads a source completely, rejecting a torn read.

        Args:
            connector: Any connector; `Database` also checks the rows before
                each batch offset (`source_changed`).
            size: Rows per batch.
            token: Snapshot-token callback. Defaults to the connector's
                `snapshot` when it has one; with none the read is returned
                with `verified=False` and must be treated as `unverified`.
            attempts: Reads to try before giving up.
            ordered: Refuse a query with no `ORDER BY`, because batches of
                an unordered query are not a function of the offset.

        Returns:
            The rows, the snapshot token, whether it was verified and the
            number of attempts made.

        Raises:
            ConnectorError: `unordered_query` when the order is missing.
            TornError: When every attempt saw a change.
            CheckpointError: When the connector reports a checkpoint problem
                other than `source_changed`.
        """
        query = getattr(connector, "query", None)
        if ordered and isinstance(query, str) and not cls.deterministic(query):
            logger.debug("refused a batched read of an unordered query")
            raise connectors.ConnectorError(
                "unordered_query",
                "batched reads need an ORDER BY on a unique key",
                connector.uri,
                {},
            )
        probe = token or getattr(connector, "snapshot", None)
        reason = "no attempt"
        for attempt in range(1, max(attempts, 1) + 1):
            before = probe() if probe else None
            try:
                frame = cls.slurp(connector, size)
            except connectors.CheckpointError as error:
                if error.code != "source_changed":
                    raise
                reason = "rows before a batch offset changed"
                logger.warning("torn read on attempt %d: %s", attempt, reason)
                continue
            after = probe() if probe else None
            if before != after:
                reason = "snapshot token changed"
                logger.warning("torn read on attempt %d: %s", attempt, reason)
                continue
            return cls(
                frame=frame,
                token=before,
                verified=probe is not None,
                attempts=attempt,
            )
        raise TornError(connector.uri, attempts, reason)
