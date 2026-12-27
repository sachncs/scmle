"""Snapshot identity, schema version, freshness and lineage for every read.

A read through `Reader` returns the frame and a `Record`:
which object was read (URI, content hash, size, modification time, backend
version), under which declared schema version and whether the data matched
it, how old the data was against the contract's freshness limit, and which
earlier snapshots it was derived from. The record's `snapshot_id` is a hash
of the URI, the content hash and the schema digest, so the same bytes under
the same contract always give the same id, and a changed object gives a new
one. Every read is appended to a `Log` (and to a JSON-lines file when one
is given), which is what a later training run is traced back through.

`Fetcher` adapts a store to the `read_bytes` callable of
`Bucket`, and decoding uses the same `unpack` as the
source connectors.
"""

from collections.abc import Callable
from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
import datetime
import hashlib
import json
import logging
import pathlib
from typing import Any
from typing import ClassVar
from urllib.parse import urlsplit

import pandas

from scmle import durability
from scmle.contracts import errors
from scmle.contracts import records
from scmle.data.readers import connectors
from scmle.storage import objectstore

logger = logging.getLogger(__name__)

FRESH = "fresh"
STALE = "stale"
UNKNOWN = "unknown"
KINDS = ("int", "float", "bool", "datetime", "string")


class SnapshotError(errors.DataError):
    """A snapshot could not be read or recorded."""

    category = "snapshot"


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Contract:
    """What a consumer expects of a dataset.

    Attributes:
        name: Dataset name.
        schema_version: Version label of the declared schema.
        columns: Expected column name to kind (see `KINDS`).
        max_age_seconds: Oldest acceptable data, or None for no limit.
        keys: Columns that identify a row (for deduplication).
    """

    name: str
    schema_version: str
    columns: Mapping[str, str]
    max_age_seconds: float | None = None
    keys: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Validates the contract.

        Raises:
            ConfigError: If the name, schema version or columns are empty, a
                column has a kind outside `KINDS`, a key column is not among
                the columns, or `max_age_seconds` is set and not positive.
        """
        if not self.name or not self.schema_version or not self.columns:
            raise errors.ConfigError(
                "a contract needs a name, a schema version and columns"
            )
        for column, kind in self.columns.items():
            if kind not in KINDS:
                raise errors.ConfigError(
                    f"column {column!r}: kind must be one of {KINDS}"
                )
        missing = [c for c in self.keys if c not in self.columns]
        if missing:
            raise errors.ConfigError(f"key columns not in columns: {missing}")
        if self.max_age_seconds is not None and self.max_age_seconds <= 0:
            raise errors.ConfigError("max_age_seconds must be positive")

    @property
    def digest(self) -> str:
        """Hash of the declared schema."""
        return self.fingerprint(self.columns)

    @staticmethod
    def categorize(series: pandas.Series) -> str:
        """The storage-independent kind of a column.

        `int`, `float`, `bool`, `datetime` or `string`, so a contract does
        not depend on how a particular reader or pandas version names a
        dtype.

        Args:
            series: The column.

        Returns:
            One of `KINDS`: `bool`, `int`, `float` or `datetime` by the
            series' dtype, tested in that order, and `string` for anything
            else.
        """
        if pandas.api.types.is_bool_dtype(series):
            return "bool"
        if pandas.api.types.is_integer_dtype(series):
            return "int"
        if pandas.api.types.is_float_dtype(series):
            return "float"
        if pandas.api.types.is_datetime64_any_dtype(series):
            return "datetime"
        return "string"

    @classmethod
    def dtypes(cls, frame: pandas.DataFrame) -> dict[str, str]:
        """Reads the schema a frame actually has.

        Args:
            frame: The data.

        Returns:
            Column name (as a string) to kind, in column order.
        """
        return {
            str(name): cls.categorize(frame[name]) for name in frame.columns
        }

    @staticmethod
    def fingerprint(schema: Mapping[str, str]) -> str:
        """Hashes a schema, independent of column order.

        Args:
            schema: Column name to kind.

        Returns:
            `sha256:` followed by the hex SHA-256 of the sorted name and kind
            pairs.
        """
        text = json.dumps(sorted(schema.items()), separators=(",", ":"))
        return "sha256:" + hashlib.sha256(text.encode()).hexdigest()

    def mismatches(self, frame: pandas.DataFrame) -> list[str]:
        """Lists how the frame differs from the declared schema.

        Args:
            frame: The data.

        Returns:
            One message per missing column, unexpected column and column of
            the wrong kind, in that order; empty if the schemas are equal.
        """
        seen = self.dtypes(frame)
        problems = [
            f"missing column {c}" for c in self.columns if c not in seen
        ]
        problems += [
            f"unexpected column {c}" for c in seen if c not in self.columns
        ]
        problems += [
            f"column {c} is {seen[c]}, expected {kind}"
            for c, kind in self.columns.items()
            if c in seen and seen[c] != kind
        ]
        return problems


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Record:
    """Everything recorded about one read.

    Attributes:
        identifier: Hash of URI, content hash and schema digest.
        uri: Where the object was read.
        sha256: Content hash.
        size: Bytes.
        modified: The object's modification time (ISO 8601 UTC).
        version: The backend's version id, if any.
        dataset: Contract name.
        schema_version: Declared schema version.
        schema_digest: Hash of the observed schema.
        conforms: Whether the observed schema equals the declared one.
        rows: Rows read.
        read: When the read happened (ISO 8601 UTC).
        age: `read` minus `modified`.
        staleness: The contract's limit, if any.
        freshness: `fresh`, `stale` or `unknown` (no limit declared).
        lineage: Snapshot ids this one was derived from.
    """

    identifier: str
    uri: str
    sha256: str
    size: int
    modified: str
    version: str | None
    dataset: str
    schema_version: str
    schema_digest: str
    conforms: bool
    rows: int
    read: str
    age: float
    staleness: float | None
    freshness: str
    lineage: tuple[str, ...]

    spelling: ClassVar[records.Spelling] = records.Spelling(
        groups={"digests": {"schema_digest": "schema"}},
    )
    """Field names to the stored keys: the schema digest under `digests`.

    `schema_version` is the declared data schema's version, not this
    record's layout version.
    """

    def encode(self) -> dict[str, Any]:
        """Converts the record to plain data.

        Returns:
            A dict of the fields in single-word keys (`identifier`,
            `digests.schema`, `conforms`, `read`, `age`, `staleness`), with
            `lineage` as a list.
        """
        record = dataclasses.asdict(self)
        record["lineage"] = list(self.lineage)
        return self.spelling.write(record)


class Log:
    """Every snapshot read, in order, in memory and optionally on disk.

    Attributes:
        path: The JSON-lines file appended to, or None for memory only.
        records: The records appended so far, in order.
    """

    def __init__(self, path: str | pathlib.Path | None = None) -> None:
        """Initializes the log.

        Args:
            path: JSON-lines file appended to on every read.
        """
        self.path = None if path is None else pathlib.Path(path)
        self.records: list[Record] = []

    def append(self, record: Record) -> None:
        """Adds a record, and appends it to the file if there is one.

        Args:
            record: The snapshot record to log.
        """
        self.records.append(record)
        if self.path is not None:
            line = json.dumps(record.encode(), sort_keys=True) + "\n"
            durability.disk.append(self.path, line)

    def trace(self, identifier: str) -> list[Record]:
        """Follows a snapshot back through the snapshots it derives from.

        Args:
            identifier: The snapshot to start from.

        Returns:
            The snapshot and then each ancestor once, breadth first, so the
            nearest come first.

        Raises:
            SnapshotError: If the id or one of its ancestors was never read.
        """
        by_id = {record.identifier: record for record in self.records}
        order: list[Record] = []
        pending = [identifier]
        while pending:
            current = pending.pop(0)
            if current in {record.identifier for record in order}:
                continue
            found = by_id.get(current)
            if found is None:
                raise SnapshotError(f"snapshot {current} was never recorded")
            order.append(found)
            pending.extend(found.lineage)
        return order


class Reader:
    """Reads tabular objects from a store and records each read.

    Attributes:
        store: Where objects are read from.
        log: Where reads are recorded.
        clock: Source of the current time.
    """

    def __init__(
        self,
        store: objectstore.Depot,
        log: Log | None = None,
        clock: Callable[[], datetime.datetime] | None = None,
    ) -> None:
        """Initializes the reader.

        Args:
            store: Where objects are read from.
            log: Where reads are recorded (in memory by default).
            clock: Source of the current time (UTC `datetime.now` by default).
        """
        self.store = store
        self.log = log or Log()
        self.clock = clock or (lambda: datetime.datetime.now(datetime.UTC))

    @staticmethod
    def parse(text: str) -> datetime.datetime:
        """Parses an ISO 8601 time.

        Args:
            text: The time; a value without an offset is taken to be local
                time.

        Returns:
            The same moment as an aware datetime in UTC.

        Raises:
            ValueError: If the text is not ISO 8601, from
                `datetime.datetime.fromisoformat`.
        """
        return datetime.datetime.fromisoformat(text).astimezone(datetime.UTC)

    def read(
        self,
        key: str,
        contract: Contract,
        parents: Sequence[Record | str] = (),
    ) -> tuple[pandas.DataFrame, Record]:
        """Reads one object and records the snapshot.

        A schema mismatch or a stale object does not stop the read; it is
        recorded, and the quality gate decides what happens (fail,
        quarantine or warn). Errors from the store, such as `AbsentError`
        for a missing object, propagate unchanged.

        Args:
            key: Object key (CSV, JSON lines or Parquet by extension).
            contract: What the consumer expects.
            parents: Snapshots (or their ids) this read derives from.

        Returns:
            The frame and its record.

        Raises:
            SnapshotError: If the object cannot be decoded.
        """
        payload, meta = self.store.get(key)
        uri = self.store.uri(key)
        try:
            frame = connectors.Bucket.unpack(uri, payload)
        except (ValueError, errors.ScmleError) as error:
            logger.debug("refused undecodable object %s", uri)
            raise SnapshotError(f"cannot decode {uri}: {error}") from error
        digest = contract.fingerprint(contract.dtypes(frame))
        now = self.clock().astimezone(datetime.UTC)
        age = max(0.0, (now - self.parse(meta.modified)).total_seconds())
        limit = contract.max_age_seconds
        if limit is None:
            freshness = UNKNOWN
        else:
            freshness = FRESH if age <= limit else STALE
        identity = hashlib.sha256(
            f"{uri}|{meta.sha256}|{digest}".encode()
        ).hexdigest()
        record = Record(
            identifier="snap-" + identity[:32],
            uri=uri,
            sha256=meta.sha256,
            size=meta.size,
            modified=meta.modified,
            version=meta.version,
            dataset=contract.name,
            schema_version=contract.schema_version,
            schema_digest=digest,
            conforms=not contract.mismatches(frame),
            rows=len(frame),
            read=objectstore.Metadata.stamp(now),
            age=round(age, 3),
            staleness=limit,
            freshness=freshness,
            lineage=tuple(
                p if isinstance(p, str) else p.identifier for p in parents
            ),
        )
        logger.debug("read snapshot %s (%s)", record.identifier, freshness)
        self.log.append(record)
        return frame, record


class Fetcher:
    """A store as the `read_bytes` callable of `Bucket`.

    The URI's path (after the store's own prefix) is the object key, so a
    connector constructed with `store.uri(key)` reads through the store.

    Attributes:
        store: The store to read from.
        root: The path of the store's own location, without slashes at
            either end.
    """

    def __init__(self, store: objectstore.Depot) -> None:
        """Initializes the fetcher.

        Args:
            store: The store to read from.
        """
        self.store = store
        self.root = urlsplit(store.location).path.strip("/")

    def __call__(self, uri: str) -> bytes:
        """Reads the object that a URI under the store names.

        Args:
            uri: A URI whose path ends in an object key.

        Returns:
            The content of the object whose key is the URI's path without the
            store's own prefix. Whatever `store.get` raises, such as
            `AbsentError`, propagates.
        """
        path = urlsplit(uri).path.strip("/")
        key = path.removeprefix(self.root + "/") if self.root else path
        return self.store.get(key)[0]
