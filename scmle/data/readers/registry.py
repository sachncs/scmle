"""Source snapshot registry and schema-evolution decisions."""

from collections.abc import Mapping
import dataclasses
import json
import logging
import pathlib
from typing import Any
from typing import ClassVar
from typing import Self

from scmle import durability
from scmle.contracts import data
from scmle.contracts import errors
from scmle.contracts import records
from scmle.data.readers import connectors

logger = logging.getLogger(__name__)

# Version-1 snapshot hash keys and the names they have under ``digests``.
DIGESTS = {
    "schema_hash": "schema",
    "data_hash": "data",
    "raw_source_hash": "raw",
}


@dataclasses.dataclass(frozen=True, slots=True)
class Observation:
    """Immutable identity and source schema for one observed snapshot.

    A snapshot carries no version of its own: the `Sources` registry that
    holds it is versioned and applies `migrations` to it.

    Attributes:
        source: Identity of the logical source.
        uri: Canonical URI of the source.
        snapshot: Identity of this snapshot of the source.
        digests: Hashes keyed by the hashed thing: ``schema`` (the
            snapshot's column names and dtypes), ``data`` (its row
            contents) and ``raw`` (the raw source bytes, or an empty string
            when they were not available).
        rows: Number of rows in the snapshot.
        layout: Mapping from column name to source type name.
        captured: Capture time as supplied by the caller.
        watermark: Source watermark, or an empty string if none.
        migrations: The snapshot's layout steps, applied by `Sources`.
    """

    migrations: ClassVar[tuple[records.Migration, ...]] = (
        records.Nested(
            renames={
                "source_id": "source",
                "source_uri": "uri",
                "snapshot_id": "snapshot",
                "row_count": "rows",
                "schema": "layout",
                "captured_at": "captured",
            },
            groups={"digests": DIGESTS},
        ),
    )

    source: str
    uri: str
    snapshot: str
    digests: Mapping[str, str]
    rows: int
    layout: Mapping[str, str]
    captured: str
    watermark: str = ""

    def __post_init__(self) -> None:
        """Validates identity, shape, and schema fields.

        Raises:
            ValueError: If a required identity or time field is blank, the
                digests are not exactly ``schema``, ``data`` and ``raw`` or
                the schema or data digest is blank, the row count is
                negative, the layout is empty, or a column name or type name
                is blank.
        """
        for name in ("source", "uri", "snapshot", "captured"):
            if not getattr(self, name).strip():
                logger.debug("snapshot field %s is blank", name)
                raise errors.InputError(f"{name} must not be empty")
        if set(self.digests) != {"schema", "data", "raw"}:
            logger.debug("snapshot digests are not schema, data and raw")
            raise errors.InputError("digests must hold schema, data and raw")
        for name in ("schema", "data"):
            if not self.digests[name].strip():
                logger.debug("snapshot %s digest is blank", name)
                raise errors.InputError(f"{name} digest must not be empty")
        object.__setattr__(self, "digests", dict(self.digests))
        if self.rows < 0:
            logger.debug("snapshot row count is negative")
            raise errors.InputError("rows must not be negative")
        if not self.layout:
            logger.debug("snapshot layout is empty")
            raise errors.InputError("layout must not be empty")
        if any(
            not name.strip() or not kind.strip()
            for name, kind in self.layout.items()
        ):
            logger.debug("a snapshot layout name or type is blank")
            raise errors.InputError("layout names and types must not be empty")

    @classmethod
    def restore(
        cls,
        manifest: data.Manifest,
        layout: Mapping[str, str],
        captured: str,
    ) -> Self:
        """Builds a source snapshot from the immutable dataset manifest.

        Args:
            manifest: Manifest of the ingested dataset. An empty URI is
                treated as ``memory://``.
            layout: Mapping from column name to source type name.
            captured: Capture time to record.

        Returns:
            A snapshot whose identity, hashes and row count come from the
            manifest; the raw source hash is taken from the manifest's
            ``raw-source`` lineage hash, or is empty when absent.
        """
        place = connectors.Locator.canonicalize(manifest.uri or "memory://")
        uri = place.uri
        return cls(
            source=place.identify(),
            uri=uri,
            snapshot=manifest.snapshot,
            digests={
                "schema": manifest.digests["schema"],
                "data": manifest.digests["data"],
                "raw": manifest.lineage.digests.get("raw-source", ""),
            },
            rows=manifest.rows,
            layout=dict(layout),
            captured=captured,
        )

    def encode(self) -> dict[str, Any]:
        """Serializes the snapshot.

        Returns:
            A JSON-compatible mapping of every field, with the layout
            sorted by column name.
        """
        return {
            "source": self.source,
            "uri": self.uri,
            "snapshot": self.snapshot,
            "digests": dict(self.digests),
            "rows": self.rows,
            "layout": dict(sorted(self.layout.items())),
            "captured": self.captured,
            "watermark": self.watermark,
        }

    @classmethod
    def decode(cls, record: Mapping[str, Any]) -> Self:
        """Rebuilds a source snapshot from serialized evidence.

        Args:
            record: Mapping as produced by `encode`. The keys other than
                ``digests.raw`` and ``watermark`` are required; those two
                default to an empty string.

        Returns:
            The reconstructed snapshot.
        """
        digests = dict(record["digests"])
        return cls(
            source=str(record["source"]),
            uri=str(record["uri"]),
            snapshot=str(record["snapshot"]),
            digests={
                "schema": str(digests["schema"]),
                "data": str(digests["data"]),
                "raw": str(digests.get("raw", "")),
            },
            rows=int(record["rows"]),
            layout={
                str(name): str(kind)
                for name, kind in dict(record["layout"]).items()
            },
            captured=str(record["captured"]),
            watermark=str(record.get("watermark", "")),
        )


@dataclasses.dataclass(frozen=True, slots=True)
class Compatibility:
    """Decision describing how one source schema changed from another.

    Attributes:
        previous: Snapshot compared against, or None for the first snapshot
            of a source.
        current: Snapshot being judged.
        added: Sorted names of columns present only in the current schema.
        removed: Sorted names of columns present only in the previous
            schema.
        changed: Sorted names of columns in both schemas whose type name
            differs.
    """

    previous: str | None
    current: str
    added: tuple[str, ...]
    removed: tuple[str, ...]
    changed: tuple[str, ...]

    KEYS: ClassVar[records.Migration] = records.Nested(
        {},
        groups={
            "snapshots": {
                "previous_snapshot_id": "previous",
                "current_snapshot_id": "current",
            }
        },
    )
    """Version-1 keys to the written ones; `downgrade` restores version 1."""

    @property
    def compatible(self) -> bool:
        """Whether no column was removed or changed (additions allowed)."""
        return not self.removed and not self.changed

    @property
    def status(self) -> str:
        """The stable schema-evolution status.

        One of ``initial`` (no previous snapshot), ``breaking`` (a column
        was removed or changed), ``additive`` (columns only added) or
        ``unchanged``.
        """
        if self.previous is None:
            return "initial"
        if self.removed or self.changed:
            return "breaking"
        return "additive" if self.added else "unchanged"

    @classmethod
    def diff(cls, previous: Observation | None, current: Observation) -> Self:
        """Compares two snapshots without silently accepting breaking changes.

        Args:
            previous: The earlier snapshot of the source, or None if there is
                none.
            current: The snapshot being judged.

        Returns:
            The decision. With no previous snapshot all column lists are empty
            and the status is ``initial``; otherwise the lists hold the sorted
            names of added, removed and type-changed columns.
        """
        if previous is None:
            return cls(None, current.snapshot, (), (), ())
        before = set(previous.layout)
        after = set(current.layout)
        decision = cls(
            previous.snapshot,
            current.snapshot,
            tuple(sorted(after - before)),
            tuple(sorted(before - after)),
            tuple(
                sorted(
                    name
                    for name in before & after
                    if previous.layout[name] != current.layout[name]
                )
            ),
        )
        logger.debug("schema evolution of a source is %s", decision.status)
        return decision

    def encode(self) -> dict[str, Any]:
        """Serializes the compatibility decision.

        Returns:
            A JSON-compatible mapping with both snapshot ids under
            ``snapshots.{previous, current}``, ``status``, ``compatible`` and
            the added, removed and changed column names as lists.
        """
        return self.KEYS.upgrade(
            {
                "previous_snapshot_id": self.previous,
                "current_snapshot_id": self.current,
                "status": self.status,
                "compatible": self.compatible,
                "added": list(self.added),
                "removed": list(self.removed),
                "changed": list(self.changed),
            }
        )


@dataclasses.dataclass
class Sources:
    """Append-only source snapshot history for a run or source project.

    Attributes:
        snapshots: Mapping from source id to that source's snapshots, in
            registration order.
        migrations: The registry's version steps, oldest first; version 2
            renamed the keys of every snapshot.
    """

    migrations: ClassVar[tuple[records.Migration, ...]] = (
        records.Nested(
            parts={
                "sources": records.Nested(
                    parts={"snapshots": Observation.migrations[0]}
                )
            }
        ),
    )

    snapshots: dict[str, tuple[Observation, ...]] = dataclasses.field(
        default_factory=dict
    )

    def register(self, snapshot: Observation) -> None:
        """Registers a snapshot idempotently and rejects conflicting repeats.

        Registering a snapshot whose id is already present with identical
        evidence is a no-op.

        Args:
            snapshot: The snapshot to append to its source's history.

        Raises:
            ValueError: If the snapshot id is already registered for the
                source with different evidence.
        """
        history = self.snapshots.get(snapshot.source, ())
        for existing in history:
            if existing.snapshot == snapshot.snapshot:
                same = (
                    existing.source == snapshot.source
                    and existing.uri == snapshot.uri
                    and dict(existing.digests) == dict(snapshot.digests)
                    and existing.rows == snapshot.rows
                    and dict(existing.layout) == dict(snapshot.layout)
                    and existing.watermark == snapshot.watermark
                )
                if not same:
                    logger.debug(
                        "a snapshot id is registered with other evidence"
                    )
                    raise errors.InputError(
                        "snapshot id is already registered with different "
                        "evidence"
                    )
                return
        self.snapshots[snapshot.source] = (*history, snapshot)
        logger.info("registered snapshot %d of a source", len(history) + 1)

    def latest(self, source: str) -> Observation | None:
        """Finds the most recently registered snapshot for a source.

        Args:
            source: Identity of the source.

        Returns:
            The latest snapshot, or None if the source has none.
        """
        history = self.snapshots.get(source, ())
        return history[-1] if history else None

    def compatibility(self, snapshot: Observation) -> Compatibility:
        """Compares a candidate snapshot with the source's latest snapshot.

        Args:
            snapshot: The candidate snapshot (not registered by this call).

        Returns:
            The schema decision against the latest registered snapshot of
            the same source; ``initial`` if there is none.
        """
        return Compatibility.diff(self.latest(snapshot.source), snapshot)

    def encode(self) -> dict[str, Any]:
        """Serializes the registry.

        Returns:
            A JSON-compatible mapping with the current ``schema_version``
            and the sources sorted by id, each with its snapshots in
            registration order.
        """
        return {
            "schema_version": records.ORIGIN + len(self.migrations),
            "sources": [
                {
                    "source_id": source,
                    "snapshots": [snapshot.encode() for snapshot in snapshots],
                }
                for source, snapshots in sorted(self.snapshots.items())
            ],
        }

    def canonical(self) -> str:
        """Serializes the registry with canonical JSON ordering.

        Returns:
            Compact, ASCII-only JSON of `encode` with sorted keys.
        """
        return json.dumps(
            self.encode(),
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        )

    @classmethod
    def decode(cls, record: Mapping[str, Any]) -> Self:
        """Rebuilds a source registry from serialized evidence.

        Snapshots are re-registered, so conflicting duplicate snapshot ids
        are rejected as by `register`. A registry stored at an older schema
        version is migrated first.

        Args:
            record: Mapping as produced by `encode`.

        Returns:
            The reconstructed registry.

        Raises:
            ValueError: If the schema version is missing or newer than this
                build, ``sources`` or a source's ``snapshots`` is not a list,
                or a snapshot's source id differs from the source it is
                listed under.
            TypeError: If an entry of ``sources`` is not a mapping.
        """
        if not isinstance(record.get("schema_version"), int):
            logger.debug("the source registry has no schema version")
            raise errors.InputError(
                "unsupported source registry schema version"
            )
        layout = records.History(cls.migrations, "Sources").load(record)
        sources = layout.get("sources")
        if not isinstance(sources, list):
            logger.debug("the source registry sources are not a list")
            raise errors.InputError("sources must be a list")
        registry = cls()
        for source in sources:
            if not isinstance(source, Mapping):
                logger.debug("a source registry entry is not a mapping")
                raise errors.KindError("each source must be a mapping")
            identity = str(source["source_id"])
            snapshots = source.get("snapshots")
            if not isinstance(snapshots, list):
                logger.debug("a source's snapshots are not a list")
                raise errors.InputError("source snapshots must be a list")
            for item in snapshots:
                snapshot = Observation.decode(item)
                if snapshot.source != identity:
                    logger.debug("a snapshot is listed under another source")
                    raise errors.InputError(
                        "snapshot source id does not match registry"
                    )
                registry.register(snapshot)
        return registry

    @classmethod
    def parse(cls, serialized: str) -> Self:
        """Rebuilds a source registry from canonical JSON.

        Args:
            serialized: JSON text as produced by `canonical`.

        Returns:
            The reconstructed registry.

        Raises:
            TypeError: If the JSON document is not an object.
        """
        record = json.loads(serialized)
        if not isinstance(record, Mapping):
            logger.debug("the serialized registry is not an object")
            raise errors.KindError("serialized registry must contain an object")
        return cls.decode(record)


@dataclasses.dataclass(frozen=True, slots=True)
class Registry:
    """Durable, atomic file store for source history across runs.

    Attributes:
        path: Location of the JSON file holding the registry.
    """

    path: pathlib.Path

    def load(self) -> Sources:
        """Loads the registry or returns an empty registry for a new store.

        Returns:
            The stored registry, or an empty one if the file does not exist.
        """
        if not self.path.exists():
            return Sources()
        return Sources.parse(self.path.read_text(encoding="utf-8"))

    def save(self, registry: Sources) -> None:
        """Atomically publishes a complete registry snapshot.

        A failed serialization or write leaves the previous registry intact.
        The caller owns coordination between multiple writers; this store
        guarantees that readers never observe a partial JSON document.

        Args:
            registry: The complete registry to publish.

        Raises:
            TypeError: If `registry` is not a `Sources`.
        """
        if not isinstance(registry, Sources):
            logger.debug("only a Sources registry can be saved")
            raise errors.KindError("registry must be Sources")
        content = registry.canonical() + "\n"
        durability.disk.write(self.path, content.encode("utf-8"))
        logger.info("saved the source registry")

    def register(self, snapshot: Observation) -> Compatibility:
        """Compares, registers, and durably publishes one source snapshot.

        Args:
            snapshot: The snapshot to record.

        Returns:
            The schema decision against the latest stored snapshot of the
            same source, computed before the snapshot is added.
        """
        registry = self.load()
        compatibility = registry.compatibility(snapshot)
        registry.register(snapshot)
        self.save(registry)
        return compatibility
