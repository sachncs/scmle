"""The versioned catalog of one data snapshot and its verified file."""

from collections.abc import Iterable
from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
import json
import logging
import pathlib
from typing import Any
from typing import ClassVar
from typing import Self

from scmle import durability
from scmle.contracts import errors
from scmle.contracts import records
from scmle.data.catalog import canon
from scmle.data.catalog import evidence
from scmle.data.catalog import identity
from scmle.data.catalog import inspection

logger = logging.getLogger(__name__)

PARTS = {
    "source": identity.Source.migrations[:1],
    "missingness": evidence.Missingness.migrations,
    "duplicates": evidence.Duplication.migrations,
    "label": evidence.Labeling.migrations,
}


@dataclasses.dataclass(frozen=True, kw_only=True)
class Parts(records.Migration):
    """The version-1 to version-2 step of a catalog, nested parts included.

    After the top-level renames, `lift` moves ``content_identity`` under
    ``digests`` and moves every nested part by its own steps; `lower` undoes
    it before the renames are undone.

    Attributes:
        parts: Key of a nested part to the part's own version steps.
    """

    parts: Mapping[str, tuple[records.Migration, ...]] = dataclasses.field(
        default_factory=dict
    )

    def upgrade(self, layout: records.Layout) -> records.Layout:
        """Returns a stored catalog moved one version up, parts included.

        Args:
            layout: The catalog at version 1.

        Returns:
            The catalog at version 2.
        """
        return self.lift(super().upgrade(layout))

    def downgrade(self, layout: records.Layout) -> records.Layout:
        """Returns a stored catalog moved one version down, parts included.

        Args:
            layout: The catalog at version 2.

        Returns:
            The catalog at version 1.
        """
        return super().downgrade(self.lower(dict(layout)))

    def lift(self, layout: records.Layout) -> records.Layout:
        """Moves a renamed version-1 catalog's nested parts to version 2.

        Args:
            layout: The catalog after its top-level keys were renamed.

        Returns:
            The catalog with ``content_identity`` nested as
            ``digests.content`` and every part's keys renamed.
        """
        moved = {
            key: value for key, value in layout.items() if key in self.parts
        }
        lifted = {
            key: records.History(self.parts[key]).upgrade(
                dict(value), records.ORIGIN
            )
            for key, value in moved.items()
        }
        rest = {
            key: value
            for key, value in layout.items()
            if key not in self.parts and key != "content_identity"
        }
        if "columns" in rest:
            rest["columns"] = [
                records.History(evidence.Field.migrations).upgrade(
                    dict(field), records.ORIGIN
                )
                for field in rest["columns"]
            ]
        if "content_identity" in layout:
            rest["digests"] = {"content": layout["content_identity"]}
        return {**rest, **lifted}

    def lower(self, layout: records.Layout) -> records.Layout:
        """Undoes `lift`.

        Args:
            layout: A version-2 catalog.

        Returns:
            The catalog with its parts and content digest in version-1 form.
        """
        moved = {
            key: value for key, value in layout.items() if key in self.parts
        }
        lowered = {
            key: records.History(self.parts[key]).downgrade(dict(value))
            for key, value in moved.items()
        }
        rest = {
            key: value
            for key, value in layout.items()
            if key not in self.parts and key != "digests"
        }
        if "columns" in rest:
            rest["columns"] = [
                records.History(evidence.Field.migrations).downgrade(
                    dict(field)
                )
                for field in rest["columns"]
            ]
        if "digests" in layout:
            rest["content_identity"] = layout["digests"]["content"]
        return {**rest, **lowered}


MIGRATIONS = (
    Parts(
        renames={
            "data_kind": "kind",
            "schema": "columns",
            "sample_count": "samples",
            "release_blockers": "blockers",
        },
        parts=PARTS,
    ),
    records.Nested({}, parts={"source": identity.Source.migrations[1]}),
)
CATALOG_SCHEMA_VERSION = records.ORIGIN + len(MIGRATIONS)


class Contents:
    """The checks and canonical encoding of a catalog's fields.

    `Catalog` runs the checks once at construction and publishes the
    encoding with its digest.
    """

    __slots__ = ()

    source: identity.Source
    kind: str
    shape: tuple[int, ...]
    columns: tuple[evidence.Field, ...]
    samples: int
    missingness: evidence.Missingness
    duplicates: evidence.Duplication
    label: evidence.Labeling
    digests: Mapping[str, str]
    limitations: tuple[str, ...]
    blockers: tuple[str, ...]
    schema_version: int

    def census(self) -> None:
        """Checks the two integer fields of the catalog.

        Raises:
            KindError: If `samples` or `schema_version` is not an integer
                (booleans are rejected).
            InputError: If `samples` is negative or `schema_version` is not
                the supported version.
        """
        samples: object = self.samples
        version: object = self.schema_version
        if isinstance(samples, bool) or not isinstance(samples, int):
            logger.debug("catalog samples is not an integer")
            raise errors.KindError("samples must be an integer")
        if samples < 0:
            logger.debug("catalog samples is negative")
            raise errors.InputError("samples must not be negative")
        if isinstance(version, bool) or not isinstance(version, int):
            logger.debug("catalog schema version is not an integer")
            raise errors.KindError("schema_version must be an integer")
        if version != CATALOG_SCHEMA_VERSION:
            logger.debug("catalog schema version %d is not supported", version)
            raise errors.InputError("unsupported catalog schema version")

    def vet(self) -> tuple[evidence.Field, ...]:
        """Checks the classes and values of the catalog's fields.

        Returns:
            The columns as a tuple, read from the catalog once.

        Raises:
            KindError: If ``source``, ``missingness``, ``duplicates``,
                ``label``, or a column has the wrong class, or if ``samples``
                or ``schema_version`` is not an integer (booleans are
                rejected).
            InputError: If ``kind`` is empty, ``samples`` is negative,
                ``schema_version`` is unsupported, ``shape`` has a negative or
                non-integer entry, ``limitations`` is empty or has a blank
                entry, or ``blockers`` has a blank entry.
        """
        if not isinstance(self.source, identity.Source):
            logger.debug("catalog source is not a Source")
            raise errors.KindError("source must be Source")
        kind: object = self.kind
        if not isinstance(kind, str) or not kind.strip():
            logger.debug("catalog kind is empty")
            raise errors.InputError("kind must not be empty")
        self.census()
        dimensions: Iterable[object] = self.shape
        if any(
            isinstance(dimension, bool)
            or not isinstance(dimension, int)
            or dimension < 0
            for dimension in dimensions
        ):
            logger.debug("catalog shape holds a bad dimension")
            raise errors.InputError("shape must contain non-negative integers")
        fields = tuple(self.columns)
        if any(not isinstance(field, evidence.Field) for field in fields):
            logger.debug("catalog columns hold a record that is not a Field")
            raise errors.KindError("columns must contain Field records")
        if not isinstance(self.missingness, evidence.Missingness):
            logger.debug("catalog missingness is not Missingness")
            raise errors.KindError("missingness must be Missingness")
        if not isinstance(self.duplicates, evidence.Duplication):
            logger.debug("catalog duplicates is not Duplication")
            raise errors.KindError("duplicates must be Duplication")
        if not isinstance(self.label, evidence.Labeling):
            logger.debug("catalog label is not Labeling")
            raise errors.KindError("label must be Labeling")
        limitations: Iterable[object] = self.limitations
        blockers: Iterable[object] = self.blockers
        if not self.limitations or any(
            not isinstance(item, str) or not item.strip()
            for item in limitations
        ):
            logger.debug("catalog limitations are empty or blank")
            raise errors.InputError(
                "limitations must contain non-empty strings"
            )
        if any(
            not isinstance(item, str) or not item.strip() for item in blockers
        ):
            logger.debug("catalog blockers hold a blank entry")
            raise errors.InputError("blockers must contain non-empty strings")
        return fields

    def fingerprint(self) -> dict[str, str]:
        """Checks and normalizes the catalog's digests.

        Returns:
            The ``content`` digest, normalized to ``sha256:`` and lowercase
            hex.

        Raises:
            InputError: If the digests hold anything but a SHA-256
                ``content`` digest.
        """
        if set(self.digests) != {"content"}:
            logger.debug("catalog digests do not hold exactly the content")
            raise errors.InputError("digests must hold the content digest")
        return {
            "content": identity.Digest(
                value=self.digests["content"], name="content"
            ).assay()
        }

    @property
    def digest(self) -> str:
        """The digest of all catalog evidence except this digest.

        This is the ``sha256:`` digest of ``contents()``.
        """
        return canon.Canon(value=self.contents()).fingerprint()

    def contents(self) -> dict[str, Any]:
        """Returns canonical catalog content without the external digest.

        Returns:
            A JSON-native dictionary of every catalog field, with nested
            summaries converted by their own ``encode``.
        """
        return {
            "schema_version": self.schema_version,
            "source": self.source.encode(),
            "kind": self.kind,
            "shape": list(self.shape),
            "columns": [field.encode() for field in self.columns],
            "samples": self.samples,
            "missingness": self.missingness.encode(),
            "duplicates": self.duplicates.encode(),
            "label": self.label.encode(),
            "digests": dict(self.digests),
            "limitations": list(self.limitations),
            "blockers": list(self.blockers),
        }

    def encode(self) -> dict[str, Any]:
        """Returns JSON-native catalog evidence with its integrity digest.

        Returns:
            The content dictionary plus the catalog digest as ``digest``.
        """
        record = self.contents()
        record["digest"] = self.digest
        return record

    def canonize(self) -> str:
        """Returns canonical catalog content suitable for verification.

        Returns:
            Canonical JSON text of ``contents()``.
        """
        return canon.Canon(value=self.contents()).canonize()


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Catalog(Contents):
    """Versioned, model-agnostic curation evidence for one data snapshot.

    The contract accepts arbitrary caller-owned observations, but it never
    silently invents a content hash for an opaque object.  Use ``observe``
    for supported Python data structures or ``glean`` when a
    caller-owned adapter can provide trustworthy evidence for another format.
    ``digests`` holds ``content``, the SHA-256 digest of the data content.
    """

    __module__ = "scmle.data.catalog"

    migrations: ClassVar[tuple[records.Migration, ...]] = MIGRATIONS

    source: identity.Source
    kind: str
    shape: tuple[int, ...]
    columns: tuple[evidence.Field, ...]
    samples: int
    missingness: evidence.Missingness
    duplicates: evidence.Duplication
    label: evidence.Labeling
    digests: Mapping[str, str]
    limitations: tuple[str, ...]
    blockers: tuple[str, ...]
    schema_version: int = CATALOG_SCHEMA_VERSION

    def __post_init__(self) -> None:
        """Validates evidence consistency before publication.

        Raises:
            TypeError: If ``source``, ``missingness``, ``duplicates``,
                ``label``, or a column has the wrong class, or if
                ``samples`` or ``schema_version`` is not an integer
                (booleans are rejected).
            ValueError: If ``kind`` is empty, ``samples`` is negative,
                ``schema_version`` is unsupported, ``shape`` has a
                negative or non-integer entry, ``limitations`` is empty or has
                a blank entry, ``blockers`` has a blank entry, or
                ``digests`` does not hold exactly a SHA-256 ``content``
                digest.
        """
        object.__setattr__(self, "columns", self.vet())
        object.__setattr__(self, "digests", self.fingerprint())
        object.__setattr__(self, "kind", self.kind.strip())
        object.__setattr__(self, "limitations", tuple(self.limitations))
        object.__setattr__(
            self, "blockers", tuple(dict.fromkeys(self.blockers))
        )

    @staticmethod
    def load(path: str | pathlib.Path) -> tuple[Mapping[str, Any], str]:
        """Reads catalog evidence and separates its recorded digest.

        Args:
            path: A file written by ``Catalog.write``.

        Returns:
            The catalog content without its digest, and that digest. The
            digest is stored as ``digest``, or as ``catalog_digest`` by
            version 2 and older.

        Raises:
            InputError: If the file cannot be read or parsed, is not a JSON
                object, or lacks a string digest.
        """
        try:
            record = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
        except (OSError, TypeError, ValueError) as error:
            logger.debug(
                "catalog evidence is missing or invalid JSON", exc_info=True
            )
            raise errors.InputError(
                "catalog evidence is missing or invalid JSON"
            ) from error
        if not isinstance(record, dict):
            logger.debug("catalog evidence is not a JSON object")
            raise errors.InputError("catalog evidence must be a JSON object")
        key = "digest" if "digest" in record else "catalog_digest"
        expected = record.get(key)
        if not isinstance(expected, str):
            logger.debug("catalog evidence has no string digest")
            raise errors.InputError(
                "catalog evidence is missing catalog_digest"
            )
        payload = dict(record)
        del payload[key]
        return payload, expected

    @classmethod
    def glean(
        cls,
        source: identity.Source | str | pathlib.Path,
        kind: str,
        shape: Sequence[int],
        columns: Sequence[evidence.Field],
        samples: int,
        missingness: evidence.Missingness,
        duplicates: evidence.Duplication,
        label: evidence.Labeling,
        content: str,
        limitations: Sequence[str],
        blockers: Sequence[str] = (),
    ) -> Self:
        """Builds a catalog from adapter-owned evidence for any data format.

        Args:
            source: The data source, or a URI or path that is wrapped in a
                ``Source`` with default governance fields.
            kind: Name of the kind of data observed.
            shape: Dimensions of the data.
            columns: Ordered fields of the observed schema.
            samples: Number of samples (rows) observed.
            missingness: Observed missing-value summary.
            duplicates: Observed duplicate-row summary.
            label: Label summary.
            content: SHA-256 digest of the data content.
            limitations: Non-empty statements of what the evidence does not
                establish.
            blockers: Conditions that block release; duplicates are
                removed, keeping first-seen order.

        Returns:
            The validated catalog.
        """
        adopted = identity.Source.adopt(source)
        return cls(
            source=adopted,
            kind=kind,
            shape=tuple(shape),
            columns=tuple(columns),
            samples=samples,
            missingness=missingness,
            duplicates=duplicates,
            label=label,
            digests={"content": content},
            limitations=tuple(limitations),
            blockers=tuple(blockers),
        )

    @classmethod
    def observe(
        cls,
        data: Any,
        source: identity.Source | str | pathlib.Path = "memory://",
        label_column: str | None = None,
        content_identity: str | None = None,
        limitations: Sequence[str] = (),
        release_blockers: Sequence[str] = (),
    ) -> Self:
        """Observes common Python dataset forms without fitting a model.

        Supported forms include pandas frames and series, NumPy arrays,
        mappings of columns, sequences of records or values, scalars, and
        bytes.  Opaque objects require ``content_identity`` so the catalog
        cannot publish a non-reproducible identity.

        Args:
            data: The object to observe.
            source: The data source, or a URI or path that is wrapped in a
                ``Source`` with default governance fields.
            label_column: Name of the label column, or None when no label
                is declared.
            content_identity: Caller-supplied SHA-256 digest of the
                content, or None to compute one from the observed content.
            limitations: Extra limitation statements appended to the
                observed ones.
            release_blockers: Extra release blockers appended to those
                derived from the source metadata and the observation.

        Returns:
            A catalog whose limitations and release blockers combine the
            built-in curation-only limitation, those found while
            observing, and the caller's, with duplicates removed in
            first-seen order.
        """
        adopted = identity.Source.adopt(source)
        observation = inspection.Observation.examine(
            data, label_column, content_identity
        )
        notes = [
            "curation_only_no_model_fit_or_performance_claim",
            *observation.limitations,
            *limitations,
        ]
        blocks = adopted.withhold()
        blocks.extend(observation.blockers)
        blocks.extend(release_blockers)
        return cls.glean(
            source=adopted,
            kind=observation.kind,
            shape=observation.shape,
            columns=observation.schema,
            samples=observation.samples,
            missingness=observation.missingness,
            duplicates=observation.duplicates,
            label=observation.label,
            content=observation.identity,
            limitations=tuple(dict.fromkeys(notes)),
            blockers=tuple(dict.fromkeys(blocks)),
        )

    def write(self, path: str | pathlib.Path) -> None:
        """Persists the catalog atomically as verified JSON evidence.

        Args:
            path: Destination file.  The indented JSON, including
                digest (``digest``), is written atomically.
        """
        encoded = (
            json.dumps(
                self.encode(),
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            )
            + "\n"
        ).encode("utf-8")
        durability.disk.write(path, encoded)

    @classmethod
    def read(cls, path: str | pathlib.Path) -> Self:
        """Reads a catalog and fail closed if its digest or schema is invalid.

        The digest is checked on the content as stored, before an older
        layout is migrated, so an older catalog verifies as it was written.

        Args:
            path: A file written by ``write``.

        Returns:
            The catalog rebuilt from the file, whose recorded digest matches
            the digest of its stored content.

        Raises:
            ValueError: If the file cannot be read or parsed, is not a JSON
                object, lacks a string digest, its digest does
                not match the stored content, or the content does not
                rebuild into a valid catalog.
        """
        payload, expected = cls.load(path)
        if not isinstance(payload.get("schema_version"), int):
            logger.debug("catalog evidence has no integer schema version")
            raise errors.InputError("catalog evidence schema is invalid")
        claimed = identity.Digest(value=expected, name="catalog_digest")
        if claimed.assay() != canon.Canon(value=payload).fingerprint():
            logger.debug("catalog digest does not match its content")
            raise errors.InputError(
                "catalog digest does not match catalog content"
            )
        try:
            catalog = cls.decode(payload)
        except (KeyError, TypeError, ValueError) as error:
            logger.debug(
                "catalog evidence does not rebuild a catalog", exc_info=True
            )
            raise errors.InputError(
                "catalog evidence schema is invalid"
            ) from error
        logger.info("read a catalog of %s data", catalog.kind)
        return catalog

    @classmethod
    def decode(cls, record: Mapping[str, Any]) -> Self:
        """Rebuilds a catalog from content without trusting its digest.

        A record stored at an older schema version (none means 1) is
        migrated first.

        Args:
            record: A mapping of catalog content as produced by ``encode``.
                Any stored digest is not checked here. A missing
                required entry raises ``KeyError``; ``blockers`` may be
                absent.

        Returns:
            The reconstructed catalog.

        Raises:
            ValueError: If ``schema_version`` is not an integer or is newer
                than this build.
        """
        layout = records.History(cls.migrations, "Catalog").load(record)
        return cls(
            source=identity.Source.decode(layout["source"]),
            kind=str(layout["kind"]),
            shape=tuple(int(value) for value in layout["shape"]),
            columns=tuple(
                evidence.Field.decode(field) for field in layout["columns"]
            ),
            samples=int(layout["samples"]),
            missingness=evidence.Missingness.decode(layout["missingness"]),
            duplicates=evidence.Duplication.decode(layout["duplicates"]),
            label=evidence.Labeling.decode(layout["label"]),
            digests={"content": str(layout["digests"]["content"])},
            limitations=tuple(str(item) for item in layout["limitations"]),
            blockers=tuple(str(item) for item in layout.get("blockers", ())),
        )
