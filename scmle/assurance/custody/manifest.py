"""Split manifest v2: a full-length hash over the whole three-way split.

The v1 `Manifest.fingerprint` is `sha256(repr(...))` cut to 16 hex
characters. That is too short to be a commitment and depends on Python's
`repr`. Version 2 hashes canonical JSON of every id, the strategy, seed,
embargo, the charter hash and the data hash, and keeps the full 64 hex
digits. A version 1 manifest is refused.
"""

from collections.abc import Mapping
import dataclasses
import hashlib
import logging
from typing import Any
from typing import ClassVar
from typing import Self

import pandas

from scmle.assurance.custody import merkle
from scmle.contracts import errors
from scmle.contracts import qualification
from scmle.contracts import records
from scmle.contracts import signing

logger = logging.getLogger(__name__)

MANIFEST_VERSION = 2
SCOPES = ("confirmatory", "exploratory_unconfirmed")
HASH_FIELD = "sha256"
Fold = tuple[tuple[int, ...], tuple[int, ...]]


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Digests:
    """Hashes a split manifest binds.

    Attributes:
        charter: Hash of the governing charter.
        data: Hash of the dataset the ids index into.
    """

    charter: str
    data: str


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Sets:
    """Row ids of each part of the split.

    Attributes:
        exploration: Rows of `X`, the only rows exploration may read.
        confirmation: Rows of `C`, held sealed until the one unlock.
        embargo: Rows dropped from both sets.
        final: Rows of the final-evaluation set (`F` for temporal data,
            role `final_test` otherwise).
    """

    exploration: tuple[int, ...]
    confirmation: tuple[int, ...]
    embargo: tuple[int, ...]
    final: tuple[int, ...]

    @staticmethod
    def integers(value: Any, name: str) -> tuple[int, ...]:
        """Requires a tuple of integers.

        Args:
            value: The value to check.
            name: Field name used in error messages.

        Returns:
            `value`, unchanged.

        Raises:
            ValueError: If a member is not an integer (a bool does not
                count). `qualification.Field.tupled` raises first when
                `value` is not a tuple.
        """
        qualification.Field(name=name).tupled(value)
        if not all(
            isinstance(i, int) and not isinstance(i, bool) for i in value
        ):
            logger.debug("refused %s: a member is not an integer", name)
            raise errors.InputError(f"{name} must hold integers")
        members: tuple[int, ...] = value
        return members

    def groups(self) -> dict[str, tuple[int, ...]]:
        """Checks every set and returns them by name.

        Returns:
            Each set name mapped to its row ids.

        Raises:
            ValueError: If a set is not a tuple of integers (`integers`).
        """
        return {
            name: self.integers(getattr(self, name), f"sets.{name}")
            for name in SETS
        }


SETS = ("exploration", "confirmation", "embargo", "final")


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Manifest:
    """Immutable record of the three-way split.

    The manifest is stored at schema version 2, the one version it loads.
    Its seal (`sha256`) is computed on the stored layout (`body`).

    Attributes:
        strategy: Strategy of the underlying development/final split.
        seed: Seed of the carve.
        embargo: Rows dropped around temporal confirmation blocks.
        digests: Hashes of the governing charter and of the dataset.
        sets: Row ids of the exploration, confirmation, embargo and final
            sets.
        folds: Cross-validation folds as positions within
            `sets.exploration`.
        isolation: Isolation level per sealed set, as `(set, level)` pairs.
        scope: `confirmatory` or `exploratory_unconfirmed`.
        notes: Adjustments made while splitting.
        roots: Merkle root over the row content of each set, as
            `(set, root)` pairs. Empty for manifests written before roots
            existed; their hash is unchanged.
    """

    current: ClassVar[int] = 2

    strategy: str
    seed: int
    embargo: int
    digests: Digests
    sets: Sets
    folds: tuple[Fold, ...]
    isolation: tuple[tuple[str, str], ...]
    scope: str
    notes: tuple[str, ...] = ()
    roots: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        """Validates the manifest.

        Raises:
            ValueError: If `scope` is not a known scope, or a set repeats a
                row, or two sets share a row. The field checks of
                `qualification.Field.require`, `qualification.Field.count`,
                `qualification.Field.tupled` and `Sets.integers` raise on a
                malformed field.
        """
        qualification.Field(name="strategy").require(self.strategy)
        qualification.Field(name="digests.charter").require(
            self.digests.charter
        )
        qualification.Field(name="digests.data").require(self.digests.data)
        qualification.Field(name="seed").count(self.seed)
        qualification.Field(name="embargo").count(self.embargo)
        if self.scope not in SCOPES:
            raise errors.InputError(f"scope must be one of {SCOPES}")
        groups = self.sets.groups()
        seen: set[int] = set()
        for name, members in groups.items():
            if len(set(members)) != len(members):
                raise errors.InputError(f"sets.{name} repeats a row")
            if seen & set(members):
                raise errors.InputError(f"sets.{name} overlap another set")
            seen |= set(members)
        qualification.Field(name="folds").tupled(self.folds)
        qualification.Field(name="isolation").tupled(self.isolation)
        qualification.Field(name="notes").tupled(self.notes)
        qualification.Field(name="roots").tupled(self.roots)

    def body(self) -> dict[str, Any]:
        """Builds the content at the current schema version, without hash.

        Returns:
            A JSON-ready dict including the manifest version and the
            `schema_version`. `roots` is present only when it is not empty.
        """
        body: dict[str, Any] = {
            records.KEY: self.current,
            "manifest_version": MANIFEST_VERSION,
            "strategy": self.strategy,
            "seed": self.seed,
            "embargo": self.embargo,
            "digests": {
                "charter": self.digests.charter,
                "data": self.digests.data,
            },
            "sets": {name: list(getattr(self.sets, name)) for name in SETS},
            "folds": [
                {"fit": list(fit), "val": list(val)} for fit, val in self.folds
            ],
            "isolation": [list(pair) for pair in self.isolation],
            "scope": self.scope,
            "notes": list(self.notes),
        }
        if self.roots:
            body["roots"] = [list(pair) for pair in self.roots]
        return body

    @property
    def sha256(self) -> str:
        """SHA-256 of the canonical JSON of the manifest's `body`."""
        return hashlib.sha256(
            signing.Signer.canonicalise(self.body())
        ).hexdigest()

    def encode(self) -> dict[str, Any]:
        """Builds the JSON-ready record including the hash.

        Returns:
            The `body` with the `sha256` field added.
        """
        return {**self.body(), HASH_FIELD: self.sha256}

    def rowids(self) -> dict[str, tuple[int, ...]]:
        """Lists the row ids of each set that carries a content root.

        Returns:
            A dict from set name (`exploration`, `confirmation`,
            `final_test`) to its row ids.
        """
        return {
            "exploration": self.sets.exploration,
            "confirmation": self.sets.confirmation,
            "final_test": self.sets.final,
        }

    def verify(self, frame: pandas.DataFrame) -> None:
        """Checks the content of the rows against the recorded roots.

        Args:
            frame: The full dataset, indexed by position as the ids are.

        Raises:
            ArtifactError: If the manifest holds no roots or a root differs,
                which means a value inside a row changed.
        """
        if not self.roots:
            raise errors.ArtifactError("manifest holds no row content roots")
        ids_of = self.rowids()
        for name, root in self.roots:
            if merkle.Tree(frame=frame).root(ids_of[name]) != root:
                raise errors.ArtifactError(
                    f"rows of {name} differ from the manifest: a value changed"
                )

    @classmethod
    def decode(cls, record: Mapping[str, Any]) -> Self:
        """Rebuilds the manifest and verifies its hash.

        The record is verified, after it is rebuilt, against the hash of
        its stored layout. Unknown or missing fields
        raise ValueError from `qualification.Stored.require`, as does any
        invalid value from the constructor; only `notes` and `roots` may be
        absent.
        The version is checked before the fields.

        Args:
            record: A parsed manifest record as written by `encode`.

        Returns:
            The manifest.

        Raises:
            ArtifactError: If the manifest version is not 2 or the hash does
                not match the content.
        """
        values = dict(record)
        claimed = values.pop(HASH_FIELD, None)
        if values.get("manifest_version") != MANIFEST_VERSION:
            raise errors.ArtifactError("unsupported split manifest version")
        del values["manifest_version"]
        values = qualification.Stored(kind=cls).require(
            {
                "notes": (),
                "roots": (),
                **records.Version(cls.current, cls.__name__).load(values),
            }
        )
        sets = values["sets"]
        manifest = cls(
            strategy=values["strategy"],
            seed=values["seed"],
            embargo=values["embargo"],
            digests=Digests(
                charter=values["digests"]["charter"],
                data=values["digests"]["data"],
            ),
            sets=Sets(**{name: tuple(sets[name]) for name in SETS}),
            folds=tuple(
                (tuple(f["fit"]), tuple(f["val"])) for f in values["folds"]
            ),
            isolation=tuple(tuple(pair) for pair in values["isolation"]),
            scope=values["scope"],
            notes=tuple(values["notes"]),
            roots=tuple(tuple(p) for p in values["roots"]),
        )
        if claimed != manifest.sha256:
            raise errors.ArtifactError(
                "split manifest hash mismatch: the manifest was edited"
            )
        return manifest
