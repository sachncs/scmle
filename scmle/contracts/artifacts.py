"""Artifact contracts: the input schema and validation report of a bundle.

No category seen in fewer than `FLOOR` training rows is stored by its name
in any artifact. `Cloak.conceal` replaces each such level by its
`Cloak.token`, a keyed digest under a key derived from the fitted levels
(`Cloak.derive`); whoever holds
the fitted artifact recomputes the token of an incoming value and so still
recognises the level, but cannot read it back without guessing candidates.
"""

from collections.abc import Mapping
import dataclasses
import hashlib
import hmac
import logging
from typing import Any
from typing import ClassVar
from typing import Self

from scmle.contracts import records

logger = logging.getLogger(__name__)

# k-anonymity: a level shared by at least k rows identifies any one of them
# with probability at most 1/k; k = 5 (1/k = 20%) is the usual floor for
# released microdata (El Emam and Dankar 2008). A level seen fewer times is
# stored only as its token.
FLOOR = 5
# Bytes of the token key: 128 bits, so no table of digests of candidate
# values computed before the key was known applies to a stored token.
KEY = 16
# Hex characters a token keeps (64 bits): n distinct levels of one column
# share a token with probability about n^2 / 2^65, under 1e-9 for n = 10^5.
DIGEST = 16
# Domain separation of the token key, so it never equals another digest of
# the same text.
DOMAIN = b"scmle.contracts.artifacts.derive\n"
# Leading mark that tells a reader a stored level is a token, not a name.
MARK = "~"


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Cloak:
    """The keyed digest that stores a rare level without its name.

    Attributes:
        key: Hex token key, from `derive`.
    """

    key: str

    @classmethod
    def derive(cls, levels: Mapping[str, Mapping[str, int]]) -> Self:
        """The token key of a fit, from what was fitted.

        A key drawn at random would make two fits of the same rows store
        different tokens (and order encoded columns differently); a key
        derived from the fitted levels keeps fits reproducible while still
        differing between data sets. The key is a digest, so storing it
        reveals no level.

        Args:
            levels: Column to level to its row count.

        Returns:
            The cloak whose key is `KEY` bytes of SHA-256 over `DOMAIN` and
            the sorted levels, as hex.
        """
        digest = hashlib.sha256(DOMAIN)
        for column in sorted(levels):
            digest.update(f"{column}\n".encode())
            for level, count in sorted(levels[column].items()):
                digest.update(f"{level}\x00{count}\n".encode())
        logger.debug("derived a token key over %d columns", len(levels))
        return cls(key=digest.hexdigest()[: 2 * KEY])

    def token(self, value: str) -> str:
        """The stored form of a rare level.

        Args:
            value: The level as text.

        Returns:
            `MARK` and the first `DIGEST` hex characters of the HMAC-SHA256
            of `value` under `key`.
        """
        digest = hmac.new(
            bytes.fromhex(self.key), value.encode("utf-8"), hashlib.sha256
        ).hexdigest()
        return MARK + digest[:DIGEST]

    def conceal(
        self, counts: Mapping[str, int], floor: int = FLOOR
    ) -> dict[str, str]:
        """Maps each level to the form an artifact may store.

        Args:
            counts: Training rows per level.
            floor: Fewest rows a level needs to be stored by name.

        Returns:
            Level to itself when seen at least `floor` times, else to its
            `token`.
        """
        return {
            str(level): str(level) if count >= floor else self.token(str(level))
            for level, count in counts.items()
        }


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Interface:
    """Input contract of a trained model.

    Attributes:
        target: Name of the target column.
        task: Task type value.
        numeric: Numeric feature columns.
        categorical: Categorical feature columns.
        dtypes: Training dtype name per numeric and categorical feature.
        categories: Sorted categories seen in training per categorical
            column (when built from training data, capped in number); a
            level seen in fewer than `FLOOR` rows is stored as its
            `Cloak.token`.
        classes: Class labels for classification, else None.
        extras: Raw columns the caller must supply because the feature
            graph reads them, although the model does not use them directly.
        series: Ordered (time-series) feature nodes recomputed on the input
            batch at inference, as plain dictionaries.
        derived: Columns those nodes produce that the pipeline reads.
        digests: Digests by the hashed thing; ``graph`` is the hash of the
            feature graph, absent without one.
        group: Entity column the series nodes group by, if any.
        time: Column ordering the rows for series nodes, if any.
        targets: Output columns of a multi-target model, in order.
        optional: Columns used when supplied but not required (the
            sensitive column behind group-specific thresholds).
        salt: Hex key of the tokens in `categories`; empty when every
            level is stored by name.
        migrations: Version steps of the stored schema.
    """

    migrations: ClassVar[tuple[records.Migration, ...]] = (
        records.Nested(
            renames={
                "known_categories": "categories",
                "extra_inputs": "extras",
                "series_columns": "derived",
                "group_column": "group",
                "time_column": "time",
                "optional_inputs": "optional",
            },
            groups={"digests": {"graph_fingerprint": "graph"}},
        ),
    )

    target: str
    task: str
    numeric: tuple[str, ...]
    categorical: tuple[str, ...]
    dtypes: dict[str, str]
    categories: dict[str, list[str]]
    classes: tuple[Any, ...] | None
    extras: tuple[str, ...] = ()
    series: tuple[dict[str, Any], ...] = ()
    derived: tuple[str, ...] = ()
    digests: dict[str, str] = dataclasses.field(default_factory=dict)
    group: str | None = None
    time: str | None = None
    optional: tuple[str, ...] = ()
    targets: tuple[str, ...] = ()
    salt: str = ""

    def admits(self, column: str, value: str) -> bool:
        """Whether a value is a level seen in training.

        Args:
            column: A categorical column.
            value: The incoming value as text.

        Returns:
            True when `value` is stored by name or by its token.
        """
        known = self.categories.get(column, [])
        if value in known:
            return True
        return bool(self.salt) and Cloak(key=self.salt).token(value) in known

    @property
    def features(self) -> list[str]:
        """Columns the caller must supply: model features, then graph inputs."""
        return list(
            dict.fromkeys(self.numeric + self.categorical + self.extras)
        )

    @property
    def consumed(self) -> list[str]:
        """Columns the fitted pipeline reads (supplied plus computed series)."""
        return list(dict.fromkeys([*self.features, *self.derived]))

    def encode(self) -> dict[str, Any]:
        """Returns a JSON-serializable mapping; `salt` only when set.

        Returns:
            The schema record at the current schema version.
        """
        record = dataclasses.asdict(self)
        record["numeric"] = list(self.numeric)
        record["categorical"] = list(self.categorical)
        record["classes"] = None if self.classes is None else list(self.classes)
        record["extras"] = list(self.extras)
        record["series"] = list(self.series)
        record["derived"] = list(self.derived)
        if not self.salt:
            # A schema without tokens keeps the layout it always had.
            del record["salt"]
        record[records.KEY] = records.ORIGIN + len(self.migrations)
        return record

    def anchor(self) -> records.Layout:
        """Returns the schema in its version-1 layout, for identity digests.

        A digest that names the schema across runs (the serving schema
        digest) is computed on this layout, so renaming a stored key never
        changes it.

        Returns:
            The version-1 layout of the schema.
        """
        record = self.encode()
        del record[records.KEY]
        layout = records.History(self.migrations).downgrade(record)
        # Version 1 always wrote the fingerprint, empty without a graph.
        layout.setdefault("graph_fingerprint", "")
        return layout

    @classmethod
    def decode(cls, record: dict[str, Any]) -> Self:
        """Rebuilds a schema from `encode` output.

        A schema stored at an older schema version is migrated first.

        Args:
            record: A mapping as produced by `encode`, at any supported
                schema version; the later fields default to empty when
                absent.

        Returns:
            The schema.
        """
        record = records.History(cls.migrations, cls.__name__).load(record)
        classes = record["classes"]
        digests = {
            str(key): str(value)
            for key, value in record.get("digests", {}).items()
        }
        return cls(
            target=record["target"],
            task=record["task"],
            numeric=tuple(record["numeric"]),
            categorical=tuple(record["categorical"]),
            dtypes=record["dtypes"],
            categories=record["categories"],
            classes=None if classes is None else tuple(classes),
            extras=tuple(record.get("extras", ())),
            series=tuple(record.get("series", ())),
            derived=tuple(record.get("derived", ())),
            digests=digests,
            group=record.get("group"),
            time=record.get("time"),
            optional=tuple(record.get("optional", ())),
            targets=tuple(record.get("targets", ())),
            salt=str(record.get("salt", "")),
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Conformance:
    """Result of validating input data against a bundle schema.

    Attributes:
        missing: Required columns absent from the input.
        extra: Input columns that are neither required features nor the
            target column.
        gaps: Count of missing values for each present feature that has
            at least one.
        unseen: Per categorical column with any, the sorted values never
            seen in training (at most the first 20).
    """

    missing: tuple[str, ...]
    extra: tuple[str, ...]
    gaps: dict[str, int]
    unseen: dict[str, list[str]]

    @property
    def valid(self) -> bool:
        """Whether every required column is present."""
        return not self.missing
