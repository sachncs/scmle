"""The ingest block of the charter (formats 7 and 8).

Everything here is optional: a charter without an `Ingestion` serialises,
hashes and loads exactly as a format 1 to 6 charter did, and an `Ingestion`
without the format 8 sub-blocks (`entity` and `reconcile`) serialises
exactly as under format 7. The block fixes, before any data is read, how
much the source may be asked (queries, rows scanned, seconds), how many
features the grammar may propose (`B_feat`), the windows and the lag of the
as-of cutoff, the largest recording delay the reconciliation accepts, and
the tolerances of key and foreign-key inference. The tables and columns are
not here; they are in the ingest-plan file that the data spec names.
"""

from collections.abc import Mapping
import dataclasses
import logging
import re
from typing import Any
from typing import ClassVar
from typing import Self

from scmle.contracts import errors
from scmle.contracts import qualification
from scmle.contracts import records

logger = logging.getLogger(__name__)

HEX64 = re.compile(r"^[0-9a-f]{64}$")
PASS_KINDS = ("exact", "prefix", "soundex")
DEFAULT_WINDOWS = (7.0, 30.0, 90.0)
DEFAULT_FEATURE_BUDGET = 200


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Attribute:
    """A column of the run table compared to find duplicates of an entity.

    Attributes:
        name: Column name.
        fuzzy: Three-level string comparison instead of exact agreement.
    """

    current: ClassVar[int] = 1

    name: str
    fuzzy: bool = True

    def __post_init__(self) -> None:
        """Validates the record.

        A blank `name` raises `ValueError` (from `qualification.Field.require`).
        """
        qualification.Field(name="name").require(self.name)

    def encode(self) -> dict[str, Any]:
        """Serializes the record.

        Returns:
            A JSON-ready dict of the record's fields.
        """
        return dataclasses.asdict(self)

    @classmethod
    def decode(cls, record: Mapping[str, Any]) -> Self:
        """Rebuilds the record from a dict.

        Keys other than the fields, and missing fields, are rejected with
        the `ValueError` of `qualification.Stored.require`.

        Args:
            record: Field names to values, as produced by `encode`.

        Returns:
            The rebuilt record.
        """
        return cls(**qualification.Stored(kind=cls).require(record))


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Pass:
    """One blocking pass of the entity resolution.

    Attributes:
        field: Column the block key is built from.
        kind: `exact`, `prefix` or `soundex`.
        size: Prefix length for `prefix`.
    """

    current: ClassVar[int] = 1

    field: str
    kind: str = "exact"
    size: int = 3

    def __post_init__(self) -> None:
        """Validates the record.

        Raises:
            ValueError: If `field` is blank, `kind` is not in `PASS_KINDS`,
                or `size` is not an integer of at least 1.
        """
        qualification.Field(name="field").require(self.field)
        if self.kind not in PASS_KINDS:
            raise errors.InputError(f"kind must be one of {PASS_KINDS}")
        qualification.Field(name="size").count(self.size, minimum=1)

    def encode(self) -> dict[str, Any]:
        """Serializes the record.

        Returns:
            A JSON-ready dict of the record's fields.
        """
        return dataclasses.asdict(self)

    @classmethod
    def decode(cls, record: Mapping[str, Any]) -> Self:
        """Rebuilds the record from a dict.

        Keys other than the fields, and missing fields, are rejected with
        the `ValueError` of `qualification.Stored.require`.

        Args:
            record: Field names to values, as produced by `encode`.

        Returns:
            The rebuilt record.
        """
        return cls(**qualification.Stored(kind=cls).require(record))


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Entity:
    """Entity resolution whose result is the split's group column (format 8).

    Attributes:
        fields: Columns compared, fixed before any data is read.
        passes: Blocking passes.
        column: Name of the group column added to the run table; the split
            groups by it, so one real-world entity never straddles
            development and test.
    """

    current: ClassVar[int] = 1

    fields: tuple[Attribute, ...]
    passes: tuple[Pass, ...]
    column: str = "entity_group"

    def __post_init__(self) -> None:
        """Validates the block.

        Raises:
            ValueError: If `fields` or `passes` is not a tuple or is empty,
                two fields share a name, or `column` is blank.
        """
        qualification.Field(name="fields").tupled(self.fields)
        qualification.Field(name="passes").tupled(self.passes)
        if not self.fields or not self.passes:
            raise errors.InputError("an entity block needs fields and passes")
        names = [f.name for f in self.fields]
        if len(set(names)) != len(names):
            raise errors.InputError("duplicate entity field")
        qualification.Field(name="column").require(self.column)

    def encode(self) -> dict[str, Any]:
        """Serializes the block.

        Returns:
            A JSON-ready dict with `fields` and `passes` as lists of dicts
            and `column`.
        """
        return {
            "fields": [f.encode() for f in self.fields],
            "passes": [p.encode() for p in self.passes],
            "column": self.column,
        }

    @classmethod
    def decode(cls, record: Mapping[str, Any]) -> Self:
        """Rebuilds the block from a dict.

        Keys other than the fields, and missing fields, are rejected with
        the `ValueError` of `qualification.Stored.require`.

        Args:
            record: Field names to values, as produced by `encode`.

        Returns:
            The rebuilt block.
        """
        record = qualification.Stored(kind=cls).require(record)
        return cls(
            fields=tuple(Attribute.decode(f) for f in record["fields"]),
            passes=tuple(Pass.decode(p) for p in record["passes"]),
            column=record["column"],
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Total:
    """The total of one column that the source system owns.

    Attributes:
        column: Column of the extracted view.
        total: Its sum in the source system.
    """

    current: ClassVar[int] = 1

    column: str
    total: float

    def __post_init__(self) -> None:
        """Validates the record.

        A blank `column` or a `total` that is not finite raises `ValueError`
        (from `qualification.Field.require` and `qualification.Field.finite`).
        """
        qualification.Field(name="column").require(self.column)
        qualification.Field(name="total").finite(self.total)

    def encode(self) -> dict[str, Any]:
        """Serializes the record.

        Returns:
            A JSON-ready dict of the record's fields.
        """
        return dataclasses.asdict(self)

    @classmethod
    def decode(cls, record: Mapping[str, Any]) -> Self:
        """Rebuilds the record from a dict.

        Keys other than the fields, and missing fields, are rejected with
        the `ValueError` of `qualification.Stored.require`.

        Args:
            record: Field names to values, as produced by `encode`.

        Returns:
            The rebuilt record.
        """
        return cls(**qualification.Stored(kind=cls).require(record))


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Totals:
    """What the source system says one extracted view must contain.

    Attributes:
        view: Name of a view (or nest) of the ingest plan.
        rows: Row count in the source, or None.
        sums: Column totals in the source.
        column: Column whose values are checksummed.
        checksum: SHA-256 of the sorted values of that column as text, joined
            by newlines (`scmle.assurance.ingest.declared.Check.sha`).
    """

    current: ClassVar[int] = 2

    view: str
    rows: int | None = None
    sums: tuple[Total, ...] = ()
    column: str | None = None
    checksum: str | None = None

    def __post_init__(self) -> None:
        """Validates the record.

        Raises:
            ValueError: If `view` is blank, `sums` is not a tuple, `rows` is
                set but not a non-negative integer, only one of `checksum`
                and `column` is set, `checksum` is not 64
                lower-case hex digits, or none of `rows`, `sums` and
                `checksum` is declared.
        """
        qualification.Field(name="view").require(self.view)
        qualification.Field(name="sums").tupled(self.sums)
        if self.rows is not None:
            qualification.Field(name="rows").count(self.rows)
        if (self.column is None) != (self.checksum is None):
            raise errors.InputError("checksum and column go together")
        if self.checksum is not None and not HEX64.match(self.checksum):
            raise errors.InputError("checksum must be 64 lower-case hex digits")
        if self.rows is None and not self.sums and self.checksum is None:
            raise errors.InputError(
                f"nothing is declared for view {self.view!r}"
            )

    def encode(self) -> dict[str, Any]:
        """Serializes the record.

        Returns:
            A JSON-ready dict with `view`, `rows`, `sums` (a list of dicts),
            `column` and `checksum`.
        """
        return {
            "view": self.view,
            "rows": self.rows,
            "sums": [s.encode() for s in self.sums],
            "column": self.column,
            "checksum": self.checksum,
        }

    @classmethod
    def decode(cls, record: Mapping[str, Any]) -> Self:
        """Rebuilds the record from a dict.

        Keys other than the fields, and missing fields, are rejected with
        the `ValueError` of `qualification.Stored.require`.

        Args:
            record: Field names to values, as produced by `encode`.

        Returns:
            The rebuilt record.
        """
        record = qualification.Stored(kind=cls).require(record)
        return cls(
            view=record["view"],
            rows=record["rows"],
            sums=tuple(Total.decode(s) for s in record["sums"]),
            column=record["column"],
            checksum=record["checksum"],
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Expectation:
    """Totals the extract must reproduce, or the run stops (format 8).

    Attributes:
        tables: One record per view; the relative gap allowed in a sum is the
            ingest block's `reconciliation`, counts and checksums are exact.
    """

    current: ClassVar[int] = 2

    tables: tuple[Totals, ...]

    def __post_init__(self) -> None:
        """Validates the block.

        Raises:
            ValueError: If `tables` is not a tuple or is empty, or two
                records name the same view.
        """
        qualification.Field(name="tables").tupled(self.tables)
        if not self.tables:
            raise errors.InputError(
                "a reconcile block needs at least one table"
            )
        names = [t.view for t in self.tables]
        if len(set(names)) != len(names):
            raise errors.InputError("duplicate view in the reconcile block")

    def encode(self) -> dict[str, Any]:
        """Serializes the block.

        Returns:
            A JSON-ready dict with `tables` as a list of dicts.
        """
        return {"tables": [t.encode() for t in self.tables]}

    @classmethod
    def decode(cls, record: Mapping[str, Any]) -> Self:
        """Rebuilds the block from a dict.

        Keys other than the fields, and missing fields, are rejected with
        the `ValueError` of `qualification.Stored.require`.

        Args:
            record: Field names to values, as produced by `encode`.

        Returns:
            The rebuilt block.
        """
        record = qualification.Stored(kind=cls).require(record)
        return cls(tables=tuple(Totals.decode(t) for t in record["tables"]))


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Tolerances:
    """Tolerances of key and foreign-key inference.

    Attributes:
        key: Largest `g3` accepted as a key (`eps_key`).
        null: Largest null rate accepted in a key (`eps_null`).
        link: Largest share of child values without a parent for a link
            (`eps_fk`).
    """

    current: ClassVar[int] = 1

    key: float = 0.0
    null: float = 0.0
    link: float = 0.0

    def __post_init__(self) -> None:
        """Validates the tolerances.

        A value that is not a finite non-negative number raises
        `InputError` (from `nonnegative`).
        """
        for name in ("key", "null", "link"):
            self.nonnegative(getattr(self, name), name)

    @staticmethod
    def nonnegative(value: Any, name: str) -> float:
        """Checks that a number is finite and not negative.

        Args:
            value: The candidate number.
            name: Name used in the error message.

        Returns:
            `value` as a float.

        Raises:
            InputError: If `value` is not a finite int or float (a bool is
                rejected) or is negative.
        """
        number = qualification.Field(name=name).finite(value)
        if number < 0:
            logger.debug("field %s is negative", name)
            raise errors.InputError(f"{name} must not be negative")
        return number


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Ingestion:
    """Budget, windows and tolerances of an ingestion.

    Attributes:
        queries: Source queries allowed, or None for no limit.
        scanned: Rows the source may be estimated to scan, or None.
        seconds: Wall time allowed, in seconds, or None.
        features: `B_feat`, the cap on synthesized features.
        windows: Declared windows in days.
        lag: Days between the cutoff and the prediction moment.
        reconciliation: Serves two purposes (`delta_rec`): the relative gap
            a declared sum may have in the extract reconciliation, and the
            recording delay in days that applies to a view's time rule when
            the rule states none.
        tolerances: Tolerances of key and foreign-key inference.
        strict: Drop features whose weakest source is `unverified`.
        entity: Entity resolution on the run table whose groups become the
            split's group column (format 8), or None.
        reconcile: Source totals the extracted views must reproduce
            (format 8), or None.
    """

    current: ClassVar[int] = 2

    queries: int | None = None
    scanned: int | None = None
    seconds: float | None = None
    features: int = DEFAULT_FEATURE_BUDGET
    windows: tuple[float, ...] = DEFAULT_WINDOWS
    lag: float = 0.0
    reconciliation: float = 0.0
    tolerances: Tolerances = dataclasses.field(default_factory=Tolerances)
    strict: bool = False
    entity: Entity | None = None
    reconcile: Expectation | None = None

    def __post_init__(self) -> None:
        """Validates the block.

        Raises:
            ValueError: If `queries` or `scanned` is set but is not a
                non-negative integer, `seconds`, `lag` or `reconciliation`
                is not a finite non-negative number (`seconds` only when
                set), `features` is not an integer of at least 1, or
                `windows` is not a tuple, is empty, has a repeat, or holds a
                value that is not finite and positive.
        """
        for name in ("queries", "scanned"):
            value = getattr(self, name)
            if value is not None:
                qualification.Field(name=name).count(value)
        if self.seconds is not None:
            Tolerances.nonnegative(self.seconds, "seconds")
        qualification.Field(name="features").count(self.features, minimum=1)
        qualification.Field(name="windows").tupled(self.windows)
        if not self.windows or len(set(self.windows)) != len(self.windows):
            raise errors.InputError("windows must be non-empty and distinct")
        for window in self.windows:
            if qualification.Field(name="window").finite(window) <= 0:
                raise errors.InputError("windows must be positive")
        for name in ("lag", "reconciliation"):
            Tolerances.nonnegative(getattr(self, name), name)

    def encode(self) -> dict[str, Any]:
        """Serializes the block.

        Returns:
            A JSON-ready dict of the fields, with `windows` as a list and
            `tolerances` as a nested dict. `entity` and `reconcile` are
            included, as nested dicts, only when set.
        """
        record = dataclasses.asdict(self)
        record["windows"] = list(self.windows)
        del record["entity"], record["reconcile"]
        if self.entity is not None:
            record["entity"] = self.entity.encode()
        if self.reconcile is not None:
            record["reconcile"] = self.reconcile.encode()
        return record

    @classmethod
    def decode(cls, record: Mapping[str, Any]) -> Self:
        """Rebuilds the block from a dict.

        `entity` and `reconcile` may be absent and then default to None.
        Other missing fields, and keys that are not fields, are rejected
        with the `ValueError` of `qualification.Stored.require`.

        Args:
            record: Field names to values, as produced by `encode`.

        Returns:
            The rebuilt block.
        """
        values: dict[str, Any] = qualification.Stored(kind=cls).require(
            {
                "entity": None,
                "reconcile": None,
                **records.Version(cls.current, cls.__name__).load(record),
            }
        )
        values["windows"] = tuple(values["windows"])
        values["tolerances"] = Tolerances(
            **qualification.Stored(kind=Tolerances).require(
                values["tolerances"]
            )
        )
        block = values["entity"]
        values["entity"] = None if block is None else Entity.decode(block)
        totals = values["reconcile"]
        values["reconcile"] = (
            None if totals is None else Expectation.decode(totals)
        )
        return cls(**values)
