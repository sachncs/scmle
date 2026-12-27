"""Declared tables, their times, and the links that relate them.

A `Table` names its key and how it is timed: the event time (when the fact
happened) and the recorded time (when the system knew it). A row is known at
its recorded time; without one, or where the recorded cell is empty, at its
event time plus the declared recording `delay`. A table with no event time
is declared static: every row is visible at every cutoff, which is a
statement about the table that nothing here can check.

A `Link` relates the target rows to a table. `many_to_one` joins each
target row to the one row (the latest version visible at its cutoff) its
key names; `one_to_many` gathers every visible row its key names, for
aggregates. `Schema.check` holds the data to the declared cardinality: a
`many_to_one` table may hold several versions of a key, but never two rows
with the same key, event time and recorded time, which no as-of rule could
order.
"""

from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
import logging
import math
from typing import Any
from typing import ClassVar

import pandas

from scmle.contracts import errors

logger = logging.getLogger(__name__)

ONE = "many_to_one"
MANY = "one_to_many"
CARDINALITIES = (ONE, MANY)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Table:
    """A table and how its rows are timed.

    Attributes:
        name: The table's name in its store.
        event: Event time column, or None for a static table.
        known: Recorded time column, or None.
        delay: Declared largest recording delay in days, added to the event
            time where no recorded time is given.
    """

    name: str
    event: str | None = None
    known: str | None = None
    delay: float = 0.0

    def __post_init__(self) -> None:
        """Validates the timing.

        Raises:
            ConfigError: If the name is empty, a recorded time is given
                without an event time, or the delay is negative or not
                finite.
        """
        if not self.name:
            raise errors.ConfigError("a table needs a name")
        if self.known is not None and self.event is None:
            raise errors.ConfigError(
                f"table {self.name!r} names a recorded time without an "
                "event time"
            )
        if not math.isfinite(self.delay) or self.delay < 0:
            raise errors.ConfigError(
                f"table {self.name!r} has delay {self.delay}; it must be "
                "finite and non-negative"
            )

    def columns(self) -> tuple[str, ...]:
        """The time columns the table must hold.

        Returns:
            The event and recorded time columns that are declared.
        """
        return tuple(c for c in (self.event, self.known) if c is not None)

    def duplicates(self, frame: pandas.DataFrame, key: str) -> int:
        """Rows a `many_to_one` join could not tell apart.

        Args:
            frame: The table's rows.
            key: The link's key column.

        Returns:
            Rows beyond the first sharing a key, event time and recorded time
            (a key alone, for a static table); rows with no key are ignored.
        """
        columns = [key, *self.columns()]
        keyed = frame.loc[frame[key].notna(), columns]
        return int(keyed.duplicated(keep="first").sum())


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Link:
    """How the target rows reach a table.

    Each subclass is one cardinality and registers itself under it;
    `declare` builds the link of a named cardinality.

    Attributes:
        table: The related table's name.
        key: Column of the related table.
        target: Column of the target rows (or of an earlier
            `many_to_one` join) whose value `key` matches.
        name: The link's name, which prefixes its columns; the table's name
            when empty.
        cardinality: `many_to_one` or `one_to_many`, the subclass's `kind`.
        kind: The cardinality a subclass stands for.
        joins: Whether the link adds the related row's columns to each
            target row.
        gathers: Whether the link gathers rows for aggregates.
        members: Every link class, by cardinality.
    """

    table: str
    key: str
    target: str
    name: str = ""
    cardinality: str = dataclasses.field(default="", init=False)
    kind: ClassVar[str] = ""
    joins: ClassVar[bool] = False
    gathers: ClassVar[bool] = False
    members: ClassVar[dict[str, type["Link"]]] = {}

    def __init_subclass__(cls, **kwargs: object) -> None:
        """Registers a cardinality's link class.

        Args:
            **kwargs: Passed on to `object.__init_subclass__`.
        """
        super().__init_subclass__(**kwargs)
        Link.members[cls.kind] = cls

    def __post_init__(self) -> None:
        """Sets the cardinality and defaults the name to the table's.

        Raises:
            ConfigError: If the class stands for no cardinality, as the
                base `Link` does; `declare` picks the class.
        """
        if self.kind not in CARDINALITIES:
            logger.debug("refused a link of no cardinality to %r", self.table)
            raise errors.ConfigError(
                f"link to {self.table!r} has no cardinality; build it with "
                "Link.declare"
            )
        object.__setattr__(self, "cardinality", self.kind)
        if not self.name:
            object.__setattr__(self, "name", self.table)

    @classmethod
    def declare(
        cls,
        *,
        table: str,
        key: str,
        target: str,
        cardinality: str = MANY,
        name: str = "",
    ) -> "Link":
        """Builds the link of a declared cardinality.

        Args:
            table: The related table's name.
            key: Column of the related table.
            target: Column of the target rows whose value `key` matches.
            cardinality: `many_to_one` or `one_to_many`.
            name: The link's name; the table's name when empty.

        Returns:
            A `Lookup` for `many_to_one` and a `Gather` for `one_to_many`.

        Raises:
            ConfigError: If the cardinality is not one of `CARDINALITIES`.
        """
        if cardinality not in cls.members:
            logger.debug("refused the cardinality %r", cardinality)
            raise errors.ConfigError(
                f"link to {table!r} has cardinality "
                f"{cardinality!r}; use one of {CARDINALITIES}"
            )
        return cls.members[cardinality](
            table=table, key=key, target=target, name=name
        )

    def hold(
        self,
        table: Table,
        frame: pandas.DataFrame,
    ) -> None:  # handled: a one_to_many link places no limit on its rows
        """Holds the related rows to the link's cardinality.

        Args:
            table: The related table's declaration.
            frame: The related table's rows.
        """


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Lookup(Link):
    """A `many_to_one` link: each target row joins the one row its key names.

    The joined row is the latest version visible at the target row's
    cutoff.
    """

    kind: ClassVar[str] = ONE
    joins: ClassVar[bool] = True

    def hold(self, table: Table, frame: pandas.DataFrame) -> None:
        """Refuses rows no as-of rule could order.

        Args:
            table: The related table's declaration.
            frame: The related table's rows.

        Raises:
            SchemaError: If rows share a key, event time and recorded time.
        """
        twice = table.duplicates(frame, self.key)
        if twice:
            needed = [self.key, *table.columns()]
            logger.debug("link %r repeats %d rows", self.name, twice)
            raise errors.SchemaError(
                f"link {self.name!r} is declared many_to_one but "
                f"{self.table!r} holds {twice} rows that repeat a "
                f"({', '.join(needed)}) value"
            )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Gather(Link):
    """A `one_to_many` link: each target row gathers every visible row."""

    kind: ClassVar[str] = MANY
    gathers: ClassVar[bool] = True


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Schema:
    """The declared tables and links.

    Attributes:
        tables: Every table a link names.
        links: The links, applied in order; a link's target may be a column
            an earlier `many_to_one` link added.
    """

    tables: tuple[Table, ...]
    links: tuple[Link, ...]

    def __post_init__(self) -> None:
        """Validates the names.

        Raises:
            ConfigError: If two tables or two links share a name, or a link
                names an undeclared table.
        """
        for kind, names in (
            ("table", [t.name for t in self.tables]),
            ("link", [link.name for link in self.links]),
        ):
            twice = sorted({n for n in names if names.count(n) > 1})
            if twice:
                raise errors.ConfigError(f"{kind} names repeat: {twice}")
        declared = {t.name for t in self.tables}
        absent = sorted({link.table for link in self.links} - declared)
        if absent:
            raise errors.ConfigError(f"links name undeclared tables {absent}")

    def table(self, name: str) -> Table:
        """The declaration of a table.

        Args:
            name: The table's name.

        Returns:
            Its declaration.

        Raises:
            ConfigError: If no table has that name.
        """
        for table in self.tables:
            if table.name == name:
                return table
        raise errors.ConfigError(f"no table {name!r} is declared")

    def link(self, name: str) -> Link:
        """A link by name.

        Args:
            name: The link's name.

        Returns:
            The link.

        Raises:
            ConfigError: If no link has that name.
        """
        for link in self.links:
            if link.name == name:
                return link
        raise errors.ConfigError(f"no link {name!r} is declared")

    def check(self, frames: Mapping[str, pandas.DataFrame]) -> None:
        """Holds the tables to their declarations.

        Args:
            frames: Each declared table by name.

        Raises:
            ConfigError: If a declared table is missing.
            SchemaError: If a table lacks a declared column, or a
                `many_to_one` table holds rows its key, event time and
                recorded time do not tell apart.
        """
        for link in self.links:
            table = self.table(link.table)
            if link.table not in frames:
                raise errors.ConfigError(f"table {link.table!r} was not read")
            frame = frames[link.table]
            needed = [link.key, *table.columns()]
            absent = [c for c in needed if c not in frame.columns]
            if absent:
                raise errors.SchemaError(
                    f"table {link.table!r} lacks declared columns {absent}"
                )
            link.hold(table, frame)

    @staticmethod
    def text(value: Any, what: str) -> str:
        """A required non-empty string of a schema document.

        Args:
            value: The entry.
            what: What it is, for the message.

        Returns:
            `value`.

        Raises:
            ConfigError: If `value` is not a non-empty string.
        """
        if not isinstance(value, str) or not value:
            raise errors.ConfigError(
                f"schema {what} must be a non-empty string"
            )
        return value

    @classmethod
    def optional(cls, value: Any, what: str) -> str | None:
        """An optional non-empty string of a schema document.

        Args:
            value: The entry, or None when absent.
            what: What it is, for the message.

        Returns:
            `value`, or None.

        Raises:
            ConfigError: If `value` is neither None nor a non-empty string.
        """
        return None if value is None else cls.text(value, what)

    @classmethod
    def parse(cls, document: Mapping[str, Any]) -> "Schema":
        """Builds a schema from its JSON form.

            {"tables": [{"name": "orders", "event": "created",
                         "known": "recorded", "delay": 0.0}],
             "links": [{"table": "orders", "key": "customer_id",
                        "target": "customer_id",
                        "cardinality": "one_to_many", "name": "orders"}]}

        Args:
            document: The mapping.

        Returns:
            The schema.

        Raises:
            ConfigError: If an entry is missing or of the wrong type.
        """
        tables: Sequence[Any] = document.get("tables", [])
        links: Sequence[Any] = document.get("links", [])
        if not isinstance(tables, list) or not isinstance(links, list):
            raise errors.ConfigError("schema tables and links must be lists")
        if not all(isinstance(e, dict) for e in [*tables, *links]):
            raise errors.ConfigError("schema entries must be objects")
        delays = [e.get("delay", 0.0) for e in tables]
        if not all(isinstance(d, int | float) for d in delays):
            raise errors.ConfigError("schema table delay must be a number")
        logger.debug(
            "parsing a schema of %d tables and %d links",
            len(tables),
            len(links),
        )
        return cls(
            tables=tuple(
                Table(
                    name=cls.text(e.get("name"), "table name"),
                    event=cls.optional(e.get("event"), "table event"),
                    known=cls.optional(e.get("known"), "table known"),
                    delay=float(delay),
                )
                for e, delay in zip(tables, delays, strict=True)
            ),
            links=tuple(
                Link.declare(
                    table=cls.text(e.get("table"), "link table"),
                    key=cls.text(e.get("key"), "link key"),
                    target=cls.text(e.get("target"), "link target"),
                    cardinality=cls.text(
                        e.get("cardinality", MANY), "link cardinality"
                    ),
                    name=cls.optional(e.get("name"), "link name") or "",
                )
                for e in links
            ),
        )
