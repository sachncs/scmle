"""Join discovery by exact inclusion dependencies.

A candidate link is a child column set `A`, a parent key `B` (an approximate
key from `grain`), compatible value kinds, and containment
`|A ∩ B| / |A|` over distinct non-null values, measured by an anti-join count
in the source. Containment alone is weak evidence: surrogate keys `1..N` of
unrelated tables include each other by chance. So a link is accepted
automatically only when (a) a foreign key is declared, or (b) containment is
exact and the names corroborate it and no other parent competes. Every other
link that clears the containment floor stays `candidate` and is asked, not
joined. Links where neither side is a key are `overlap`: reported, never
joined.
"""

import abc
from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
import logging
from typing import Any
from typing import ClassVar
from typing import Self

from scmle.assurance.ingest import grain
from scmle.assurance.ingest import profile
from scmle.contracts import errors
from scmle.contracts import records

logger = logging.getLogger(__name__)

ACCEPTED = "accepted"
CANDIDATE = "candidate"
MANY_TO_MANY = "many_to_many"
VIOLATED = "declared_violated"
ONE_TO_ONE = "one_to_one"
MANY_TO_ONE = "many_to_one"
MIN_COMPETING_LINKS = 2


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Reference:
    """A foreign key the schema declares.

    Attributes:
        child: Child table.
        child_columns: Child columns.
        parent: Parent table.
        parent_columns: Parent columns, same length.
    """

    child: str
    child_columns: tuple[str, ...]
    parent: str
    parent_columns: tuple[str, ...]

    def __post_init__(self) -> None:
        """Checks the column lists pair up.

        Raises:
            ValueError: If the child columns are empty or differ in length
                from the parent columns.
        """
        if not self.child_columns or len(self.child_columns) != len(
            self.parent_columns
        ):
            logger.debug("refused declared key columns that do not pair up")
            raise errors.InputError("declared key columns must pair up")

    @classmethod
    def decode(cls, items: Sequence[Mapping[str, Any]]) -> tuple[Self, ...]:
        """Builds declared keys from `[{child, child_columns, parent, ...}]`.

        Args:
            items: Mappings with `child`, `child_columns`, `parent` and
                `parent_columns`.

        Returns:
            One declared key per mapping, in order.

        Raises:
            KeyError: If a mapping lacks one of the four entries.
        """
        return tuple(
            cls(
                child=str(i["child"]),
                child_columns=tuple(i["child_columns"]),
                parent=str(i["parent"]),
                parent_columns=tuple(i["parent_columns"]),
            )
            for i in items
        )

    @property
    def pair(self) -> tuple[str, tuple[str, ...], str, tuple[str, ...]]:
        """The child table, child columns, parent table and parent columns."""
        return (
            self.child,
            self.child_columns,
            self.parent,
            self.parent_columns,
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Link:
    """A measured link and the decision taken on it.

    Attributes:
        child: Child table.
        child_columns: Child columns `A`.
        parent: Parent table.
        parent_columns: Parent columns `B`.
        containment: Share of distinct child values found in the parent.
        distinct: Distinct non-null values of `A`.
        cardinality: `many_to_one`, `one_to_one` or `overlap`.
        declared: Whether a schema declared it.
        named: Whether the names corroborate it.
        score: Ranking aid, never a probability.
        decision: `accepted`, `candidate`, `overlap`, `declared_violated`.
        why: One sentence on the decision.
        current: The one schema version the kind reads and writes.
        spelling: Field names to the stored keys.
    """

    current: ClassVar[int] = 2

    spelling: ClassVar[records.Spelling] = records.Spelling(
        groups={
            "columns": {"child_columns": "child", "parent_columns": "parent"}
        }
    )

    child: str
    child_columns: tuple[str, ...]
    parent: str
    parent_columns: tuple[str, ...]
    containment: float
    distinct: int
    cardinality: str
    declared: bool
    named: bool
    score: float
    decision: str
    why: str

    @property
    def joinable(self) -> bool:
        """Whether synthesis may traverse the link (it was accepted)."""
        return self.decision == ACCEPTED

    def encode(self) -> dict[str, Any]:
        """Serializes the link.

        Returns:
            A JSON-ready mapping of the fields plus `joinable`.
        """
        layout = {
            **dataclasses.asdict(self),
            "child_columns": list(self.child_columns),
            "parent_columns": list(self.parent_columns),
            "joinable": self.joinable,
        }
        return self.spelling.write(layout)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Step(abc.ABC):
    """One hop of a path along a link; each direction is a subclass.

    Attributes:
        link: The link the hop follows.
        direction: `up` (child to parent) or `down` (parent to children).
    """

    link: Link
    direction: str = dataclasses.field(default="", init=False)

    @property
    @abc.abstractmethod
    def source(self) -> str:
        """The name of the table the hop starts from."""

    @property
    @abc.abstractmethod
    def target(self) -> str:
        """The name of the table the hop reaches."""


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Up(Step):
    """A hop from child to parent (many-to-one).

    Attributes:
        direction: `up`.
    """

    direction: str = dataclasses.field(default="up", init=False)

    @property
    def source(self) -> str:
        """The child table."""
        return self.link.child

    @property
    def target(self) -> str:
        """The parent table."""
        return self.link.parent


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Down(Step):
    """A hop from parent to children (one-to-many, aggregated).

    Attributes:
        direction: `down`.
    """

    direction: str = dataclasses.field(default="down", init=False)

    @property
    def source(self) -> str:
        """The parent table."""
        return self.link.parent

    @property
    def target(self) -> str:
        """The child table."""
        return self.link.child


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Joins:
    """Measured links, as `join_graph.json`.

    Attributes:
        links: Every measured link, best score first.
        partial: True when the budget stopped the search early.
    """

    links: tuple[Link, ...]
    partial: bool = False

    def accepted(self) -> tuple[Link, ...]:
        """Selects the links synthesis may traverse.

        Returns:
            The accepted links, in graph order.
        """
        return tuple(link for link in self.links if link.joinable)

    def questions(self) -> list[str]:
        """Lists the links a person must settle.

        Returns:
            One sentence per `candidate` or `declared_violated` link.
        """
        return [
            f"{item.child}{list(item.child_columns)} -> "
            f"{item.parent}{list(item.parent_columns)}: {item.why}"
            for item in self.links
            if item.decision in (CANDIDATE, VIOLATED)
        ]

    def encode(self) -> dict[str, Any]:
        """Serializes the graph, for `join_graph.json`.

        Returns:
            A JSON-ready mapping with `partial`, the links and the
            questions.
        """
        return {
            "partial": self.partial,
            "links": [link.encode() for link in self.links],
            "questions": self.questions(),
        }

    def arbitrate(self) -> list[Link]:
        """Demotes automatic accepts that compete for one child column.

        If several parents are accepted for the same child columns without a
        declaration, only a single parent whose table name the child column
        mentions keeps the acceptance; otherwise all become candidates.

        Returns:
            The links with competing accepts demoted to `candidate`, sorted by
            descending score, then child and parent name.
        """
        links = self.links
        groups: dict[tuple[str, tuple[str, ...]], list[Link]] = {}
        for link in links:
            if link.joinable and not link.declared:
                groups.setdefault((link.child, link.child_columns), []).append(
                    link
                )
        demote: set[Link] = set()
        for group in groups.values():
            if len(group) < MIN_COMPETING_LINKS:
                continue
            named = [
                item
                for item in group
                if set(grain.Unit.tokenize(item.parent))
                <= set(grain.Unit.tokenize(item.child_columns[0]))
            ]
            keep = named[0] if len(named) == 1 else None
            demote.update(item for item in group if item is not keep)
        out = [
            dataclasses.replace(
                link,
                decision=CANDIDATE,
                why="several parents fit; ambiguous, asked not joined",
            )
            if link in demote
            else link
            for link in links
        ]
        return sorted(
            out, key=lambda item: (-item.score, item.child, item.parent)
        )

    def paths(self, target: str, depth: int = 2) -> list[tuple[Step, ...]]:
        """Paths from the target table of at most `depth` accepted hops.

        Hops go up (child to parent, many-to-one) or down (parent to
        children, one-to-many, to be aggregated through the as-of view). A
        path never revisits a table. Many-to-many links are not in
        `accepted()`.

        Args:
            target: Table the paths start from.
            depth: Largest number of hops.

        Returns:
            Every path of one to `depth` hops, each a tuple of steps; empty if
            `depth` is below 1.
        """
        found: list[tuple[Step, ...]] = []
        if depth >= 1:
            self.extend((), target, frozenset({target}), depth, found)
        return found

    def extend(
        self,
        prefix: tuple[Step, ...],
        here: str,
        seen: frozenset[str],
        depth: int,
        found: list[tuple[Step, ...]],
    ) -> None:
        """Appends every path that extends a prefix by accepted hops.

        Args:
            prefix: The hops taken so far.
            here: Table the prefix ends at.
            seen: Tables the prefix has visited.
            depth: Largest number of hops.
            found: The paths found; extended in place.
        """
        if len(prefix) >= depth:
            return
        for link in self.accepted():
            options: list[Step] = []
            if link.child == here and link.parent not in seen:
                options.append(Up(link=link))
            if link.parent == here and link.child not in seen:
                options.append(Down(link=link))
            for step in options:
                path = (*prefix, step)
                found.append(path)
                self.extend(
                    path, step.target, seen | {step.target}, depth, found
                )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Probe:
    """Queries that measure a candidate link in the source.

    Attributes:
        source: Read-only source.
        catalog: Profiles of the tables.
    """

    source: profile.Sql
    catalog: profile.Catalog

    def contained(
        self,
        child: str,
        child_columns: Sequence[str],
        parent: str,
        parent_columns: Sequence[str],
    ) -> int:
        """Counts distinct child values with no parent match (an anti-join).

        Args:
            child: Child table.
            child_columns: Child columns; rows with a null in any are ignored.
            parent: Parent table.
            parent_columns: Parent columns, paired with the child columns.

        Returns:
            The number of distinct non-null child combinations that no parent
            row matches; 0 if the budget refused the query.
        """
        quote = profile.Sql.quote
        present = " AND ".join(
            f"c.{quote(c)} IS NOT NULL" for c in child_columns
        )
        same = " AND ".join(
            f"p.{quote(b)} = c.{quote(a)}"
            for a, b in zip(child_columns, parent_columns, strict=True)
        )
        names = ", ".join(f"c.{quote(c)}" for c in child_columns)
        sql = profile.Sql.statement(
            "SELECT COUNT(*) FROM (SELECT DISTINCT {n} FROM {c} c "
            "WHERE {w}) c WHERE NOT EXISTS "
            "(SELECT 1 FROM {p} p WHERE {s})",
            n=names,
            c=quote(child),
            w=present,
            p=quote(parent),
            s=same,
        )
        return int(self.source.scalar(sql) or 0)

    def count(self, table: str, columns: Sequence[str]) -> int:
        """Counts the distinct non-null combinations of a column set.

        Args:
            table: Table name.
            columns: The column set.

        Returns:
            The count; 0 if the budget refused the query.
        """
        present = " AND ".join(
            f"{profile.Sql.quote(c)} IS NOT NULL" for c in columns
        )
        return int(
            self.source.scalar(
                profile.Sql.statement(
                    "SELECT COUNT(*) FROM (SELECT DISTINCT {n} FROM {t} "
                    "WHERE {w})",
                    n=profile.Sql.quoting(columns),
                    t=profile.Sql.quote(table),
                    w=present,
                )
            )
            or 0
        )

    def match(
        self,
        child: str,
        child_columns: Sequence[str],
        parent: str,
        parent_columns: Sequence[str],
    ) -> bool:
        """Checks that paired columns hold the same kind of value.

        Args:
            child: Child table.
            child_columns: Child columns.
            parent: Parent table.
            parent_columns: Parent columns, paired with the child columns.

        Returns:
            True if every pair has equal kinds and none is `empty` or `other`.
        """
        for a, b in zip(child_columns, parent_columns, strict=True):
            left = self.catalog.table(child).column(a).kind
            right = self.catalog.table(parent).column(b).kind
            if left != right or left in ("empty", "other"):
                return False
        return True


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Discovery(Probe):
    """The search for links between the profiled tables.

    Attributes:
        scans: Key scan of each table (`grain.Scan.search`).
        tolerance: Largest share of child values allowed to lack a parent
            for a link to remain a candidate (`eps_fk`). Automatic
            acceptance needs 0.
    """

    scans: Mapping[str, grain.Scan]
    tolerance: float = 0.0

    def keyed(self, table: str, columns: tuple[str, ...]) -> bool:
        """Whether a column set is a key the scan of a table found.

        Args:
            table: Table name.
            columns: The column set.

        Returns:
            True if the set is one of the table's keys.
        """
        return columns in {k.columns for k in self.scans[table].keys}

    def couple(self) -> list[tuple[str, tuple[str, ...], str, tuple[str, ...]]]:
        """Pairs every column with every single-column key of another table.

        Returns:
            Tuples of child table, child columns, parent table and parent key
            columns.
        """
        pairs: list[tuple[str, tuple[str, ...], str, tuple[str, ...]]] = []
        for child in self.catalog.tables:
            for parent in self.catalog.tables:
                if parent.name == child.name:
                    continue
                for key in self.scans[parent.name].keys:
                    if len(key.columns) == 1:
                        pairs.extend(
                            (
                                child.name,
                                (column.name,),
                                parent.name,
                                key.columns,
                            )
                            for column in child.columns
                        )
        return pairs

    def discover(
        self, declared: Sequence[Reference] = (), stage: str = "joins"
    ) -> Joins:
        """Measures candidate links and decides which may be joined.

        Args:
            declared: Foreign keys the schema declares.
            stage: Budget stage name.

        Returns:
            The graph; `partial` when the budget stopped the search at a
            child-table boundary.
        """
        known = dict.fromkeys(d.pair for d in declared)
        pairs = list(dict.fromkeys([*self.couple(), *known]))
        measured: list[Link] = []
        partial = False
        by_child: dict[str, list[tuple[Any, ...]]] = {}
        for pair in pairs:
            by_child.setdefault(pair[0], []).append(pair)
        meter = self.source.meter
        for name in [t.name for t in self.catalog.tables]:
            work = by_child.get(name, [])
            if not work:
                continue
            rows = self.catalog.table(name).rows
            total = sum(rows + self.catalog.table(p[2]).rows for p in work)
            if meter is not None and not meter.admit(
                stage, name, total, 2 * len(work)
            ):
                logger.info("budget stopped the join search at %s", name)
                partial = True
                break
            for child, a, parent, b in work:
                link = self.measure(
                    child, a, parent, b, (child, a, parent, b) in known
                )
                if link is not None:
                    measured.append(link)
        found = Joins(links=tuple(measured), partial=partial)
        return Joins(links=tuple(found.arbitrate()), partial=partial)

    def measure(
        self,
        child: str,
        a: tuple[str, ...],
        parent: str,
        b: tuple[str, ...],
        declared: bool,
    ) -> Link | None:
        """Measures one candidate pair.

        Args:
            child: Child table.
            a: Child columns.
            parent: Parent table.
            b: Parent columns.
            declared: Whether the schema declares this key.

        Returns:
            The measured link with its decision, or None when the pair is
            clearly not a link: kinds differ (undeclared), the child has no
            values, the parent columns are not a key, or an undeclared pair's
            containment is below `1 - eps_fk`.
        """
        if not declared and not self.match(child, a, parent, b):
            return None
        distinct = self.count(child, a)
        if distinct == 0:
            return None
        missing = self.contained(child, a, parent, b)
        containment = 1.0 - missing / distinct
        support = grain.Unit.corroborated(a, parent, b)
        if not self.keyed(parent, b):
            return None
        floor = 1.0 - self.tolerance
        if not declared and containment < floor:
            return None
        if declared:
            ok = containment >= floor
            decision = ACCEPTED if ok else VIOLATED
            why = (
                "declared foreign key"
                if ok
                else f"declared key but containment is {containment:.4f}"
            )
        elif missing == 0 and support:
            decision, why = ACCEPTED, "exact containment and names agree"
        elif missing == 0:
            decision, why = CANDIDATE, "exact containment but no name support"
        else:
            decision = CANDIDATE
            why = f"containment {containment:.4f} below exact"
        return Link(
            child=child,
            child_columns=a,
            parent=parent,
            parent_columns=b,
            containment=containment,
            distinct=distinct,
            cardinality=ONE_TO_ONE if self.keyed(child, a) else MANY_TO_ONE,
            declared=declared,
            named=support,
            score=containment
            + (0.5 if support else 0.0)
            + (1.0 if declared else 0),
            decision=decision,
            why=why,
        )

    def overlap(self) -> list[Link]:
        """Finds same-named non-key column pairs that overlap.

        The pairs are reported, never joined.

        Each column pair is charged to the budget (the rows of both tables
        and two queries) under the stage `overlap` before it is measured.
        When the budget cannot cover the next pair the search stops at that
        pair, the boundary is on the meter, and the pairs found so far are
        returned.

        Returns:
            One `overlap` link per overlapping pair, where neither column
            is a key and the kinds match.
        """
        found: list[Link] = []
        meter = self.source.meter
        tables = self.catalog.tables
        for left, right in ((x, y) for x in tables for y in tables):
            if left.name >= right.name:
                continue
            for column in left.columns:
                if column.name not in {c.name for c in right.columns}:
                    continue
                a = (column.name,)
                keyed = self.keyed(left.name, a) or self.keyed(right.name, a)
                if keyed or not self.match(left.name, a, right.name, a):
                    continue
                if meter is not None and not meter.admit(
                    "many_to_many",
                    f"{left.name}.{column.name}~{right.name}.{column.name}",
                    left.rows + right.rows,
                    2,
                ):
                    logger.info("budget stopped the overlap search")
                    return found
                distinct = self.count(left.name, a)
                if not distinct:
                    continue
                missing = self.contained(left.name, a, right.name, a)
                containment = 1.0 - missing / distinct
                if containment >= 1.0 - self.tolerance:
                    found.append(
                        Link(
                            child=left.name,
                            child_columns=a,
                            parent=right.name,
                            parent_columns=a,
                            containment=containment,
                            distinct=distinct,
                            cardinality=MANY_TO_MANY,
                            declared=False,
                            named=True,
                            score=containment,
                            decision=MANY_TO_MANY,
                            why="neither side is a key; reported, never joined",
                        )
                    )
        return found
