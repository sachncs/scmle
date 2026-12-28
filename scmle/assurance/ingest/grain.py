"""Grain and key inference.

A level-wise search over column sets of size at most `L` (default 3) for
approximate keys, with the tolerance measure `g3(X)`: the smallest fraction of
rows to delete so that `X` is unique, `(N - D) / N` where `D` is the number of
distinct fully non-null combinations of `X`. Counts come from grouped
queries run in the source, so a key statement is exact for the snapshot read.

Limits, stated again in every report: a key found here is a key of this
snapshot, not a design decision; on a small table every high-cardinality
column looks like a key (`small_n`); ties between equally good keys are not
broken, they are listed as questions. The unit verdict compares the charter
unit with the table only through column names and uniqueness, and says
`unknown` when the names do not settle it.
"""

from collections.abc import Callable
from collections.abc import Sequence
import dataclasses
import functools
import itertools
import logging
import re
from typing import Any
from typing import ClassVar

from scmle.assurance.ingest import profile
from scmle.contracts import errors

logger = logging.getLogger(__name__)

LEVELS = 3
SMALL_N = 1000
MATCH = "match"
FINER = "finer"
COARSER = "coarser"
UNKNOWN = "unknown"
VERDICTS = (MATCH, FINER, COARSER, UNKNOWN)
ColumnSet = tuple[str, ...]


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Unit:
    """The charter's unit text, matched to columns through their names.

    Attributes:
        text: The unit text, such as `customer-month`.
        short: Longest word kept whole by `stem`.
        identifiers: Words that mark a column as an identifier.
        stops: Words of a unit text that name no grain.
        joiners: Words that join grain words.
        split: Pattern of the characters between words.
        camel: Position of a camel-case word boundary.
    """

    short: ClassVar[int] = 3
    identifiers: ClassVar[frozenset[str]] = frozenset(
        {"id", "key", "code", "no", "number", "uuid", "pk"}
    )
    stops: ClassVar[frozenset[str]] = frozenset(
        {
            "the",
            "a",
            "an",
            "of",
            "each",
            "one",
            "row",
            "level",
            "unit",
            "record",
        }
    )
    joiners: ClassVar[frozenset[str]] = frozenset(
        {"per", "by", "and", "x", "within"}
    )
    split: ClassVar[re.Pattern[str]] = re.compile(r"[^a-z0-9]+")
    camel: ClassVar[re.Pattern[str]] = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")

    text: str

    @classmethod
    def stem(cls, word: str) -> str:
        """Strips a plural `s`; nothing cleverer, so matching stays auditable.

        Args:
            word: A lower-case word.

        Returns:
            The word without a final `s`, unless it is three letters or fewer
            or ends in `ss`.
        """
        if (
            len(word) > cls.short
            and word.endswith("s")
            and not word.endswith("ss")
        ):
            return word[:-1]
        return word

    @classmethod
    def tokenize(cls, name: str) -> tuple[str, ...]:
        """Splits an identifier into lower-case stemmed words.

        Args:
            name: An identifier in snake or camel case.

        Returns:
            The stemmed words in order of appearance.
        """
        spaced = cls.camel.sub("_", name).lower()
        return tuple(cls.stem(w) for w in cls.split.split(spaced) if w)

    @classmethod
    def corroborated(
        cls,
        child: Sequence[str],
        parent: str,
        columns: Sequence[str],
    ) -> bool:
        """Whether column and table names corroborate a link.

        True when the child and parent column names are the same identifier,
        or the child column names the parent table (`customer_id` to
        `customers`). A bare `id` or a shared non-key name (`label`) never
        corroborates.

        Args:
            child: Child column names.
            parent: Parent table name.
            columns: Parent column names.

        Returns:
            True if the names corroborate the link.
        """
        if len(child) != 1:
            return list(child) == list(columns)
        words = cls.tokenize(child[0])
        identifying = bool(cls.identifiers & set(words))
        if (
            words == cls.tokenize(columns[0])
            and identifying
            and set(words) - cls.identifiers
        ):
            return True
        table = cls.tokenize(parent)
        named = bool(table) and all(t in words for t in table)
        return named and identifying

    def grains(self) -> tuple[str, ...]:
        """Extracts the grain words of the unit text.

        For example, `customer-month` gives two words. Stop words, joiners
        and numbers are dropped.

        Returns:
            The distinct stemmed words, in order of first appearance.
        """
        words = [w for w in self.split.split(self.text.lower()) if w]
        kept = [
            self.stem(w)
            for w in words
            if w not in self.stops and w not in self.joiners and not w.isdigit()
        ]
        return tuple(dict.fromkeys(kept))

    def align(self, table: profile.Census) -> tuple[ColumnSet, list[str]]:
        """Matches each unit word to one column of the table.

        A word with several matching columns prefers those with an identifier
        word in their name; a word that still has zero or several matches
        raises a question.

        Args:
            table: Profile of the table.

        Returns:
            The matched columns in table order and the open questions. When
            there are questions, or the unit has no grain words, the columns
            are empty.
        """
        questions = []
        chosen: list[str] = []
        components = self.grains()
        if not components:
            return (), ["the unit text has no grain words"]
        for word in components:
            hits = [
                c.name for c in table.columns if word in self.tokenize(c.name)
            ]
            if len(hits) > 1:
                ids = [
                    h for h in hits if self.identifiers & set(self.tokenize(h))
                ]
                hits = ids or hits
            if len(hits) != 1:
                kind = "no column" if not hits else f"columns {hits}"
                questions.append(f"which column is {word!r}? found {kind}")
                continue
            chosen.append(hits[0])
        if questions:
            return (), questions
        order = [c.name for c in table.columns]
        return tuple(sorted(set(chosen), key=order.index)), []


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Candidate:
    """An approximate key and its measures.

    Attributes:
        columns: Column names in table order.
        g3: Fraction of rows to delete for uniqueness, in [0, 1].
        nulls: Share of rows with a null in any column.
        distinct: Distinct non-null combinations.
        rows: Rows in the table.
        small: True when the table is small enough for accidental keys.
        current: The one schema version the kind reads and writes.
    """

    current: ClassVar[int] = 2

    columns: tuple[str, ...]
    g3: float
    nulls: float
    distinct: int
    rows: int
    small: bool

    def rank(self) -> tuple[Any, ...]:
        """Builds the sort key: fewer columns, lower g3, fewer nulls.

        Returns:
            A tuple of column count, g3, null rate and the columns.
        """
        return (len(self.columns), self.g3, self.nulls, self.columns)

    def encode(self) -> dict[str, Any]:
        """Serializes the candidate.

        Returns:
            A JSON-ready mapping of the fields, with columns as a list.
        """
        return {**dataclasses.asdict(self), "columns": list(self.columns)}


@dataclasses.dataclass(slots=True, kw_only=True)
class Scan:
    """Result of the lattice search over one table.

    Attributes:
        table: Table name.
        rows: Row count.
        keys: Minimal approximate keys, ranked.
        measured: g3 and null rate of every set that was queried or derived.
        done: Largest lattice level that finished.
        partial: True when the budget stopped the search.
        tolerance: Largest g3 accepted as a key (`eps_key`).
        null: Largest null rate accepted in a key.
        current: The one schema version the kind reads and writes.
    """

    current: ClassVar[int] = 2

    table: str
    rows: int
    keys: list[Candidate]
    measured: dict[tuple[str, ...], tuple[float, float]]
    done: int
    partial: bool
    tolerance: float
    null: float

    def ties(self) -> list[list[tuple[str, ...]]]:
        """Finds keys that tie, to be put to a person.

        Returns:
            Groups of two or more keys equal in size, g3 and null rate; each
            group is a list of column tuples.
        """
        groups: dict[tuple[Any, ...], list[tuple[str, ...]]] = {}
        for key in self.keys:
            groups.setdefault(key.rank()[:3], []).append(key.columns)
        return [g for g in groups.values() if len(g) > 1]

    def encode(self) -> dict[str, Any]:
        """Serializes the scan.

        Returns:
            A JSON-ready mapping with the keys, ties and search state.
        """
        return {
            "table": self.table,
            "rows": self.rows,
            "keys": [k.encode() for k in self.keys],
            "ties": [[list(c) for c in g] for g in self.ties()],
            "levels": self.done,
            "partial": self.partial,
            "tolerances": {"key": self.tolerance, "null": self.null},
        }

    def identifying(self, g3: float, nulls: float) -> bool:
        """Checks measures against the key tolerances of the scan.

        Args:
            g3: The g3 measure of a column set.
            nulls: The null rate of the column set.

        Returns:
            True if `g3` and `nulls` are within `tolerance` and `null`.
        """
        return g3 <= self.tolerance and nulls <= self.null


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Lattice:
    """The level-wise search over the column sets of one table.

    Attributes:
        table: Profile of the table (from `Census.survey`).
        source: Read-only source; None for a search of the profile alone,
            which may not query.
        tolerance: Largest `g3` accepted as a key (`eps_key`).
        null: Largest null rate accepted in a key (`eps_null`).
    """

    table: profile.Census
    source: profile.Sql | None = None
    tolerance: float = 0.0
    null: float = 0.0

    def search(self, size: int = LEVELS, stage: str = "grain") -> Scan:
        """Searches the lattice for minimal approximate keys.

        Args:
            size: Largest column set size, `L`.
            stage: Budget stage name.

        Returns:
            The scan. Level 1 needs no query (the profile has the counts);
            each later level is admitted to the budget as a whole before it
            runs, so a stop is always at a level boundary.

        Raises:
            InputError: If `tolerance` or `null` is outside [0, 1], or
                `size` is below 1.
        """
        source, table = self.source, self.table
        for name, value in (
            ("eps_key", self.tolerance),
            ("eps_null", self.null),
        ):
            if not 0.0 <= value <= 1.0:
                logger.debug(
                    "refused the key tolerance %s outside [0, 1]", name
                )
                raise errors.InputError(f"{name} must be in [0, 1]")
        if size < 1:
            logger.debug("refused a key search of size below 1")
            raise errors.InputError("max_size must be at least 1")
        scan = Scan(
            table=table.name,
            rows=table.rows,
            keys=[],
            measured={},
            done=0,
            partial=False,
            tolerance=self.tolerance,
            null=self.null,
        )
        usable = [
            c.name for c in table.columns if c.distinct > 1 and c.present > 0
        ]
        nonkey = self.sweep(usable, scan)
        scan.done = 1
        for level in range(2, size + 1):
            candidates, runnable = self.layer(usable, nonkey, level)
            budget = None if source is None else source.meter
            if (
                runnable
                and budget is not None
                and not budget.admit(
                    stage,
                    f"level {level}",
                    table.rows * 2 * len(runnable),
                    2 * len(runnable),
                )
            ):
                logger.info("budget stopped the key search of %s", table.name)
                scan.partial = True
                break
            nonkey = self.levels(candidates, runnable, scan)
            scan.done = level
            if not nonkey:
                break
        scan.keys.sort(key=Candidate.rank)
        return scan

    def measure(self, columns: Sequence[str]) -> tuple[float, float]:
        """Measures a column set of the table by two grouped queries.

        An unsafe name makes `profile.Sql.quote` raise `ValueError`, which
        propagates.

        Args:
            columns: The column set.

        Returns:
            The pair `(g3, null_rate)`; `(1.0, 0.0)` for an empty table.

        Raises:
            ScmleError: If the lattice has no source to query.
        """
        source = self.source
        if source is None:
            logger.error("a key measure was asked of a lattice with no source")
            raise errors.ScmleError("the lattice has no source to query")
        rows = self.table.rows
        names = profile.Sql.quoting(columns)
        present = " AND ".join(
            f"{profile.Sql.quote(c)} IS NOT NULL" for c in columns
        )
        absent = " OR ".join(f"{profile.Sql.quote(c)} IS NULL" for c in columns)
        quoted = profile.Sql.quote(self.table.name)
        distinct = source.scalar(
            profile.Sql.statement(
                "SELECT COUNT(*) FROM (SELECT DISTINCT {n} FROM {t} WHERE {w})",
                n=names,
                t=quoted,
                w=present,
            )
        )
        nulls = source.scalar(
            profile.Sql.statement(
                "SELECT COUNT(*) FROM {t} WHERE {w}", t=quoted, w=absent
            )
        )
        if rows == 0:
            return 1.0, 0.0
        return (rows - int(distinct or 0)) / rows, int(nulls or 0) / rows

    def feasible(self, columns: Sequence[str]) -> bool:
        """Tests without a query whether `columns` could reach `g3 <= eps_key`.

        The distinct count of a set is at most the product of its columns'
        distinct counts and at most the smallest non-null count. When either
        bound is below `N (1 - eps_key)` the set cannot be a key and no query
        is spent on it.

        Args:
            columns: The column set; each must be in the profile.

        Returns:
            False if the set cannot be a key, True if it still might.
        """
        table = self.table
        need = table.rows * (1.0 - self.tolerance)
        capacity = 1
        for name in columns:
            capacity *= max(table.column(name).distinct, 1)
            if capacity >= need:
                break
        smallest = min(table.column(name).present for name in columns)
        return capacity >= need and smallest >= need

    def sweep(self, usable: Sequence[str], scan: Scan) -> set[ColumnSet]:
        """Runs level 1 of the lattice from the profile counts, with no query.

        The measures and the keys found are recorded on the scan.

        Args:
            usable: Columns that vary and have values.
            scan: The scan; gets the measures and the keys found.

        Returns:
            The single columns that are not keys but may still join one.
        """
        table = self.table
        n = table.rows
        nonkey: set[ColumnSet] = set()
        for name in usable:
            column = table.column(name)
            g3 = (n - column.distinct) / n if n else 1.0
            nulls = (n - column.present) / n if n else 0.0
            scan.measured[(name,)] = (g3, nulls)
            if scan.identifying(g3, nulls):
                scan.keys.append(
                    Candidate(
                        columns=(name,),
                        g3=g3,
                        nulls=nulls,
                        distinct=column.distinct,
                        rows=n,
                        small=n < SMALL_N,
                    )
                )
            elif nulls <= scan.null:
                nonkey.add((name,))
        return nonkey

    def layer(
        self,
        usable: Sequence[str],
        nonkey: set[ColumnSet],
        size: int,
    ) -> tuple[list[ColumnSet], list[ColumnSet]]:
        """Builds the column sets of one lattice level.

        Args:
            usable: Columns that vary and have values.
            nonkey: The sets of the level below that are not keys.
            size: Size of the sets of this level.

        Returns:
            The candidate sets (every subset one smaller is a non-key), and
            the ones among them whose counts leave room for a key and so need
            a query.
        """
        order = {name: k for k, name in enumerate(usable)}
        candidates = sorted(
            {
                tuple(sorted((*base, extra), key=order.__getitem__))
                for base in nonkey
                for extra in usable
                if extra not in base
            },
            key=lambda cols: [order[c] for c in cols],
        )
        candidates = [
            cols
            for cols in candidates
            if all(
                sub in nonkey for sub in itertools.combinations(cols, size - 1)
            )
        ]
        runnable = [c for c in candidates if self.feasible(c)]
        return candidates, runnable

    def levels(
        self,
        candidates: Sequence[ColumnSet],
        runnable: Sequence[ColumnSet],
        scan: Scan,
    ) -> set[ColumnSet]:
        """Queries the runnable sets of a level and records the keys.

        Args:
            candidates: The sets of the level.
            runnable: The sets among them that need a query.
            scan: The scan; gets the measures and the keys found.

        Returns:
            The sets that are not keys but may still join one; a candidate
            that was not queried stays in.
        """
        n = self.table.rows
        found: set[ColumnSet] = set()
        for cols in candidates:
            if cols in runnable:
                g3, nulls = self.measure(cols)
                scan.measured[cols] = (g3, nulls)
                if scan.identifying(g3, nulls):
                    scan.keys.append(
                        Candidate(
                            columns=cols,
                            g3=g3,
                            nulls=nulls,
                            distinct=n - round(g3 * n),
                            rows=n,
                            small=n < SMALL_N,
                        )
                    )
                    continue
                if nulls > scan.null:
                    continue
            found.add(cols)
        return found

    def identifies(self, scan: Scan, cols: ColumnSet) -> bool | None:
        """Whether a column set is a key, measuring it if not yet measured.

        A measure made here is charged to the `unit` budget stage and added
        to the scan.

        Args:
            scan: The scan; gets the measure.
            cols: The column set.

        Returns:
            True if the set is a key, False if not, None when the budget
            stops the check.
        """
        if cols not in scan.measured:
            if not self.feasible(cols):
                return False
            budget = None if self.source is None else self.source.meter
            if budget is not None and not budget.admit(
                "unit", ",".join(cols), self.table.rows * 2, 2
            ):
                return None
            scan.measured[cols] = self.measure(cols)
        g3, nulls = scan.measured[cols]
        return scan.identifying(g3, nulls)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Verdict:
    """Comparison of the charter unit with the table's grain.

    Attributes:
        verdict: `match`, `finer`, `coarser` or `unknown`.
        unit: The unit text.
        columns: Columns the unit text was matched to.
        reason: Why, in one sentence.
        questions: Things a person must settle, if any.
        current: The one schema version the kind reads and writes.
    """

    current: ClassVar[int] = 2

    verdict: str
    unit: str
    columns: tuple[str, ...]
    reason: str
    questions: tuple[str, ...] = ()

    @property
    def blocks(self) -> bool:
        """Whether the run must stop or ask.

        True for any verdict but `match` or `finer`.
        """
        return self.verdict in (COARSER, UNKNOWN)

    def encode(self) -> dict[str, Any]:
        """Serializes the verdict.

        Returns:
            A JSON-ready mapping of the fields plus `blocks`.
        """
        return {
            **dataclasses.asdict(self),
            "columns": list(self.columns),
            "questions": list(self.questions),
            "blocks": self.blocks,
        }

    @classmethod
    def shrink(
        cls,
        unit: str,
        columns: ColumnSet,
        identifies: Callable[[ColumnSet], bool | None],
    ) -> "Verdict | None":
        """Looks for a strict subset of the unit columns that is already a key.

        Args:
            unit: The charter unit text.
            columns: Columns the unit text was matched to.
            identifies: Whether a column set is a key; None when the budget
                stops the check.

        Returns:
            `unknown` when the budget stops a check, `coarser` for the first
            subset that is a key, otherwise None.
        """
        for size in range(1, len(columns)):
            for subset in itertools.combinations(columns, size):
                state = identifies(subset)
                if state is None:
                    return cls(
                        verdict=UNKNOWN,
                        unit=unit,
                        columns=columns,
                        reason="budget stopped the unit check",
                        questions=("raise the ingest budget",),
                    )
                if state:
                    return cls(
                        verdict=COARSER,
                        unit=unit,
                        columns=columns,
                        reason=f"{list(subset)} is already a key, so rows are "
                        "coarser than the unit",
                    )
        return None

    @classmethod
    def judge(
        cls,
        source: profile.Sql,
        table: profile.Census,
        unit: str,
        scan: Scan,
    ) -> "Verdict":
        """Compares the unit text with the table's measured grain.

        Rules, in order. Unit words that do not each match one column give
        `unknown`. If a strict subset of the unit columns is already a key,
        the rows are coarser than the unit: `coarser`. Else if the unit
        columns are a key: `match`. Else if some key was found: `finer`
        (aggregation to the unit is needed). Else `unknown`. A table that is
        `coarser` is never reported as `match`, whatever the tolerances:
        subsets are checked first.

        Args:
            source: Read-only source, queried for column sets not yet
                measured.
            table: Profile of the table.
            unit: The charter unit text.
            scan: The key scan of the table; measures made here are added to
                it.

        Returns:
            The verdict. It is `unknown` when the budget stops a check.
        """
        columns, questions = Unit(text=unit).align(table)
        if not columns:
            return cls(
                verdict=UNKNOWN,
                unit=unit,
                columns=(),
                reason="unit words do not map to columns",
                questions=tuple(questions),
            )
        lattice = Lattice(
            table=table, source=source, tolerance=scan.tolerance, null=scan.null
        )
        identifies = functools.partial(lattice.identifies, scan)
        coarser = cls.shrink(unit, columns, identifies)
        if coarser is not None:
            return coarser
        state = identifies(columns)
        if state is None:
            return cls(
                verdict=UNKNOWN,
                unit=unit,
                columns=columns,
                reason="budget stopped the unit check",
                questions=("raise the ingest budget",),
            )
        if state:
            return cls(
                verdict=MATCH,
                unit=unit,
                columns=columns,
                reason="unit columns are a key",
            )
        if scan.keys:
            return cls(
                verdict=FINER,
                unit=unit,
                columns=columns,
                reason=f"unit columns repeat; the table is keyed by "
                f"{list(scan.keys[0].columns)}, so aggregation is needed",
            )
        return cls(
            verdict=UNKNOWN,
            unit=unit,
            columns=columns,
            reason="no key found at the declared tolerance",
            questions=("which columns identify a row?",),
        )
