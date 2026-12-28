"""Reconciliation of the extract to totals the charter declared.

The charter's `reconcile` block states, before any data is read, what the
source system says each extracted view contains: a row count, column sums and
a checksum of a key column. The stage compares them with the frames it
actually read; one mismatch stops the run and names the quantity, because
features built on a short or duplicated extract are wrong everywhere.

Counts and checksums are exact. A sum may differ by the charter's relative
`delta_rec`; a declared sum of zero is compared as an absolute gap. This is
agreement of aggregates: offsetting row errors pass, and the declared numbers
are only as good as whoever owns the source system (a person's statement, tier
`attested` at best).

`Frames.survey` is the second, independent check: for every declared view
it queries the source database itself (`reconcile.Report.crosscheck`: row
count and column sums; plus the key checksum) and compares the answers with
the frame that was extracted, so a short, duplicated or altered extract is
caught even when the declared numbers are right or absent. The source's
answer is as good as the connection to it; the check is about aggregates too.
"""

from collections.abc import Callable
from collections.abc import Mapping
import dataclasses
import hashlib
import logging
from typing import Any

import pandas

from scmle.assurance.charter import ingest
from scmle.assurance.ingest import profile
import scmle.assurance.ingest.reconcile
from scmle.contracts import errors

logger = logging.getLogger(__name__)

FILE = "extract_reconciliation.json"


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Check:
    """One compared quantity of the extract.

    Attributes:
        name: Name of the quantity, e.g. `view.row_count`.
        extract: Value found in the extract.
        source: Value declared or queried from the source.
        gap: Size of the difference (absolute or relative, as the caller
            defines it).
        limit: Largest gap that still passes.
    """

    name: str
    extract: Any
    source: Any
    gap: float
    limit: float

    @property
    def passed(self) -> bool:
        """Whether the gap is within the limit."""
        return self.gap <= self.limit

    @staticmethod
    def sha(values: pandas.Series) -> str:
        """SHA-256 of the sorted values as text, joined by newlines.

        The order of the rows does not matter; a changed, missing or repeated
        value does.

        Args:
            values: The key column.

        Returns:
            The hex digest.
        """
        text = "\n".join(sorted(str(v) for v in values.tolist()))
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    @classmethod
    def digest(
        cls,
        view: str,
        table: str,
        values: pandas.Series,
        source: profile.Sql,
    ) -> "Check":
        """Compares the checksum of a view's column with the source's own.

        Args:
            view: Name of the extracted view.
            table: Source table the view comes from.
            values: The view's declared checksum column.
            source: The source to query.

        Returns:
            The checksum comparison.
        """
        column = str(values.name)
        mine = cls.sha(values)
        rows = source.fetch(
            profile.Sql.statement(
                "SELECT {c} FROM {t}",
                c=profile.Sql.quote(column),
                t=profile.Sql.quote(table),
            )
        )
        theirs = cls.sha(pandas.Series([row[0] for row in rows or []]))
        return cls(
            name=f"{view}.checksum.{column}",
            extract=mine,
            source=theirs,
            gap=0.0 if mine == theirs else 1.0,
            limit=0.0,
        )

    def encode(self) -> dict[str, Any]:
        """Serializes the check.

        Returns:
            A mapping of the fields plus `passed`.
        """
        return {
            "name": self.name,
            "extract": self.extract,
            "source": self.source,
            "gap": self.gap,
            "limit": self.limit,
            "passed": self.passed,
        }


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Frames:
    """The extracted views, compared with what the source says they hold.

    Attributes:
        frames: View name to the frame read from the source.
        tolerance: Relative gap a sum may have.
    """

    frames: Mapping[str, pandas.DataFrame]
    tolerance: float

    def frame(self, view: str) -> pandas.DataFrame:
        """Takes an extracted view the reconcile block names.

        Args:
            view: Name of the view.

        Returns:
            The extracted frame.

        Raises:
            ConfigError: If the ingest plan does not read the view.
        """
        frame = self.frames.get(view)
        if frame is None:
            logger.debug("refused a reconcile block naming an unread view")
            raise errors.ConfigError(
                f"the reconcile block names view {view!r}, which the "
                f"ingest plan does not read; views: {sorted(self.frames)}"
            )
        return frame

    def locate(self, view: str, column: str) -> pandas.Series:
        """Takes a column of a view.

        Args:
            view: Name of the view.
            column: Column to take.

        Returns:
            The column.

        Raises:
            ConfigError: If the view lacks the column.
        """
        frame = self.frame(view)
        if column not in frame.columns:
            logger.debug("refused a reconcile block naming a missing column")
            raise errors.ConfigError(
                f"the reconcile block names column {column!r} that view "
                f"{view!r} lacks"
            )
        return frame[column]

    def reconcile(self, spec: ingest.Expectation) -> dict[str, Any]:
        """Compares every declared total with the extracted view.

        Args:
            spec: The charter's declared totals.

        Returns:
            The `extract_reconciliation.json` document.

        Raises:
            ConfigError: If a declared view or column is not in the extract.
        """
        checks = []
        for table in spec.tables:
            frame = self.frame(table.view)
            if table.rows is not None:
                checks.append(
                    Check(
                        name=f"{table.view}.row_count",
                        extract=len(frame),
                        source=table.rows,
                        gap=float(abs(len(frame) - table.rows)),
                        limit=0.0,
                    )
                )
            for total in table.sums:
                column = self.locate(table.view, total.column)
                found = float(pandas.to_numeric(column, errors="coerce").sum())
                denominator = abs(total.total) or 1.0
                checks.append(
                    Check(
                        name=f"{table.view}.sum.{total.column}",
                        extract=found,
                        source=total.total,
                        gap=abs(found - total.total) / denominator,
                        limit=self.tolerance,
                    )
                )
            if table.checksum is not None and table.column is not None:
                digest = Check.sha(self.locate(table.view, table.column))
                checks.append(
                    Check(
                        name=f"{table.view}.checksum.{table.column}",
                        extract=digest,
                        source=table.checksum,
                        gap=0.0 if digest == table.checksum else 1.0,
                        limit=0.0,
                    )
                )
        passed = all(c.passed for c in checks)
        logger.info("declared totals reconciled: passed %s", passed)
        return {
            "source": "totals declared in the charter",
            "tolerance": self.tolerance,
            "checks": [c.encode() for c in checks],
            "passed": passed,
        }

    def query(
        self,
        source: profile.Sql,
        numeric: pandas.DataFrame,
        table: str,
        measures: list[str],
    ) -> dict[str, tuple[float, float]]:
        """Reads the source totals `reconcile.Report.crosscheck` rates.

        Args:
            source: The source to query.
            numeric: The extracted sum columns, coerced to numbers.
            table: Source table the view comes from.
            measures: The declared sum columns.

        Returns:
            Quantity name (`row_count` or `sum.<column>`) to its extract and
            source totals; empty when every source total is zero or null.

        Raises:
            InputError: If the source returns a total that is not a number.
        """
        try:
            outcome = scmle.assurance.ingest.reconcile.Report.crosscheck(
                source, numeric, table, measures, tolerance=self.tolerance
            )
        except errors.InputError as error:
            # handled: every source total was zero or null, so each check
            # below compares against zero as an absolute gap, as documented
            logger.warning(
                "reconciliation of %s formed no ratio (%s); its checks "
                "compare against zero",
                table,
                error,
            )
            outcome = None
        except (TypeError, ValueError) as error:
            raise errors.InputError(
                f"source table {table!r} returned a non-numeric total, which "
                f"cannot be reconciled: {error}"
            ) from error
        found: dict[str, tuple[float, float]] = {}
        prefix = f"{table}."
        if outcome is not None:
            for result in outcome.result.results:
                found[result.item.name.removeprefix(prefix)] = (
                    result.item.extract,
                    result.item.source,
                )
        return found

    def compare(
        self,
        view: str,
        table: str,
        totals: ingest.Totals,
        source: profile.Sql,
    ) -> list[dict[str, Any]]:
        """Compares one extracted view with queries of its source table.

        The row count and the declared sum columns go through
        `reconcile.Report.crosscheck`; a quantity whose source total is zero
        (so that function forms no ratio) is compared as an absolute gap
        instead of being skipped. The checksum is computed over the source's own
        column. A quantity that `reconcile.Report.crosscheck` does not return
        (including when it raises `InputError` because every source total is
        zero or null) is compared against a source value of zero. A
        non-numeric source total is not zero: it is raised (ERR-10, ERR-14).
        A view that lacks a declared column makes `locate` raise
        `ConfigError`, which propagates.

        Args:
            view: Name of the extracted view.
            table: Source table the view comes from.
            totals: The declared sum columns and checksum column for the view.
            source: The source to query.

        Returns:
            One comparison record per quantity: row count, each sum and, when
            declared, the key checksum.

        Raises:
            InputError: If the source returns a total that is not a number.
        """
        frame = self.frame(view)
        measures = [total.column for total in totals.sums]
        numeric = pandas.DataFrame(
            {
                m: pandas.to_numeric(self.locate(view, m), errors="coerce")
                for m in measures
            },
            index=frame.index,
        )
        found = self.query(source, numeric, table, measures)
        own = {"row_count": float(len(frame))}
        own.update({f"sum.{m}": float(numeric[m].sum()) for m in measures})
        checks = []
        for name, extract in own.items():
            theirs = found.get(name, (extract, 0.0))[1]
            limit = 0.0 if name == "row_count" else self.tolerance
            gap = abs(float(extract) - float(theirs))
            denominator = abs(float(theirs)) or 1.0
            checks.append(
                Check(
                    name=f"{view}.{name}",
                    extract=extract,
                    source=theirs,
                    gap=gap / denominator,
                    limit=limit,
                )
            )
        if totals.column is not None:
            checks.append(
                Check.digest(
                    view, table, self.locate(view, totals.column), source
                )
            )
        return [c.encode() for c in checks]

    def survey(
        self,
        tables: Mapping[str, str],
        spec: ingest.Expectation,
        factory: Callable[[], Any],
    ) -> list[dict[str, Any]]:
        """Queries the source database for each declared view and compares.

        Args:
            tables: View name to its source table.
            spec: The charter's reconcile block (which views and columns).
            factory: DB-API connection factory of the source.

        Returns:
            The compared quantities, as `reconcile` forms them.

        Raises:
            ConfigError: If a declared view or column is not in the extract.
            InputError: If the source returns a total that is not a number.
        """
        source = profile.Sql(factory)
        checks: list[dict[str, Any]] = []
        for totals in spec.tables:
            self.frame(totals.view)
            checks.extend(
                self.compare(totals.view, tables[totals.view], totals, source)
            )
        return checks


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Report:
    """The reconciliation document, which may stop the run.

    Attributes:
        document: The reconciliation document, with `checks` and optionally
            `source_checks`.
    """

    document: Mapping[str, Any]

    def require(self) -> None:
        """Stops the run when any declared or source-queried total differs.

        Raises:
            BlockedError: If any check failed; names each quantity that
                differs.
        """
        report = self.document
        failed = [c for c in report["checks"] if not c["passed"]]
        queried = [
            c for c in report.get("source_checks", []) if not c["passed"]
        ]
        if failed or queried:
            parts = [
                f"{c['name']} extract {c['extract']} vs declared {c['source']}"
                for c in failed
            ]
            parts += [
                f"{c['name']} extract {c['extract']} vs source query "
                f"{c['source']}"
                for c in queried
            ]
            logger.info(
                "the extract failed %d reconciliation checks", len(parts)
            )
            raise errors.BlockedError(
                "the extract does not reproduce the totals of the source "
                "(declared in the charter or queried from the database): "
                + "; ".join(parts),
                {"reconciliation": dict(report)},
            )
