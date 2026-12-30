"""Reconciliation of an assembled table to source totals.

Extends `admissibility.reconciliation`: the source side of every `Item` comes
from a query pushed down to the source instead of a number typed by a person.
Four kinds of quantity are compared:

* row count of the assembled table against `COUNT(*)` of its base table;
* conservation of each measure (`SUM`) against the base table;
* fan-out of each join, output rows over left rows, which must be 1 for a
  many-to-one join;
* end-of-data feature totals (count and sum features) against the source
  aggregate.

Agreement is about aggregates, not rows: offsetting row-level errors pass. A
source whose total is zero cannot form a gap ratio and is listed as
`unreconciled` rather than passed.

A gap blocks only when the reconciliation is certified (`Report.authority`):
the `ingest-reconcile` certificate in `ingest_certificates.json` for this
module and the `f4-reconciliation` certificate in `f4_certificates.json`
for the verdict logic of `admissibility.reconciliation`, both current and
passed for every defect type. Without them a gap is a warning.
"""

from collections.abc import Sequence
import dataclasses
import logging
from pathlib import Path
import sys
from typing import Any
from typing import ClassVar
from typing import Self

import pandas

from scmle.assurance.admissibility import reconciliation
from scmle.assurance.detectors import certificates
from scmle.assurance.detectors import hashing
from scmle.assurance.ingest import profile
import scmle.certificates
from scmle.contracts import errors
from scmle.contracts import qualification

logger = logging.getLogger(__name__)

DETECTOR_ID = "ingest-reconcile"
DEFECT_FANOUT = "fanout"
DEFECT_DROPPED = "dropped_rows"
DEFECT_TORN = "torn_read"
DEFECT_TYPES = (DEFECT_FANOUT, DEFECT_DROPPED, DEFECT_TORN)
SOURCE_NAME = "source query at read time"
STORE = "ingest_certificates.json"
F4_STORE = "f4_certificates.json"


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Cardinality:
    """Row counts around one join.

    Attributes:
        name: Join label.
        rows: Rows entering the join.
        output: Rows leaving it.
    """

    name: str
    rows: int
    output: int


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Sum:
    """An end-of-data total of a feature against a source query.

    Attributes:
        name: Feature name.
        extract: Total of the feature over all target entities with the
            moment set after the last record.
        sql: Query returning the source aggregate in one cell.
    """

    name: str
    extract: float
    sql: str


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Report:
    """Reconciliation plus the quantities it could not form.

    Attributes:
        result: The ordinary reconciliation.
        unreconciled: Names of quantities whose source total was zero or
            null, so no gap ratio exists; they are `unverified`.
        current: The one schema version the kind reads and writes.
    """

    current: ClassVar[int] = 2

    result: reconciliation.Reconciliation
    unreconciled: tuple[str, ...]

    @property
    def passed(self) -> bool:
        """Whether there is no unexplained gap and nothing unreconciled."""
        return self.result.passed and not self.unreconciled

    def blocks(self) -> bool:
        """Checks whether the reconciliation should stop the run.

        Returns:
            True if any check carries a blocking decision, which happens only
            when the gate is decisive.
        """
        return any(
            check.decision is qualification.Decision.BLOCK
            for check in self.result.checks
        )

    def encode(self) -> dict[str, Any]:
        """Serializes the reconciliation, for `reconciliation.json`.

        Returns:
            The ordinary reconciliation mapping plus `unreconciled` and
            the overall `passed`.
        """
        return {
            **self.result.encode(),
            "unreconciled": list(self.unreconciled),
            "passed": self.passed,
        }

    @staticmethod
    def quantities(
        source: profile.Sql,
        assembled: pandas.DataFrame,
        base: str,
        measures: Sequence[str],
    ) -> list[tuple[str, float, Any]]:
        """Pairs the base table's row count and measure sums with the source.

        Args:
            source: Read-only source; the totals are queried now.
            assembled: The table after extraction, joins and aggregation.
            base: Source table the rows are one-to-one with.
            measures: Columns that exist in both tables.

        Returns:
            Each quantity's name, its value in `assembled` and the source
            total (None when the source sum is null).
        """
        quoted = profile.Sql.quote(base)
        quantities: list[tuple[str, float, Any]] = [
            (
                f"{base}.row_count",
                len(assembled),
                source.scalar(
                    profile.Sql.statement("SELECT COUNT(*) FROM {t}", t=quoted)
                ),
            )
        ]
        for measure in measures:
            total = source.scalar(
                profile.Sql.statement(
                    "SELECT SUM({m}) FROM {t}",
                    m=profile.Sql.quote(measure),
                    t=quoted,
                )
            )
            quantities.append(
                (
                    f"{base}.sum.{measure}",
                    float(assembled[measure].sum()),
                    total,
                )
            )
        return quantities

    @classmethod
    def crosscheck(
        cls,
        source: profile.Sql,
        assembled: pandas.DataFrame,
        base: str,
        measures: Sequence[str] = (),
        joins: Sequence[Cardinality] = (),
        totals: Sequence[Sum] = (),
        tolerance: float = 0.0,
        gate: certificates.Authority | None = None,
    ) -> Self:
        """Compares an assembled table with the source it came from.

        Args:
            source: Read-only source; the totals are queried now.
            assembled: The table after extraction, joins and aggregation.
            base: Source table the rows are one-to-one with.
            measures: Columns that exist in both tables; their sums must be
                conserved.
            joins: Row counts around each join.
            totals: End-of-data totals of count and sum features.
            tolerance: Relative gap that needs no explanation.
            gate: Whether this detector has a current certificate; None
                reads the shipped certificates (`authority`).

        Returns:
            The reconciliation and the quantities that could not be formed.

        Raises:
            InputError: If no quantity could be formed because every source
                total was zero or null.
        """
        quantities = cls.quantities(source, assembled, base, measures)
        quantities.extend(
            (f"fanout.{join.name}", join.output, join.rows) for join in joins
        )
        quantities.extend(
            (
                f"feature_total.{item.name}",
                item.extract,
                source.scalar(item.sql),
            )
            for item in totals
        )
        items = []
        skipped = []
        for name, extract, expected in quantities:
            if expected is None or float(expected) == 0.0:
                skipped.append(name)
                continue
            items.append(
                reconciliation.Item(
                    name=name,
                    extract=float(extract),
                    source=float(expected),
                    origin=SOURCE_NAME,
                )
            )
        if not items:
            logger.debug(
                "refused a reconciliation whose source totals are all zero"
            )
            raise errors.InputError(
                "nothing could be reconciled: all source totals zero"
            )
        if gate is None:
            gate = cls.authority().status
        result = reconciliation.Reconciliation.reconcile(items, tolerance, gate)
        logger.debug(
            "reconciled %d quantities of %s, %d unreconciled",
            len(items),
            base,
            len(skipped),
        )
        return cls(result=result, unreconciled=tuple(skipped))

    @staticmethod
    def fingerprint() -> str:
        """Hashes this module's source, the key of its certificate.

        Returns:
            The code hash computed by `hashing.Code`.
        """
        return hashing.Code(objects=(sys.modules[__name__],)).digest()

    @classmethod
    def authority(
        cls,
        directory: Path | None = None,
    ) -> scmle.certificates.Warrant:
        """Whether a reconciliation gap may block, from the certificates.

        Args:
            directory: Folder of the certificate stores; the shipped stores
                when None.

        Returns:
            `gating` only when both certificates are current and passed; a
            missing store, a stale hash or a missed floor is `descriptive`.
        """
        own = scmle.certificates.Shelf(name=STORE, directory=directory).review(
            {DETECTOR_ID: (cls.fingerprint(), DEFECT_TYPES)}
        )
        if not own.gating:
            return own
        verdict = scmle.certificates.Shelf(
            name=F4_STORE, directory=directory
        ).review(
            {
                reconciliation.DETECTOR_ID: (
                    hashing.Code(objects=(reconciliation,)).digest(),
                    (reconciliation.DEFECT_TYPE,),
                )
            }
        )
        return verdict if not verdict.gating else own
