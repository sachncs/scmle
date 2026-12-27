"""Coverage and interval width or set size per declared slice.

The slice columns are declared in the charter's `uncertainty` block, so they
are part of the registered coverage claim and fixed before the final rows are
read. For each level of a slice the report gives the number of rows, the
share covered with its Clopper-Pearson interval and the mean width (regression)
or set size (classification).

The per-slice flag (`coverage.Coverage.undercovered`) replaces the Holm flag
of `coverage.Coverage.stratify`, whose measured familywise false-flag rate was
0.0755 against a bound of 0.0597: each slice is tested against the nominal
level less a margin fixed in advance (0.05) and Holm is applied over the
family. It gates only if the slice-flag entry of
`uncertainty_certificates.json` passed its pre-registered floors on the
current code, and then only for slices of at least the certified number of
rows; otherwise the report labels every flag
`descriptive` and says why. The flag never changes a tier.

A slice with fewer than
`coverage.MIN_SLICE_ROWS` rows is counted and not reported. A numeric column is
cut into `BANDS` bands at quantiles of the development rows, never of the
final rows; a column with more than `MAX_LEVELS` levels cannot be sliced.
"""

from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
import json
import logging
from pathlib import Path
from typing import Any
from typing import ClassVar

import numpy
import pandas

from scmle.assurance.detectors import hashing
import scmle.certificates
from scmle.evaluation import coverage

logger = logging.getLogger(__name__)

MAX_LEVELS = 12
BANDS = 4
GATING = "gating"
DESCRIPTIVE = "descriptive"
GATE = "G5b"
STORE_PATH = scmle.certificates.DIRECTORY / "uncertainty_certificates.json"
NOTE = (
    "per-slice coverage with its exact interval; the flag marks a slice "
    "whose coverage is below nominal by more than the margin (Holm over the "
    "family). The Holm flag against the nominal level itself missed its "
    "pre-registered bound (G5) and is not used"
)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Gate:
    """Whether the per-slice coverage flag is certified.

    Attributes:
        status: `gating` or `descriptive`.
        reason: One sentence saying why.
        rows: Smallest slice (rows) at which detection was certified.
        current: The one schema version the kind reads and writes.
    """

    current: ClassVar[int] = 2

    status: str
    reason: str
    rows: int | None = None

    def encode(self) -> dict[str, Any]:
        """Returns the JSON-ready record.

        Returns:
            A mapping of `status`, `reason` and `rows`.
        """
        return dataclasses.asdict(self)

    def entry(
        self,
        name: str,
        held: numpy.ndarray,
        sizes: numpy.ndarray,
        level: float,
        verdict: Mapping[str, Any],
    ) -> dict[str, str | int | float | bool | None]:
        """Coverage, mean size and flag of one slice.

        Args:
            name: The slice label.
            held: Whether the interval or set held, per row of the slice.
            sizes: Interval width or set size, per row of the slice.
            level: Confidence level of the coverage interval.
            verdict: The slice's `flagged` and `p_value` from
                `coverage.Coverage.undercovered`.

        Returns:
            Its counts, coverage with interval, mean size (None if any size
            is infinite), flag, flag p-value and whether the flag is
            certified for its size.
        """
        rows = len(held)
        hits = int(held.sum())
        lower, upper = coverage.Binomial(covered=hits, rows=rows).interval(
            level=level
        )
        gating = self.status == GATING
        return {
            "slice": name,
            "rows": rows,
            "covered": hits,
            "coverage": hits / rows,
            "lower": lower,
            "upper": upper,
            "mean_size": None
            if numpy.isinf(sizes).any()
            else float(sizes.mean()),
            "flag": bool(verdict["flagged"]),
            "flag_p_value": verdict["p_value"],
            "flag_certified": bool(
                gating and (self.rows is None or rows >= self.rows)
            ),
        }

    @staticmethod
    def fingerprint() -> str:
        """Hash of the package code the slice-flag certificate measured.

        Returns:
            The code hash of `coverage.Coverage.undercovered`,
            `coverage.Holm.rejected` and `coverage.Binomial.deficit`.
        """
        return hashing.Code(
            objects=(
                coverage.Coverage.undercovered,
                coverage.Holm.rejected,
                coverage.Binomial.deficit,
            )
        ).digest()

    @classmethod
    def read(cls, path: Path | None = None) -> "Gate":
        """Whether the stored slice-flag certificate is current and passing.

        The certificate file ships with the package; without it the
        flag is descriptive.

        Args:
            path: Certificate file to read; the default store when None.

        Returns:
            A `gating` gate, with the smallest certified slice size, when the
            file has an entry for the flag whose method hash matches the
            current code and which passed. Otherwise a `descriptive` gate
            whose reason says whether the file, the entry, currency or the
            pass is missing.
        """
        target = STORE_PATH if path is None else path
        if not target.exists():
            found = cls(
                status=DESCRIPTIVE, reason="no coverage certificate file"
            )
        else:
            entry = (
                json.loads(target.read_text(encoding="utf-8"))
                .get("gates", {})
                .get(GATE)
            )
            found = cls.judge(entry)
        logger.debug("slice flag gate is %s: %s", found.status, found.reason)
        return found

    @classmethod
    def judge(cls, entry: Mapping[str, Any] | None) -> "Gate":
        """The gate a stored slice-flag certificate entry grants.

        Args:
            entry: The stored entry of the flag, or None without one.

        Returns:
            A `gating` gate with the smallest certified slice size when the
            entry's method hash matches the current code and it passed;
            otherwise a `descriptive` gate saying what is missing.
        """
        if entry is None:
            return cls(
                status=DESCRIPTIVE, reason="no certificate for the slice flag"
            )
        if entry.get("method_hash") != cls.fingerprint():
            return cls(
                status=DESCRIPTIVE,
                reason="stale: the code changed since it was measured",
            )
        if not entry.get("passed"):
            return cls(
                status=DESCRIPTIVE,
                reason="the certificate missed its pre-registered floor",
            )
        return cls(
            status=GATING,
            reason="false-flag rate and detection met their pre-registered "
            "floors",
            rows=entry.get("min_certified_rows"),
        )

    def summary(
        self,
        inside: numpy.ndarray,
        sizes: numpy.ndarray,
        labels: Sequence[Any],
        nominal: float,
        level: float = 0.95,
        calibration: int | None = None,
    ) -> dict[str, Any]:
        """Coverage, mean size and the margin flag of each slice level.

        With `calibration`, the flag's null is the beta-binomial of a shared
        conformal quantile of that many scores (`coverage.Binomial.deficit`);
        without it, the binomial of independent rows. A shared quantile makes
        every row's coverage move together, so the binomial flags too often.

        Args:
            inside: Whether the interval or set held, per row.
            sizes: Interval width or set size, per row.
            labels: Slice label of each row.
            nominal: The requested coverage.
            level: Confidence level of each reported interval.
            calibration: Number of calibration scores behind a shared
                conformal quantile, or None for independent rows.

        Returns:
            For each slice of at least `coverage.MIN_SLICE_ROWS` rows: its
            counts, coverage with interval, mean size (None if any size is
            infinite), flag, flag p-value and whether the flag is certified
            for its size. Also the flagged names, the margin, the gate, the
            number of skipped slices and a note; `descriptive` is True unless
            the gate is gating.
        """
        verdicts = coverage.Coverage(
            covered=inside, nominal=nominal
        ).undercovered(labels=labels, calibration=calibration)
        flags = numpy.asarray(inside, dtype=bool)
        widths = numpy.asarray(sizes, dtype=float)
        names = numpy.asarray([str(v) for v in labels])
        found: list[dict[str, Any]] = []
        skipped = 0
        for name in sorted(set(names)):
            mask = names == name
            rows = int(mask.sum())
            if rows < coverage.MIN_SLICE_ROWS:
                skipped += 1
                continue
            verdict = verdicts["slices"][name]
            found.append(
                self.entry(name, flags[mask], widths[mask], level, verdict)
            )
        return {
            "descriptive": self.status != GATING,
            "nominal": nominal,
            "level": level,
            "slices": found,
            "flagged": [item["slice"] for item in found if item["flag"]],
            "flag_margin": coverage.SLICE_MARGIN,
            "flag_gate": self.encode(),
            "skipped_for_support": skipped,
            "note": NOTE,
        }

    def declare(
        self,
        inside: numpy.ndarray,
        sizes: numpy.ndarray,
        labels: Mapping[str, Any],
        level: float,
        calibration: int | None = None,
    ) -> dict[str, Any]:
        """The slice descriptions of one method and level, per declared column.

        Args:
            inside: Whether the interval or set held, per row.
            sizes: Interval width or set size, per row.
            labels: Slice label of each row by column; None for a column that
                cannot be sliced.
            level: The coverage level.
            calibration: Number of calibration scores behind the method's
                shared conformal quantile, or None when it has none; it sets
                the null of the slice flag (`summary`).

        Returns:
            By column, a `summary`, or a `not_assessable` record for a column
            without labels.
        """
        found: dict[str, Any] = {}
        for column, assigned in labels.items():
            if assigned is None:
                found[column] = {
                    "status": "not_assessable",
                    "reason": "the column is missing or has too many levels",
                }
            else:
                found[column] = self.summary(
                    inside, sizes, assigned, level, calibration=calibration
                )
        return found


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Column:
    """One declared slice column, on the scored rows and the development rows.

    Attributes:
        values: The column on the rows being scored.
        reference: The same column on the development rows, where the band
            edges of a numeric column are taken; None to take them from
            `values`.
    """

    values: pandas.Series
    reference: pandas.Series | None = None

    def bucket(self) -> pandas.Series | None:
        """Slice label of each row, or None when the column cannot be sliced.

        Returns:
            A series of labels aligned with `values`: `band k` (or `missing`)
            for a numeric (non-boolean) column with more than `MAX_LEVELS`
            distinct values (counted in `reference` when given), otherwise the
            values as text; None if a column has more than `MAX_LEVELS`
            levels and is not numeric-banded.
        """
        values = self.values
        seen = self.reference if self.reference is not None else values
        if pandas.api.types.is_numeric_dtype(
            seen
        ) and not pandas.api.types.is_bool_dtype(seen):
            clean = pandas.to_numeric(seen, errors="coerce").dropna()
            if clean.nunique() > MAX_LEVELS:
                edges = numpy.unique(
                    numpy.quantile(clean, numpy.linspace(0, 1, BANDS + 1)[1:-1])
                )
                numbers = pandas.to_numeric(values, errors="coerce").to_numpy(
                    float
                )
                bands = numpy.searchsorted(edges, numbers, side="right") + 1
                labels = [
                    f"band {band}" if not numpy.isnan(n) else "missing"
                    for band, n in zip(bands, numbers, strict=True)
                ]
                return pandas.Series(labels, index=values.index)
        if seen.nunique() > MAX_LEVELS or values.nunique() > MAX_LEVELS:
            logger.debug("a slice column has more than %d levels", MAX_LEVELS)
            return None
        return values.astype(str)
