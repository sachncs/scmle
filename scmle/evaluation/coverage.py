"""Measured coverage: exact intervals, slice flags and the coverage tier.

A conformal theorem says what coverage to expect under exchangeability. What
this module reports is what was measured on rows the calibration never saw:
the Clopper-Pearson interval of the covered share, the same by slice with a
Holm correction over the slice family fixed beforehand, and the tier the
measurement earns. Conditional coverage is measured, never
promised; only class-conditional sets carry a within-class construction.

Split-conformal hits are independent only given the calibration set: every
test row is covered with the same chance `t`, the coverage of the shared
quantile, and `t ~ Beta(k, n + 1 - k)` with `k = ceil((n + 1) c)` for `n`
continuous calibration scores (Vovk 2012, "Conditional validity of
inductive conformal predictors"; Angelopoulos and Bates 2023, "Conformal
prediction: a gentle introduction", on the coverage conditional on the
calibration set). A slice's count is then beta-binomial, not binomial, and
the slices move together. Given the calibration size, the slice tests use
that beta-binomial (`Binomial.deficit`); Holm stays familywise-valid under any
dependence between the slice tests (Holm 1979).

The slice flag changes a decision, so its false-flag rate and its recall by
slice size are certificates (`uncertainty_certify.py`). Below the smallest
certified size a flag is descriptive.
"""

from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
import logging
import math
from typing import Any

import numpy
from scipy import stats

from scmle.contracts import errors

logger = logging.getLogger(__name__)

DEFAULT_TOLERANCE = 0.02
DEFAULT_FAMILYWISE = 0.05
SLICE_MARGIN = 0.05
MIN_SLICE_ROWS = 30
CONFIRMED = "confirmed"
ATTESTED = "attested"
UNVERIFIED = "unverified"


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Binomial:
    """A count of covered rows out of the rows scored.

    Attributes:
        covered: Number of rows inside their interval or set.
        rows: Number of rows scored.
    """

    covered: int
    rows: int

    def interval(self, level: float = 0.95) -> tuple[float, float]:
        """Exact two-sided Clopper-Pearson interval for the covered share.

        Args:
            level: Confidence level in (0, 1).

        Returns:
            Lower and upper limits; `(0, 1)` when `rows` is zero.

        Raises:
            InputError: For counts that are not `0 <= covered <= rows`, or a
                level outside (0, 1).
        """
        covered, rows = self.covered, self.rows
        if not 0 <= covered <= rows:
            logger.debug("refused: %d covered of %d rows", covered, rows)
            raise errors.InputError("need 0 <= covered <= rows")
        if not 0.0 < level < 1.0:
            logger.debug("refused: level %s", level)
            raise errors.InputError("level must lie strictly between 0 and 1")
        if rows == 0:
            return 0.0, 1.0
        tail = (1.0 - level) / 2.0
        lower = (
            0.0
            if covered == 0
            else float(stats.beta.ppf(tail, covered, rows - covered + 1))
        )
        upper = (
            1.0
            if covered == rows
            else float(stats.beta.ppf(1.0 - tail, covered + 1, rows - covered))
        )
        return lower, upper

    def deficit(self, nominal: float, calibration: int | None = None) -> float:
        """One-sided exact p-value for "coverage is below nominal".

        Without `calibration` the null is that each row is covered
        independently with probability at least `nominal` (binomial). With
        it, the rows were scored by a split-conformal interval at level
        `nominal` from `calibration` continuous scores, so their common
        coverage is `Beta(k, n + 1 - k)`, `k = ceil((n + 1) nominal)` (the
        module's note), and the count is beta-binomial. A small value says
        the interval or set under-covers.

        Args:
            nominal: The requested coverage.
            calibration: Calibration scores behind the split-conformal
                margin, or None for independent rows.

        Returns:
            The probability of at most `covered` hits in `rows` rows under
            the null; 1.0 when `rows` is zero. When `k` exceeds
            `calibration` the margin is infinite and every row is covered,
            so the value is 0 unless every row is.
        """
        covered, rows = self.covered, self.rows
        if rows == 0:
            return 1.0
        if calibration is None:
            return float(stats.binom.cdf(covered, rows, nominal))
        rank = math.ceil((calibration + 1) * nominal)
        if rank > calibration:
            return 1.0 if covered >= rows else 0.0
        return float(
            stats.betabinom.cdf(covered, rows, rank, calibration + 1 - rank)
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Holm:
    """A family of hypotheses tested by the Holm step-down.

    Attributes:
        pvalues: One p-value per hypothesis.
    """

    pvalues: Sequence[float]

    def rejected(self, alpha: float) -> list[bool]:
        """Which hypotheses are rejected at familywise `alpha`.

        Args:
            alpha: Familywise error rate, in (0, 1).

        Returns:
            One flag per hypothesis, in input order: True if it is rejected.
        """
        pvalues = self.pvalues
        count = len(pvalues)
        order = numpy.argsort(
            numpy.asarray(pvalues, dtype=float), kind="stable"
        )
        rejected = [False] * count
        for step, index in enumerate(order):
            if pvalues[int(index)] <= alpha / (count - step):
                rejected[int(index)] = True
            else:
                break
        return rejected


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Coverage:
    """Covered flags of the scored rows at one nominal level.

    Attributes:
        covered: Boolean array, one entry per scored row.
        nominal: The requested coverage.
        level: Confidence level of each reported interval.
    """

    covered: numpy.ndarray
    nominal: float = 0.9
    level: float = 0.95

    def flags(self) -> numpy.ndarray:
        """The covered flags as a boolean array.

        Returns:
            One boolean per scored row.
        """
        return numpy.asarray(self.covered, dtype=bool)

    def summarise(
        self,
        widths: numpy.ndarray | None = None,
        tolerance: float = DEFAULT_TOLERANCE,
    ) -> dict[str, Any]:
        """Marginal coverage with its exact interval.

        Args:
            widths: Interval widths (or set sizes), for the mean; the mean
                is None when this is None or empty, or any width is
                infinite.
            tolerance: Slack below nominal that still counts as met.

        Returns:
            A mapping with `nominal`, `rows`, `covered` (the count),
            `coverage` (the observed share, NaN with no rows), the
            Clopper-Pearson `lower` and `upper` limits, `level`,
            `tolerance`, `mean_width` and `meets_nominal` (whether the lower
            limit reaches `nominal - tolerance`; False with no rows).
        """
        flags = self.flags()
        rows = int(flags.size)
        hits = int(flags.sum())
        lower, upper = Binomial(covered=hits, rows=rows).interval(self.level)
        width = None
        if widths is not None and len(widths):
            finite = numpy.asarray(widths, dtype=float)
            width = None if numpy.isinf(finite).any() else float(finite.mean())
        return {
            "nominal": self.nominal,
            "rows": rows,
            "covered": hits,
            "coverage": hits / rows if rows else float("nan"),
            "lower": lower,
            "upper": upper,
            "level": self.level,
            "tolerance": tolerance,
            "mean_width": width,
            "meets_nominal": bool(rows and lower >= self.nominal - tolerance),
        }

    def stratify(
        self,
        labels: Sequence[Any],
        familywise: float = DEFAULT_FAMILYWISE,
        minimum: int = MIN_SLICE_ROWS,
        calibration: int | None = None,
    ) -> dict[str, Any]:
        """Coverage by slice with a Holm-corrected under-coverage flag.

        The slice family is every level of `labels` with at least `minimum`
        rows; fix it before the test rows are read. Slices below `minimum`
        are counted in `skipped` and never tested. Each slice is tested with
        `Binomial.deficit`: binomial for independent rows, beta-binomial
        given the calibration size of a split-conformal interval, whose
        shared quantile makes a binomial test flag too often.

        Args:
            labels: Slice label of each row.
            familywise: Familywise error rate of the Holm step-down.
            minimum: Smallest slice that is tested.
            calibration: Calibration scores behind a split-conformal
                interval at level `nominal`; None for independent rows.

        Returns:
            A mapping with `nominal`, `familywise`, `tests` (the family
            size), `skipped`, `slices` (a list of records with `slice`,
            `rows`, `covered`, `coverage`, `lower`, `upper`, `p_value` and
            `flagged`, in sorted label order) and `flagged` (the flagged
            slice names). Labels are compared as text.
        """
        flags = self.flags()
        names = numpy.asarray([str(label) for label in labels])
        found: list[dict[str, Any]] = []
        skipped = 0
        for name in sorted(set(names)):
            mask = names == name
            rows = int(mask.sum())
            if rows < minimum:
                skipped += 1
                continue
            count = Binomial(covered=int(flags[mask].sum()), rows=rows)
            lower, upper = count.interval(self.level)
            found.append(
                {
                    "slice": name,
                    "rows": rows,
                    "covered": count.covered,
                    "coverage": count.covered / rows,
                    "lower": lower,
                    "upper": upper,
                    "p_value": count.deficit(self.nominal, calibration),
                }
            )
        rejected = Holm(pvalues=[item["p_value"] for item in found]).rejected(
            familywise
        )
        for item, flag in zip(found, rejected, strict=True):
            item["flagged"] = bool(flag)
        return {
            "nominal": self.nominal,
            "familywise": familywise,
            "tests": len(found),
            "skipped": skipped,
            "slices": found,
            "flagged": [item["slice"] for item in found if item["flagged"]],
        }

    def undercovered(
        self,
        labels: Sequence[Any],
        margin: float = SLICE_MARGIN,
        familywise: float = DEFAULT_FAMILYWISE,
        minimum: int = MIN_SLICE_ROWS,
        calibration: int | None = None,
    ) -> dict[str, Any]:
        """Slices whose coverage is below nominal by more than a margin.

        Each slice of at least `minimum` rows is tested against
        `nominal - margin` (one-sided exact `Binomial.deficit`, "coverage is
        at least that"), the margin fixed in advance, and Holm at
        `familywise` is applied over the whole family. A flag therefore
        says "below nominal by more than the margin"; a shortfall smaller
        than the margin is not seen. The margin does not stand in for the
        shared conformal quantile: at its boundary a binomial test of
        split-conformal rows still flags too often, so given `calibration`
        the null is the beta-binomial of a split-conformal margin at level
        `nominal - margin`.

        Args:
            labels: Slice label of each row.
            margin: Slack below nominal that is not flagged.
            familywise: Familywise error rate of the Holm step-down.
            minimum: Smallest slice that is tested.
            calibration: Calibration scores behind a split-conformal
                interval; None for independent rows.

        Returns:
            A mapping with `nominal`, `margin`, `floor` (`nominal - margin`),
            `familywise`, `tests` (the family size), `slices` (slice name to
            its `rows`, `p_value` and `flagged`) and `flagged` (the flagged
            names). Labels are compared as text.
        """
        flags = self.flags()
        names = numpy.asarray([str(label) for label in labels])
        floor = self.nominal - margin
        found: dict[str, dict[str, Any]] = {}
        for name in sorted(set(names)):
            mask = names == name
            rows = int(mask.sum())
            if rows >= minimum:
                count = Binomial(covered=int(flags[mask].sum()), rows=rows)
                found[name] = {
                    "rows": rows,
                    "p_value": count.deficit(floor, calibration),
                }
        rejected = Holm(
            pvalues=[item["p_value"] for item in found.values()]
        ).rejected(familywise)
        for item, flag in zip(found.values(), rejected, strict=True):
            item["flagged"] = bool(flag)
        return {
            "nominal": self.nominal,
            "margin": margin,
            "floor": floor,
            "familywise": familywise,
            "tests": len(found),
            "slices": found,
            "flagged": [n for n, item in found.items() if item["flagged"]],
        }

    def classwise(self, classes: Sequence[Any]) -> dict[str, dict[str, Any]]:
        """Coverage within each true class (for class-conditional sets).

        Args:
            classes: True class of each row.

        Returns:
            For each class (as text, sorted), the `summarise` of its rows,
            with zero tolerance and no widths.
        """
        flags = self.flags()
        names = numpy.asarray([str(label) for label in classes])
        return {
            name: dataclasses.replace(
                self, covered=flags[names == name]
            ).summarise(None, 0.0)
            for name in sorted(set(names))
        }

    @staticmethod
    def grade(
        summary: Mapping[str, Any],
        attested: bool = False,
        clean: bool = True,
    ) -> str:
        """Tier of a coverage claim.

        `confirmed` needs a clean held-out measurement whose lower limit
        reaches `nominal - tolerance`; the theorem's assumption is then not
        what is trusted. Without such a measurement, a named person's
        attestation that the data are exchangeable with deployment gives
        `attested`; a measured shortfall is never overridden by an
        attestation. Anything else is `unverified`.

        Args:
            summary: A `summarise` result.
            attested: Whether a named person attests that the data are
                exchangeable with deployment.
            clean: Whether the measurement comes from untouched data.

        Returns:
            One of `confirmed`, `attested` and `unverified`.
        """
        measured = bool(clean and summary.get("rows", 0) > 0)
        if measured and summary.get("meets_nominal"):
            return CONFIRMED
        if measured and not math.isnan(summary.get("coverage", math.nan)):
            return UNVERIFIED
        return ATTESTED if attested else UNVERIFIED

    def report(
        self,
        widths: numpy.ndarray | None,
        labels: Sequence[Any] | None = None,
        classes: Sequence[Any] | None = None,
        tolerance: float = DEFAULT_TOLERANCE,
        attested: bool = False,
        clean: bool = True,
    ) -> dict[str, Any]:
        """The `coverage_report.json` body for the nominal level.

        Args:
            widths: Interval widths or set sizes.
            labels: Slice label of each row, for the slice family.
            classes: True class of each row, for sets.
            tolerance: Charter tolerance below nominal (default 0.02).
            attested: A named person attests exchangeability.
            clean: Whether `covered` comes from untouched data.

        Returns:
            The marginal summary and the coverage tier, plus `by_slice` when
            `labels` is given and `by_class` when `classes` is given.
        """
        summary = self.summarise(widths, tolerance)
        found: dict[str, Any] = {
            "marginal": summary,
            "tier": self.grade(summary, attested, clean),
        }
        if labels is not None:
            found["by_slice"] = self.stratify(labels)
        if classes is not None:
            found["by_class"] = self.classwise(classes)
        logger.info(
            "coverage tier %s at nominal %s", found["tier"], self.nominal
        )
        return found
