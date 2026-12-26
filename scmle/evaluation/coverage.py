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
that beta-binomial (`deficit`); Holm stays familywise-valid under any
dependence between the slice tests (Holm 1979).

The slice flag changes a decision, so its false-flag rate and its recall by
slice size are certificates (`uncertainty_certify.py`). Below the smallest
certified size a flag is descriptive.
"""

from collections.abc import Mapping
from collections.abc import Sequence
import math
from typing import Any

import numpy
from scipy import stats

from scmle.contracts import errors

DEFAULT_TOLERANCE = 0.02
DEFAULT_FAMILYWISE = 0.05
SLICE_MARGIN = 0.05
MIN_SLICE_ROWS = 30
CONFIRMED = "confirmed"
ATTESTED = "attested"
UNVERIFIED = "unverified"


def clopper_pearson(
    covered: int, rows: int, level: float = 0.95
) -> tuple[float, float]:
    """Exact two-sided binomial interval for a covered share.

    Args:
        covered: Number of rows inside their interval or set.
        rows: Number of rows scored.
        level: Confidence level in (0, 1).

    Returns:
        Lower and upper limits; `(0, 1)` when `rows` is zero.

    Raises:
        ValueError: For counts that are not `0 <= covered <= rows`, or a
            level outside (0, 1).
    """
    if not 0 <= covered <= rows:
        raise errors.InputError("need 0 <= covered <= rows")
    if not 0.0 < level < 1.0:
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


def stepdown(p_values: Sequence[float], alpha: float) -> list[bool]:
    """Holm step-down: which hypotheses are rejected at familywise `alpha`.

    Args:
        p_values: One p-value per hypothesis.
        alpha: Familywise error rate, in (0, 1).

    Returns:
        One flag per hypothesis, in input order: True if it is rejected.
    """
    count = len(p_values)
    order = numpy.argsort(numpy.asarray(p_values, dtype=float), kind="stable")
    rejected = [False] * count
    for step, index in enumerate(order):
        if p_values[int(index)] <= alpha / (count - step):
            rejected[int(index)] = True
        else:
            break
    return rejected


def deficit(
    covered: int, rows: int, nominal: float, calibration: int | None = None
) -> float:
    """One-sided exact p-value for "coverage is below nominal".

    Without `calibration` the null is that each row is covered
    independently with probability at least `nominal` (binomial). With it,
    the rows were scored by a split-conformal interval at level `nominal`
    from `calibration` continuous scores, so their common coverage is
    `Beta(k, n + 1 - k)`, `k = ceil((n + 1) nominal)` (the module's note),
    and the count is beta-binomial. A small value says the interval or set
    under-covers.

    Args:
        covered: Number of rows inside their interval or set.
        rows: Number of rows scored.
        nominal: The requested coverage.
        calibration: Calibration scores behind the split-conformal margin,
            or None for independent rows.

    Returns:
        The probability of at most `covered` hits in `rows` rows under the
        null; 1.0 when `rows` is zero. When `k` exceeds `calibration` the
        margin is infinite and every row is covered, so the value is 0
        unless every row is.
    """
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


def summarise(
    covered: numpy.ndarray,
    widths: numpy.ndarray | None = None,
    nominal: float = 0.9,
    tolerance: float = DEFAULT_TOLERANCE,
    level: float = 0.95,
) -> dict[str, Any]:
    """Marginal coverage with its exact interval.

    Args:
        covered: Boolean array, one entry per scored row.
        widths: Interval widths (or set sizes), for the mean; the mean is
            None when this is None or empty, or any width is infinite.
        nominal: The requested coverage.
        tolerance: Slack below nominal that still counts as met.
        level: Confidence level of the interval.

    Returns:
        A mapping with `nominal`, `rows`, `covered` (the count), `coverage`
        (the observed share, NaN with no rows), the Clopper-Pearson `lower`
        and `upper` limits, `level`, `tolerance`, `mean_width` and
        `meets_nominal` (whether the lower limit reaches
        `nominal - tolerance`; False with no rows).
    """
    flags = numpy.asarray(covered, dtype=bool)
    rows = int(flags.size)
    hits = int(flags.sum())
    lower, upper = clopper_pearson(hits, rows, level)
    mean_width = None
    if widths is not None and len(widths):
        finite = numpy.asarray(widths, dtype=float)
        mean_width = None if numpy.isinf(finite).any() else float(finite.mean())
    return {
        "nominal": nominal,
        "rows": rows,
        "covered": hits,
        "coverage": hits / rows if rows else float("nan"),
        "lower": lower,
        "upper": upper,
        "level": level,
        "tolerance": tolerance,
        "mean_width": mean_width,
        "meets_nominal": bool(rows and lower >= nominal - tolerance),
    }


def stratify(
    covered: numpy.ndarray,
    labels: Sequence[Any],
    nominal: float = 0.9,
    familywise: float = DEFAULT_FAMILYWISE,
    min_rows: int = MIN_SLICE_ROWS,
    level: float = 0.95,
    calibration: int | None = None,
) -> dict[str, Any]:
    """Coverage by slice with a Holm-corrected under-coverage flag.

    The slice family is every level of `labels` with at least `min_rows`
    rows; fix it before the test rows are read. Slices below `min_rows` are
    counted in `skipped` and never tested. Each slice is tested with
    `deficit`: binomial for independent rows, beta-binomial given the
    calibration size of a split-conformal interval, whose shared quantile
    makes a binomial test flag too often.

    Args:
        covered: Boolean array, one entry per scored row.
        labels: Slice label of each row.
        nominal: The requested coverage.
        familywise: Familywise error rate of the Holm step-down.
        min_rows: Smallest slice that is tested.
        level: Confidence level of each reported interval.
        calibration: Calibration scores behind a split-conformal interval
            at level `nominal`; None for independent rows.

    Returns:
        A mapping with `nominal`, `familywise`, `tests` (the family size),
        `skipped`, `slices` (a list of records with `slice`, `rows`,
        `covered`, `coverage`, `lower`, `upper`, `p_value` and `flagged`,
        in sorted label order) and `flagged` (the flagged slice names).
        Labels are compared as text.
    """
    flags = numpy.asarray(covered, dtype=bool)
    names = numpy.asarray([str(label) for label in labels])
    found: list[dict[str, Any]] = []
    skipped = 0
    for name in sorted(set(names)):
        mask = names == name
        rows = int(mask.sum())
        if rows < min_rows:
            skipped += 1
            continue
        hits = int(flags[mask].sum())
        lower, upper = clopper_pearson(hits, rows, level)
        found.append(
            {
                "slice": name,
                "rows": rows,
                "covered": hits,
                "coverage": hits / rows,
                "lower": lower,
                "upper": upper,
                "p_value": deficit(hits, rows, nominal, calibration),
            }
        )
    rejected = stepdown([item["p_value"] for item in found], familywise)
    for item, flag in zip(found, rejected, strict=True):
        item["flagged"] = bool(flag)
    return {
        "nominal": nominal,
        "familywise": familywise,
        "tests": len(found),
        "skipped": skipped,
        "slices": found,
        "flagged": [item["slice"] for item in found if item["flagged"]],
    }


def undercovered(
    covered: numpy.ndarray,
    labels: Sequence[Any],
    nominal: float = 0.9,
    margin: float = SLICE_MARGIN,
    familywise: float = DEFAULT_FAMILYWISE,
    min_rows: int = MIN_SLICE_ROWS,
    calibration: int | None = None,
) -> dict[str, Any]:
    """Slices whose coverage is below nominal by more than a fixed margin.

    Each slice of at least `min_rows` rows is tested against
    `nominal - margin` (one-sided exact `deficit`, "coverage is at least
    that"), the margin fixed in advance, and Holm at `familywise` is
    applied over the whole family. A flag therefore says "below nominal by
    more than the margin"; a shortfall smaller than the margin is not seen.
    The margin does not stand in for the shared conformal quantile: at its
    boundary a binomial test of split-conformal rows still flags too often,
    so given `calibration` the null is the beta-binomial of a split-conformal
    margin at level `nominal - margin`.

    Args:
        covered: Boolean array, one entry per scored row.
        labels: Slice label of each row.
        nominal: The requested coverage.
        margin: Slack below nominal that is not flagged.
        familywise: Familywise error rate of the Holm step-down.
        min_rows: Smallest slice that is tested.
        calibration: Calibration scores behind a split-conformal interval;
            None for independent rows.

    Returns:
        A mapping with `nominal`, `margin`, `floor` (`nominal - margin`),
        `familywise`, `tests` (the family size), `slices` (slice name to
        its `rows`, `p_value` and `flagged`) and `flagged` (the flagged
        names). Labels are compared as text.
    """
    flags = numpy.asarray(covered, dtype=bool)
    names = numpy.asarray([str(label) for label in labels])
    floor = nominal - margin
    found: dict[str, dict[str, Any]] = {}
    for name in sorted(set(names)):
        mask = names == name
        rows = int(mask.sum())
        if rows >= min_rows:
            found[name] = {
                "rows": rows,
                "p_value": deficit(
                    int(flags[mask].sum()), rows, floor, calibration
                ),
            }
    rejected = stepdown(
        [item["p_value"] for item in found.values()], familywise
    )
    for item, flag in zip(found.values(), rejected, strict=True):
        item["flagged"] = bool(flag)
    return {
        "nominal": nominal,
        "margin": margin,
        "floor": floor,
        "familywise": familywise,
        "tests": len(found),
        "slices": found,
        "flagged": [name for name, item in found.items() if item["flagged"]],
    }


def classwise(
    covered: numpy.ndarray,
    true_labels: Sequence[Any],
    nominal: float = 0.9,
    level: float = 0.95,
) -> dict[str, dict[str, Any]]:
    """Coverage within each true class (for class-conditional sets).

    Args:
        covered: Boolean array, one entry per scored row.
        true_labels: True class of each row.
        nominal: The requested coverage.
        level: Confidence level of each interval.

    Returns:
        For each class (as text, sorted), the `summarise` of its
        rows, with zero tolerance and no widths.
    """
    flags = numpy.asarray(covered, dtype=bool)
    names = numpy.asarray([str(label) for label in true_labels])
    return {
        name: summarise(flags[names == name], None, nominal, 0.0, level)
        for name in sorted(set(names))
    }


def grade(
    summary: Mapping[str, Any],
    attested_exchangeable: bool = False,
    clean_holdout: bool = True,
) -> str:
    """Tier of a coverage claim.

    `confirmed` needs a clean held-out measurement whose lower limit reaches
    `nominal - tolerance`; the theorem's assumption is then not what is
    trusted. Without such a measurement, a named person's attestation that
    the data are exchangeable with deployment gives `attested`; a measured
    shortfall is never overridden by an attestation. Anything else is
    `unverified`.

    Args:
        summary: A `summarise` result.
        attested_exchangeable: Whether a named person attests that the data
            are exchangeable with deployment.
        clean_holdout: Whether the measurement comes from untouched data.

    Returns:
        One of `confirmed`, `attested` and `unverified`.
    """
    measured = bool(clean_holdout and summary.get("rows", 0) > 0)
    if measured and summary.get("meets_nominal"):
        return CONFIRMED
    if measured and not math.isnan(summary.get("coverage", math.nan)):
        return UNVERIFIED
    return ATTESTED if attested_exchangeable else UNVERIFIED


def report(
    covered: numpy.ndarray,
    widths: numpy.ndarray | None,
    nominal: float,
    labels: Sequence[Any] | None = None,
    true_classes: Sequence[Any] | None = None,
    tolerance: float = DEFAULT_TOLERANCE,
    attested_exchangeable: bool = False,
    clean_holdout: bool = True,
) -> dict[str, Any]:
    """The `coverage_report.json` body for one nominal level.

    Args:
        covered: Boolean array over the held-out rows (read once).
        widths: Interval widths or set sizes.
        nominal: The requested coverage.
        labels: Slice label of each row, for the slice family.
        true_classes: True class of each row, for sets.
        tolerance: Charter tolerance below nominal (default 0.02).
        attested_exchangeable: A named person attests exchangeability.
        clean_holdout: Whether `covered` comes from untouched data.

    Returns:
        The marginal summary and the coverage tier, plus `by_slice` when
        `labels` is given and `by_class` when `true_classes` is given.
    """
    summary = summarise(covered, widths, nominal, tolerance)
    report: dict[str, Any] = {
        "marginal": summary,
        "tier": grade(summary, attested_exchangeable, clean_holdout),
    }
    if labels is not None:
        report["by_slice"] = stratify(covered, labels, nominal)
    if true_classes is not None:
        report["by_class"] = classwise(covered, true_classes, nominal)
    return report
