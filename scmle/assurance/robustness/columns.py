"""Per-column shift tests between the exploration set and a reference.

Kolmogorov-Smirnov for numeric columns and chi-square for categorical ones,
with Benjamini-Hochberg adjustment over the family of shared columns. The
column tests describe where a shift sits; they never gate a run, so the
certificates of the overall tests in `shift` do not cover them.
"""

import dataclasses
import logging
import math
from typing import Any

import pandas
from scipy import stats

logger = logging.getLogger(__name__)

LOW_EXPECTED = 5.0
MIN_CATEGORIES = 2


@dataclasses.dataclass(frozen=True, slots=True)
class Drift:
    """One column compared between the sample and the reference.

    Attributes:
        column: Column name.
        kind: `numeric` (Kolmogorov-Smirnov) or `categorical` (chi-square).
        statistic: KS distance or chi-square statistic.
        p_value: Unadjusted p-value.
        adjusted_p_value: Benjamini-Hochberg adjusted over all columns.
        effect: KS distance or Cramer's V.
        rejected: Whether the adjusted p-value is at most the level.
        sparse: True when a chi-square expected count is below 5, which
            makes the approximation poor; written as `sparse`.
    """

    column: str
    kind: str
    statistic: float
    p_value: float
    adjusted_p_value: float
    effect: float
    rejected: bool
    sparse: bool = False

    def encode(self) -> dict[str, Any]:
        """Converts the record to a JSON-ready dictionary.

        Returns:
            The fields by name; version 1 spelled `sparse` as `low_counts`.
        """
        return dataclasses.asdict(self)

    @staticmethod
    def contrast(
        left: pandas.Series, right: pandas.Series
    ) -> tuple[float, float, float, bool]:
        """Tests whether two samples share one categorical distribution.

        Args:
            left: The sample values.
            right: The reference values.

        Returns:
            (chi-square statistic, p-value, Cramer's V capped at 1, flag that
            is True when an expected count is below `LOW_EXPECTED`). With
            fewer than two distinct levels the result is (0, 1, 0, False).
        """
        table = pandas.concat(
            [
                left.astype(str).value_counts(),
                right.astype(str).value_counts(),
            ],
            axis=1,
            sort=True,
        ).fillna(0.0)
        counts = table.to_numpy(dtype=float).T
        if counts.shape[1] < MIN_CATEGORIES:
            return 0.0, 1.0, 0.0, False
        result = stats.chi2_contingency(counts, correction=False)
        total = float(counts.sum())
        v = math.sqrt(float(result.statistic) / total) if total > 0 else 0.0  # pyright: ignore[reportAttributeAccessIssue]  # scipy.stats result types are untyped tuples
        return (
            float(result.statistic),  # pyright: ignore[reportAttributeAccessIssue]  # scipy.stats result types are untyped tuples
            float(result.pvalue),  # pyright: ignore[reportAttributeAccessIssue]  # scipy.stats result types are untyped tuples
            min(v, 1.0),
            bool((result.expected_freq < LOW_EXPECTED).any()),  # pyright: ignore[reportAttributeAccessIssue]  # scipy.stats result types are untyped tuples
        )

    @staticmethod
    def test(
        name: str, left: pandas.Series, right: pandas.Series
    ) -> tuple[str, str, float, float, float, bool]:
        """Tests one shared column with the test its type calls for.

        Args:
            name: Column name.
            left: The sample values.
            right: The reference values.

        Returns:
            (column, kind, statistic, p-value, effect, sparse flag). A
            numeric column empty on either side gets p = 1.
        """
        numeric = pandas.api.types.is_numeric_dtype(
            left
        ) and not pandas.api.types.is_bool_dtype(left)
        if not numeric:
            statistic, p, v, low = Drift.contrast(left, right)
            return name, "categorical", statistic, p, v, low
        a, b = left.dropna(), right.dropna()
        if len(a) == 0 or len(b) == 0:
            return name, "numeric", 0.0, 1.0, 0.0, False
        result = stats.ks_2samp(a, b)
        return (
            name,
            "numeric",
            float(result.statistic),  # pyright: ignore[reportAttributeAccessIssue]  # scipy.stats result types are untyped tuples
            float(result.pvalue),  # pyright: ignore[reportAttributeAccessIssue]  # scipy.stats result types are untyped tuples
            float(result.statistic),  # pyright: ignore[reportAttributeAccessIssue]  # scipy.stats result types are untyped tuples
            False,
        )

    @classmethod
    def compare(
        cls,
        sample: pandas.DataFrame,
        reference: pandas.DataFrame,
        alpha: float,
    ) -> tuple["Drift", ...]:
        """KS or chi-square per shared column, adjusted by Benjamini-Hochberg.

        Args:
            sample: Exploration rows.
            reference: Deployment sample.
            alpha: Level applied to the adjusted p-values.

        Returns:
            One record per shared column, in column order. Columns that are
            empty on either side get p = 1.
        """
        rows = [
            cls.test(str(name), sample[name], reference[name])
            for name in sample.columns
            if name in reference.columns
        ]
        if not rows:
            return ()
        adjusted = stats.false_discovery_control(
            [r[3] for r in rows], method="bh"
        )
        return tuple(
            cls(
                column=name,
                kind=kind,
                statistic=statistic,
                p_value=p,
                adjusted_p_value=float(q),
                effect=effect,
                rejected=bool(q <= alpha),
                sparse=low,
            )
            for (name, kind, statistic, p, effect, low), q in zip(
                rows, adjusted, strict=True
            )
        )


__all__ = [
    "LOW_EXPECTED",
    "MIN_CATEGORIES",
    "Drift",
]
