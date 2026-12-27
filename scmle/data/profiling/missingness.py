"""Does a value being missing say something about the outcome?

A column that is missing for a reason (a test not ordered, a field customers
skip when they plan to leave) carries signal in the gap itself. Columns whose
gaps are unrelated to the target do not, and flagging them only adds noise.
Each column with enough gaps and enough values is tested on development rows:
a chi-square test for class labels, a rank test for numeric targets, with a
Bonferroni correction across columns.
"""

import dataclasses
import logging
from typing import Any
from typing import ClassVar

import numpy
import pandas
from scipy import stats

from scmle.contracts import records

logger = logging.getLogger(__name__)

MIN_MISSING_RATE = 0.02
MIN_PRESENT_ROWS = 30
MIN_MISSING_ROWS = 10
ALPHA = 0.01
MIN_EFFECT = 0.05


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Finding:
    """Association between one column's gaps and the target.

    Attributes:
        column: Column name.
        missing: Share of development rows with the value missing.
        test: Name of the statistical test used.
        p_value: Probability of an association this strong by chance.
        effect: Effect size in [0, 1] (Cramer's V or rank-biserial).
        informative: Whether the association passes both the corrected
            significance level and the minimum effect.
    """

    column: str
    missing: float
    test: str
    p_value: float
    effect: float
    informative: bool

    spelling: ClassVar[records.Spelling] = records.Spelling(
        renames={"missing_rate": "missing"}
    )
    """Field names to the stored keys; `read` gives the field names back."""

    def encode(self) -> dict[str, Any]:
        """Builds the JSON-ready record.

        Returns:
            The finding's fields as a dict, the missing rate as `missing`.
        """
        return self.spelling.write(dataclasses.asdict(self))


class Missingness:
    """Tests whether the gaps of the development rows' columns track the target.

    Attributes:
        frame: Development rows.
        target: Target aligned with `frame`.
        classification: Whether the target holds class labels.
    """

    def __init__(
        self,
        frame: pandas.DataFrame,
        target: pandas.Series,
        classification: bool,
    ) -> None:
        """Holds the rows and target every column's gaps are tested against.

        Args:
            frame: Development rows.
            target: Target aligned with `frame`.
            classification: Whether the target holds class labels.
        """
        self.frame = frame
        self.target = target
        self.classification = classification

    def chisquare(self, gaps: pandas.Series) -> tuple[str, float, float]:
        """Tests gaps against class labels with a chi-square test.

        Args:
            gaps: Boolean series, True where the value is missing.

        Returns:
            The test name, the p-value and Cramer's V (0.0 when the table
            has a single row or column).
        """
        table = pandas.crosstab(gaps, self.target)
        result = stats.chi2_contingency(table)
        size = table.to_numpy().sum()
        smaller = min(table.shape) - 1
        effect = (
            float(numpy.sqrt(result.statistic / (size * smaller)))  # pyright: ignore[reportAttributeAccessIssue]  # scipy.stats result types are untyped tuples
            if smaller
            else 0.0
        )
        return "chi-square", float(result.pvalue), effect  # pyright: ignore[reportAttributeAccessIssue]  # scipy.stats result types are untyped tuples

    def mannwhitney(self, gaps: pandas.Series) -> tuple[str, float, float]:
        """Tests gaps against a numeric target with a Mann-Whitney test.

        Args:
            gaps: Boolean series, True where the value is missing.

        Returns:
            The test name, the p-value and the absolute rank-biserial
            correlation.
        """
        missing = self.target[gaps].to_numpy(dtype=float)
        present = self.target[~gaps].to_numpy(dtype=float)
        result = stats.mannwhitneyu(missing, present, alternative="two-sided")
        statistic = result.statistic  # pyright: ignore[reportAttributeAccessIssue]  # scipy.stats result types are untyped tuples
        effect = abs(2.0 * statistic / (len(missing) * len(present)) - 1.0)
        return "mann-whitney", float(result.pvalue), float(effect)  # pyright: ignore[reportAttributeAccessIssue]  # scipy.stats result types are untyped tuples

    def assess(self, columns: list[str]) -> list[Finding]:
        """Tests every column whose gaps are numerous enough to judge.

        Args:
            columns: Feature columns to examine.

        Returns:
            One finding per examined column, most informative first.
        """
        candidates = []
        for column in columns:
            gaps = self.frame[column].isna()
            missing, present = int(gaps.sum()), int((~gaps).sum())
            if (
                missing < MIN_MISSING_ROWS
                or present < MIN_PRESENT_ROWS
                or missing / len(self.frame) < MIN_MISSING_RATE
            ):
                continue
            candidates.append((column, gaps))
        threshold = ALPHA / max(len(candidates), 1)
        logger.debug(
            "testing the gaps of %d of %d columns at %.3g",
            len(candidates),
            len(columns),
            threshold,
        )
        findings = []
        for column, gaps in candidates:
            test, value, effect = (
                self.chisquare(gaps)
                if self.classification
                else self.mannwhitney(gaps)
            )
            findings.append(
                Finding(
                    column=column,
                    missing=float(gaps.mean()),
                    test=test,
                    p_value=value,
                    effect=effect,
                    informative=bool(
                        value < threshold and effect >= MIN_EFFECT
                    ),
                )
            )
        logger.info(
            "%d of %d tested columns have informative gaps",
            sum(finding.informative for finding in findings),
            len(findings),
        )
        return sorted(
            findings, key=lambda finding: (-finding.effect, finding.column)
        )
