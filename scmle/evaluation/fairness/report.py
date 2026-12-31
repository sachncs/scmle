"""Fairness report: do outcomes differ across groups of people?

For each sensitive column the evaluation rows are split into groups and the
model's decisions and errors are compared. Binary classification reports
each group's selection, true-positive and false-positive rates and accuracy,
every one AIF360's (`ClassificationMetric` with the group as the privileged
condition), and their spread across groups (demographic parity, equal
opportunity, equalized odds and the four-fifths ratio). Regression reports
bias and error per group. The report describes differences; whether a
difference is unfair depends on the application, so it flags rather than
decides. The holistic audits of this package decide, with intervals.
"""

import abc
import logging
from typing import Any

import numpy
import pandas

from scmle.evaluation import diagnostics
from scmle.evaluation.fairness import regression
from scmle.evaluation.holistic import library

logger = logging.getLogger(__name__)

# Smallest group reported: 30 rows, the conventional size at which a
# proportion's normal approximation holds (np >= 5 at rates down to 1/6).
MIN_GROUP_ROWS = 30
# Columns an intersection needs: two, as one column has nothing to cross.
MIN_COLUMNS = 2
# Groups a disparity needs: two, the smallest comparison.
MIN_GROUPS = 2
# Bands of a numeric column: quartiles, four equal-count groups.
NUMERIC_BANDS = 4
# Distinct values above which a numeric column is banded: 12, the most
# levels a reader compares at sight (and a month's worth of codes).
MAX_LEVELS = 12
# Flagged spread of a rate or of the standardized bias: 0.10, the
# conventional tolerance of plan/research/ml_testing.md section 3.2.
PARITY_TOLERANCE = 0.10
# Flagged disparate-impact ratio: below 0.80, the EEOC four-fifths rule.
IMPACT_RATIO_FLOOR = 0.80


class Report(diagnostics.Diagnostic):
    """Group-wise outcome and error rates for the sensitive columns.

    Subclasses own one task family: `Selection` compares decisions and
    error rates of a binary classifier, `Bias` the errors of a regressor.
    """

    name = "fairness"

    def compute(self, inputs: diagnostics.Input) -> dict[str, Any]:
        """Compares decisions and errors across groups.

        Args:
            inputs: The fitted candidate and evaluation data, with
                `sensitive` naming the columns to compare across.

        Returns:
            `{"available": False, "reason": ...}` when no sensitive column
            is named. Otherwise `available` True, `columns` (the result of
            `rates` for each sensitive column, plus `intersectional` when at
            least two columns are named and the joined groups exist) and
            `flagged`, the sorted names in `columns` whose `flags` list is
            not empty.
        """
        if not inputs.sensitive:
            logger.debug("fairness skipped: no sensitive columns")
            return {"available": False, "reason": "no sensitive columns"}
        predicted = numpy.asarray(inputs.estimator.predict(inputs.features))
        truth = numpy.asarray(inputs.target)
        report = {}
        for column in inputs.sensitive:
            groups = self.groups(inputs.features[column])
            report[column] = self.rates(
                groups, truth, predicted, inputs.positive
            )
        intersections = self.intersectional(inputs.features, inputs.sensitive)
        if intersections is not None:
            report["intersectional"] = self.rates(
                intersections, truth, predicted, inputs.positive
            )
        flagged = sorted(
            column for column, body in report.items() if body["flags"]
        )
        return {"available": True, "columns": report, "flagged": flagged}

    @abc.abstractmethod
    def rates(
        self,
        groups: pandas.Series,
        truth: numpy.ndarray,
        predicted: numpy.ndarray,
        positive: Any,
    ) -> dict[str, Any]:
        """Summarizes one grouping of the evaluation rows.

        Args:
            groups: Group label of each row.
            truth: Observed labels or values.
            predicted: Predicted labels or values.
            positive: The positive class of a binary target, else None.

        Returns:
            The per-group statistics, their disparities and flags.
        """

    def groups(self, values: pandas.Series) -> pandas.Series:
        """Group labels: levels for categories, quartile bands for numbers.

        Args:
            values: One sensitive column.

        Returns:
            The group of each row as text, aligned with `values`: quartile
            bands for a numeric column with more than `MAX_LEVELS` distinct
            values, otherwise the value itself. Missing values stay missing.
        """
        if pandas.api.types.is_numeric_dtype(values) and (
            values.nunique() > MAX_LEVELS
        ):
            bands = pandas.qcut(values, NUMERIC_BANDS, duplicates="drop")
            return bands.astype(str).where(values.notna())
        return values.astype(object).where(values.notna()).astype(str)

    def intersectional(
        self, features: pandas.DataFrame, columns: tuple[str, ...]
    ) -> pandas.Series | None:
        """Builds bounded intersectional groups from every sensitive column.

        Numeric columns use the same deterministic bands as their standalone
        report. Missing values remain missing so they cannot be mistaken for
        a real group. A single sensitive column has no intersection to add.

        Args:
            features: Rows holding the sensitive columns.
            columns: The sensitive columns.

        Returns:
            For each row, the group labels of every column joined with
            ` | `, missing where any column is missing; None with fewer than
            two columns.
        """
        if len(columns) < MIN_COLUMNS:
            return None
        grouped = [self.groups(features[column]) for column in columns]
        frame = pandas.concat(grouped, axis=1)
        frame.columns = list(columns)
        valid = frame.notna().all(axis=1)
        labels = frame.astype(str).agg(" | ".join, axis=1)
        return labels.where(valid)

    def exclude(self, groups: pandas.Series) -> dict[str, int]:
        """Returns groups excluded because their cell size is too small.

        Args:
            groups: Group label of each row.

        Returns:
            The row count of each group with fewer than `MIN_GROUP_ROWS`
            rows, by group name.
        """
        return {
            str(level): int((groups == level).sum())
            for level in groups.dropna().unique()
            if int((groups == level).sum()) < MIN_GROUP_ROWS
        }

    def kept(self, groups: pandas.Series) -> list[Any]:
        """The groups large enough to report, in order of appearance.

        Args:
            groups: Group label of each row.

        Returns:
            The levels with at least `MIN_GROUP_ROWS` rows.
        """
        return [
            level
            for level in groups.dropna().unique()
            if int((groups == level).sum()) >= MIN_GROUP_ROWS
        ]


class Selection(Report):
    """Selection and error rates of a binary classifier by group, by AIF360."""

    tasks = diagnostics.BINARY_ONLY

    def rates(
        self,
        groups: pandas.Series,
        truth: numpy.ndarray,
        predicted: numpy.ndarray,
        positive: Any,
    ) -> dict[str, Any]:
        """Summarizes outcome and error rates, and their disparities, by group.

        Each group with at least `MIN_GROUP_ROWS` rows gets its row count,
        base rate, selection rate, true-positive rate, false-positive rate
        and accuracy, read from AIF360's `ClassificationMetric` with the
        group as the privileged condition.

        Args:
            groups: Group label of each row.
            truth: Observed labels.
            predicted: Predicted labels.
            positive: The positive class.

        Returns:
            The `summarise` of those per-group statistics, with the
            groups below `MIN_GROUP_ROWS` rows reported as excluded. A
            true-positive or false-positive rate with no actual positives or
            negatives in the group is None.
        """
        excluded = self.exclude(groups)
        levels = self.kept(groups)
        stats = {}
        if levels:
            present = groups.notna().to_numpy()
            index = {level: code for code, level in enumerate(levels)}
            codes = groups[present].map(index).fillna(-1)
            truths, guesses = self.datasets(
                codes,
                truth[present] == positive,
                predicted[present] == positive,
            )
            metrics = library.Library.load("aif360.metrics")
            for code, level in enumerate(levels):
                # AIF360 needs a disjoint unprivileged side; -1 (the rows of
                # the groups left out) keeps it non-empty.
                others = [
                    {"group": float(other)}
                    for other in range(-1, len(levels))
                    if other != code
                ]
                metric = metrics.ClassificationMetric(
                    truths,
                    guesses,
                    unprivileged_groups=others,
                    privileged_groups=[{"group": float(code)}],
                )
                stats[str(level)] = self.describe(metric)
        return self.summarise(stats, excluded)

    @staticmethod
    def datasets(
        codes: pandas.Series, actual: numpy.ndarray, chosen: numpy.ndarray
    ) -> tuple[Any, Any]:
        """The true and the predicted labels as AIF360 datasets.

        Args:
            codes: Group code of each row (-1 for a group left out).
            actual: Whether each row's label is the positive class.
            chosen: Whether each row is predicted positive.

        Returns:
            The truth and the prediction `BinaryLabelDataset`s.
        """
        frame = pandas.DataFrame(
            {
                "group": codes.to_numpy(dtype=float),
                "outcome": numpy.asarray(actual, dtype=float),
            }
        )
        datasets = library.Library.load("aif360.datasets")
        truths = datasets.BinaryLabelDataset(
            df=frame,
            label_names=["outcome"],
            protected_attribute_names=["group"],
            favorable_label=1.0,
            unfavorable_label=0.0,
        )
        guesses = truths.copy(deepcopy=True)
        guesses.labels = numpy.asarray(chosen, dtype=float).reshape(-1, 1)
        return truths, guesses

    @staticmethod
    def describe(metric: Any) -> dict[str, Any]:
        """One group's statistics from its AIF360 metric.

        Args:
            metric: AIF360's `ClassificationMetric` with the group as the
                privileged condition.

        Returns:
            The rows, base rate, selection rate, true-positive and
            false-positive rates (None when undefined) and accuracy.
        """
        with numpy.errstate(divide="ignore", invalid="ignore"):
            found = {
                "rows": int(metric.num_instances(privileged=True)),
                "base_rate": float(metric.base_rate(privileged=True)),
                "selection_rate": float(metric.selection_rate(privileged=True)),
                "true_positive_rate": float(
                    metric.true_positive_rate(privileged=True)
                ),
                "false_positive_rate": float(
                    metric.false_positive_rate(privileged=True)
                ),
                "accuracy": float(metric.accuracy(privileged=True)),
            }
        for key in ("true_positive_rate", "false_positive_rate"):
            if not numpy.isfinite(found[key]):
                found[key] = None
        return found

    def summarise(
        self,
        stats: dict[str, dict[str, Any]],
        excluded: dict[str, int] | None = None,
    ) -> dict[str, Any]:
        """Disparity measures and flags over the group statistics.

        Args:
            stats: Per-group statistics from `rates`.
            excluded: Row counts of the groups left out as too small.

        Returns:
            The groups, the demographic parity, equal opportunity and
            equalized odds differences, the disparate-impact ratio, the
            flags and the exclusion metadata (`excluded_groups`,
            `power_warning`). Equal opportunity and equalized odds count a
            side with no defined rate as 0.0. With fewer than two groups,
            only the groups, empty flags, a note and the metadata.
        """
        excluded = excluded or {}
        metadata = {
            "excluded_groups": excluded,
            "power_warning": bool(excluded),
        }
        if len(stats) < MIN_GROUPS:
            return {
                "groups": stats,
                "flags": [],
                "note": "fewer than two groups",
                **metadata,
            }
        selection = [g["selection_rate"] for g in stats.values()]
        true_positive = [
            g["true_positive_rate"]
            for g in stats.values()
            if g["true_positive_rate"] is not None
        ]
        false_positive = [
            g["false_positive_rate"]
            for g in stats.values()
            if g["false_positive_rate"] is not None
        ]
        parity = max(selection) - min(selection)
        opportunity = (
            max(true_positive) - min(true_positive) if true_positive else 0.0
        )
        odds = max(
            opportunity,
            max(false_positive) - min(false_positive)
            if false_positive
            else 0.0,
        )
        ratio = min(selection) / max(selection) if max(selection) > 0 else 1.0
        flags = []
        if parity > PARITY_TOLERANCE:
            flags.append(f"selection rates differ by {parity:.2f}")
        if ratio < IMPACT_RATIO_FLOOR:
            flags.append(f"disparate-impact ratio {ratio:.2f} < 0.80")
        if odds > PARITY_TOLERANCE:
            flags.append(f"error rates differ by {odds:.2f}")
        return {
            "groups": stats,
            "demographic_parity_difference": float(parity),
            "equal_opportunity_difference": float(opportunity),
            "equalized_odds_difference": float(odds),
            "disparate_impact_ratio": float(ratio),
            "flags": flags,
            **metadata,
        }


class Bias(Report):
    """Bias and error of a regressor by group.

    AIF360 gap: AIF360 has no per-group regression statistic (its
    `aif360.sklearn.metrics.difference` returns only a two-group gap), so
    each group's mean prediction, bias and RMSE are computed here; the
    bias gap between the extreme groups is AIF360's `difference`.
    """

    tasks = diagnostics.REGRESSION_ONLY

    def rates(
        self,
        groups: pandas.Series,
        truth: numpy.ndarray,
        predicted: numpy.ndarray,
        positive: Any,  # noqa: ARG002 -- shared signature with Selection.rates
    ) -> dict[str, Any]:
        """Mean prediction, bias and RMSE per group (regression).

        Args:
            groups: Group label of each row.
            truth: Observed values.
            predicted: Predicted values.
            positive: Unused: a regression has no positive class.

        Returns:
            The statistics of each group with at least `MIN_GROUP_ROWS`
            rows, the gap between the largest and smallest group bias in
            target standard deviations (AIF360's `difference` of the mean
            residual between those two groups), flags, and the exclusion
            metadata. With fewer than two groups, only the groups, empty
            flags, a note and the metadata.
        """
        error = predicted.astype(float) - truth.astype(float)
        stats = {}
        excluded = self.exclude(groups)
        for level in self.kept(groups):
            rows = (groups == level).to_numpy()
            stats[str(level)] = {
                "rows": int(rows.sum()),
                "mean_prediction": float(predicted[rows].mean()),
                "bias": float(error[rows].mean()),
                "rmse": float(numpy.sqrt(numpy.mean(error[rows] ** 2))),
            }
        if len(stats) < MIN_GROUPS:
            return {
                "groups": stats,
                "flags": [],
                "note": "fewer than two groups",
                "excluded_groups": excluded,
                "power_warning": bool(excluded),
            }
        spread = float(numpy.std(truth.astype(float))) or 1.0
        gap = self.spread(groups, stats, truth, predicted) / spread
        flags = (
            [f"bias differs by {gap:.2f} target standard deviations"]
            if gap > PARITY_TOLERANCE
            else []
        )
        return {
            "groups": stats,
            "bias_gap": float(gap),
            "flags": flags,
            "excluded_groups": excluded,
            "power_warning": bool(excluded),
        }

    @staticmethod
    def spread(
        groups: pandas.Series,
        stats: dict[str, dict[str, Any]],
        truth: numpy.ndarray,
        predicted: numpy.ndarray,
    ) -> float:
        """AIF360's mean-residual gap between the most and least biased group.

        Args:
            groups: Group label of each row.
            stats: Per-group statistics, keyed by the group as text.
            truth: Observed values.
            predicted: Predicted values.

        Returns:
            The mean residual of the most biased group minus that of the
            least biased one (`aif360.sklearn.metrics.difference`); 0.0
            when every group has the same bias.
        """
        high = max(stats, key=lambda level: stats[level]["bias"])
        low = min(stats, key=lambda level: stats[level]["bias"])
        if stats[high]["bias"] == stats[low]["bias"]:
            return 0.0
        labels = groups.astype(str).to_numpy()
        rows = (labels == high) | (labels == low)
        index = pandas.Index(
            numpy.where(labels[rows] == high, 1.0, 0.0), name="group"
        )
        fairness = library.Library.load("aif360.sklearn.metrics")
        return float(
            fairness.difference(
                regression.Residual.residual,
                pandas.Series(truth[rows].astype(float), index=index),
                predicted[rows].astype(float),
                prot_attr="group",
                priv_group=0.0,
            )
        )
