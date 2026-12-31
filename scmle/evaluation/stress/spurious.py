"""Shortcut features that held in development and broke at evaluation (I7).

A spurious feature tracks the label in the development rows and stops
tracking it later (Geirhos et al. [12], Sagawa et al. [13]). `Spurious`
finds the candidates in the data, as the columns whose association with
the label decays from the development to the evaluation rows, and then
asks whether the model relies on one: with the candidate decorrelated
from the label (its values permuted over the development rows), does the
model lose accuracy where the shortcut held?
"""

import dataclasses
import logging
import math
from typing import ClassVar

import numpy
import pandas
from scipy import stats
from sklearn import metrics

from scmle.contracts import tasks
from scmle.evaluation import diagnostics
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Association:
    """A column's folded AUC against the label, with its standard error.

    Attributes:
        area: The larger of the AUC and one minus it (0.5 is none).
        error: Its Hanley-McNeil standard error.
    """

    area: float
    error: float

    @classmethod
    def measure(
        cls, values: numpy.ndarray, truth: numpy.ndarray
    ) -> "Association | None":
        """The folded AUC of a column and its standard error.

        Hanley and McNeil (1982, Radiology 143(1): 29-36): with A the AUC
        and m, n the positives and negatives, the variance is
        (A(1 - A) + (m - 1)(Q1 - A^2) + (n - 1)(Q2 - A^2)) / (m n), with
        Q1 = A / (2 - A) and Q2 = 2 A^2 / (1 + A).

        Args:
            values: The column (missing values are left out).
            truth: Whether each row is positive.

        Returns:
            The association, None when the column has no non-missing
            value of one of the classes or is constant.
        """
        known = ~numpy.isnan(values)
        drawn, seen = truth[known], values[known]
        positives, negatives = int(drawn.sum()), int((~drawn).sum())
        if not positives or not negatives or numpy.ptp(seen) == 0:
            return None
        auc = float(metrics.roc_auc_score(drawn, seen))
        area = max(auc, 1.0 - auc)
        first = area / (2.0 - area)
        second = 2.0 * area**2 / (1.0 + area)
        variance = (
            area * (1.0 - area)
            + (positives - 1) * (first - area**2)
            + (negatives - 1) * (second - area**2)
        ) / (positives * negatives)
        return cls(area=area, error=math.sqrt(max(variance, 0.0)))

    def decay(self, later: "Association") -> float:
        """The one-sided p-value that the association fell.

        The two sets of rows are independent samples, so the difference of
        the areas has the sum of their variances.

        Args:
            later: The association on the evaluation rows.

        Returns:
            P(Z >= (this area - later area) / standard error).
        """
        spread = math.hypot(self.error, later.error)
        if spread == 0.0:
            return 0.0 if self.area > later.area else 1.0
        return float(stats.norm.sf((self.area - later.area) / spread))


class Spurious(probe.Probe):
    """I7: a decayed shortcut the model relies on.

    The numeric columns are ranked by their folded AUC against the label
    on the development rows and the top `columns` are screened: a column
    is a candidate when its association decays to the evaluation rows with
    a one-sided p-value below `alpha` over the number screened
    (Bonferroni; `Association.decay`). For each candidate, its values are
    permuted over the development rows and the model's correct and wrong
    predictions there are compared with McNemar's exact one-sided test
    (rows it got right and now gets wrong against the reverse). The
    statistic is the smallest Bonferroni-adjusted McNemar p-value over the
    candidates, held to `alpha`; with no candidate the test passes and
    says so. Opt-in group `shift`. Catalogue id I7, references [12] [13]
    of ml_testing.md.

    Attributes:
        columns: Most columns screened, 10. Derivation: a shortcut strong
            enough to rely on is among the most label-associated columns
            of the development rows; ten keeps the Bonferroni factor of
            the screen at 10.
        alpha: Floor on the adjusted p-values, 0.05. Derivation: the
            per-test size of ml_testing.md section 0.
    """

    name = "shift_spurious"
    ids = ("I7",)
    axis = verdict.Axis.SHIFT
    cost = verdict.Cost.MID
    citations = ("[12]", "[13]")
    tasks = frozenset({tasks.Task.BINARY})
    columns: ClassVar[int] = 10
    alpha: ClassVar[float] = 0.05
    passes = 2.0

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Screens for decayed columns and tests the model's reliance.

        Args:
            inputs: The candidate with its development rows and labels.

        Returns:
            Fail when the model relies on a decayed candidate, pass
            otherwise (also with no candidate); unassessable without
            development rows and labels or without a numeric column;
            truncated when the deadline cut the reliance tests.
        """
        reference, labels = inputs.reference, inputs.labels
        if reference is None or labels is None:
            return self.refuse("no development rows and labels to compare")
        names = [
            c
            for c in inputs.plan.numeric
            if c in inputs.features.columns and c in reference.columns
        ]
        if not names:
            return self.refuse("no numeric column to screen")
        before = (labels == inputs.positive).to_numpy()
        after = (inputs.target == inputs.positive).to_numpy()
        candidates, screened = self.screen(
            inputs, reference, names, before, after
        )
        detail: dict[str, object] = {
            "screened": screened,
            "candidates": sorted(candidates),
        }
        if not candidates:
            return self.issue(
                verdict.Status.PASS,
                threshold=verdict.Floor(name="alpha", value=self.alpha),
                detail=detail,
            )
        right = self.correct(inputs, reference, labels)
        rng = numpy.random.default_rng(inputs.seed)
        pvalues: dict[str, float] = {}
        drops: dict[str, float] = {}
        for done, column in enumerate(sorted(candidates)):
            late = self.cutoff(
                inputs, done=done, planned=len(candidates), detail=detail
            )
            if late is not None:
                return late
            moved = reference.copy()
            moved[column] = rng.permutation(moved[column].to_numpy())
            broken = self.correct(inputs, moved, labels)
            lost = int((right & ~broken).sum())
            gained = int((~right & broken).sum())
            raw = (
                stats.binomtest(lost, lost + gained, 0.5, "greater").pvalue
                if lost + gained
                else 1.0
            )
            pvalues[column] = min(1.0, float(raw) * len(candidates))
            drops[column] = float(right.mean() - broken.mean())
        smallest = min(pvalues.values())
        return self.decide(
            probe.Interval(estimate=smallest, low=smallest, high=smallest),
            verdict.Floor(name="alpha", value=self.alpha),
            {**detail, "pvalues": pvalues, "drops": drops},
        )

    def screen(
        self,
        inputs: diagnostics.Input,
        reference: pandas.DataFrame,
        names: list[str],
        before: numpy.ndarray,
        after: numpy.ndarray,
    ) -> tuple[list[str], int]:
        """The columns whose label association decayed.

        Args:
            inputs: The evaluation rows.
            reference: The development rows.
            names: The numeric columns both hold.
            before: Whether each development row is positive.
            after: Whether each evaluation row is positive.

        Returns:
            The candidates and how many columns were screened.
        """
        found: dict[str, tuple[Association, Association]] = {}
        for column in names:
            first = Association.measure(
                pandas.to_numeric(reference[column], errors="coerce").to_numpy(
                    dtype=float
                ),
                before,
            )
            second = Association.measure(
                pandas.to_numeric(
                    inputs.features[column], errors="coerce"
                ).to_numpy(dtype=float),
                after,
            )
            if first is not None and second is not None:
                found[column] = (first, second)
        ranked = sorted(found, key=lambda c: -found[c][0].area)[: self.columns]
        level = self.alpha / max(len(ranked), 1)
        candidates = [
            c for c in ranked if found[c][0].decay(found[c][1]) < level
        ]
        return candidates, len(ranked)

    @staticmethod
    def correct(
        inputs: diagnostics.Input,
        frame: pandas.DataFrame,
        labels: pandas.Series,
    ) -> numpy.ndarray:
        """Whether the model predicts each row's label.

        Args:
            inputs: The candidate.
            frame: The rows.
            labels: Their labels.

        Returns:
            One boolean per row.
        """
        return (
            numpy.asarray(inputs.estimator.predict(frame)) == labels.to_numpy()
        )
