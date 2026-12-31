"""Covariate drift between the development rows and newer rows.

Three tests of plan/research/ml_testing.md section 2.9:

* `Features` (I1): one two-sample test per input column (Kolmogorov-
  Smirnov for numeric columns, chi-square on level counts for categorical
  ones), corrected across the columns by Benjamini-Hochberg, since naming
  the drifted features is the goal (section 0, multiplicity).
* `Domain` (I1, multivariate): the out-of-fold AUC of a classifier that
  tells development rows from evaluation rows (`shift.Adversary`), with a
  rank-sum p-value of the out-of-fold scores.
* `Serving` (I11): the per-feature test run on a serving log instead of
  the evaluation rows, and the logged predictions replayed through the
  fitted model; any mismatch beyond float tolerance is training-serving
  skew.

`Family` holds the Holm and Benjamini-Hochberg adjustments other holistic
tests share.
"""

from collections.abc import Sequence
import dataclasses
import logging
from typing import Any
from typing import ClassVar

import numpy
import pandas
from scipy import stats
from sklearn import ensemble
from sklearn import metrics
from sklearn import model_selection

from scmle.contracts import errors
from scmle.evaluation import diagnostics
from scmle.evaluation import shift
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Family:
    """A family of p-values and its multiplicity adjustments.

    Attributes:
        pvalues: One p-value per hypothesis.
    """

    pvalues: Sequence[float] | numpy.ndarray

    def holm(self) -> numpy.ndarray:
        """Holm step-down adjusted p-values (familywise error).

        Returns:
            One adjusted p-value per hypothesis, in input order.
        """
        values = numpy.asarray(self.pvalues, dtype=float)
        count = len(values)
        if not count:
            return values
        order = numpy.argsort(values, kind="stable")
        scaled = values[order] * (count - numpy.arange(count))
        adjusted = numpy.empty(count)
        adjusted[order] = numpy.minimum(numpy.maximum.accumulate(scaled), 1.0)
        return adjusted

    def bh(self) -> numpy.ndarray:
        """Benjamini-Hochberg adjusted p-values (false discovery rate).

        Returns:
            One adjusted p-value per hypothesis, in input order.
        """
        values = numpy.asarray(self.pvalues, dtype=float)
        if not len(values):
            return values
        return numpy.asarray(stats.false_discovery_control(values, method="bh"))


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Test:
    """One column's two-sample test.

    Attributes:
        feature: The column.
        statistic: The test statistic (KS distance or chi-square).
        pvalue: Its p-value.
    """

    feature: str
    statistic: float
    pvalue: float


class Features(probe.Probe):
    """I1: per-feature drift tests with a Benjamini-Hochberg correction.

    Numeric input columns are compared by the two-sample Kolmogorov-
    Smirnov test, categorical ones by the chi-square test of their level
    counts. Drift is declared when the smallest adjusted p-value is below
    `alpha`; the most drifted features are named (by column, never by
    value). Cites [168] (failing loudly: shift detection) and [9].

    Attributes:
        alpha: The false discovery rate of the family, 0.05 (ml_testing.md
            section 0, the per-test size).
        top: Features named in the report, 5 (as `shift.TOP_FEATURES`).
        fewest: Fewest non-missing values a side needs for a test, 2 (a
            two-sample test of one value is undefined).
    """

    name = "drift_features"
    ids = ("I1",)
    axis = verdict.Axis.SHIFT
    cost = verdict.Cost.CHEAP
    citations = ("[168]", "[9]")
    family = "drift"
    correction = verdict.Correction.BH
    passes = 0.0
    rowcost = 2e-6
    alpha: ClassVar[float] = 0.05
    top: ClassVar[int] = 5
    fewest: ClassVar[int] = 2

    def frame(self, inputs: diagnostics.Input) -> pandas.DataFrame | None:
        """The newer rows compared with the development rows.

        Args:
            inputs: The evaluation data.

        Returns:
            The evaluation features.
        """
        return inputs.features

    def numeric(self, old: pandas.Series, new: pandas.Series) -> Test | None:
        """Kolmogorov-Smirnov test of one numeric column.

        Args:
            old: The development values.
            new: The newer values.

        Returns:
            The test, or None when a side has too few values.
        """
        first = pandas.to_numeric(old, errors="coerce").dropna()
        second = pandas.to_numeric(new, errors="coerce").dropna()
        if min(len(first), len(second)) < self.fewest:
            return None
        found = stats.ks_2samp(
            first.to_numpy(), second.to_numpy(), method="asymp"
        )
        return Test(
            feature=str(old.name),
            statistic=float(found.statistic),  # pyright: ignore[reportAttributeAccessIssue]  # scipy.stats result types are untyped tuples
            pvalue=float(found.pvalue),  # pyright: ignore[reportAttributeAccessIssue]  # scipy.stats result types are untyped tuples
        )

    def categorical(
        self, old: pandas.Series, new: pandas.Series
    ) -> Test | None:
        """Chi-square test of one categorical column's level counts.

        Args:
            old: The development values.
            new: The newer values.

        Returns:
            The test, or None when a side has too few values or there is a
            single level.
        """
        first, second = old.dropna().astype(str), new.dropna().astype(str)
        if min(len(first), len(second)) < self.fewest:
            return None
        table = pandas.concat(
            [first.value_counts(), second.value_counts()], axis=1
        ).fillna(0)
        if len(table) < self.fewest:
            return None
        found = stats.chi2_contingency(table.to_numpy())
        return Test(
            feature=str(old.name),
            statistic=float(found.statistic),  # pyright: ignore[reportAttributeAccessIssue]  # scipy.stats result types are untyped tuples
            pvalue=float(found.pvalue),  # pyright: ignore[reportAttributeAccessIssue]  # scipy.stats result types are untyped tuples
        )

    def scan(
        self, inputs: diagnostics.Input, frame: pandas.DataFrame
    ) -> tuple[list[Test], verdict.Verdict | None]:
        """Tests every input column, checking the deadline between them.

        Args:
            inputs: The evaluation data, with the development rows.
            frame: The newer rows.

        Returns:
            The tests that could run, and a truncated verdict when the
            deadline came first (else None).
        """
        reference = inputs.reference
        if reference is None:
            raise errors.ScmleError("a drift scan needs development rows")
        sourced = [c for c in inputs.plan.sourced if c in frame]
        numeric = [c for c in inputs.plan.numeric if c in sourced]
        categorical = [c for c in inputs.plan.categorical if c in sourced]
        planned = len(numeric) + len(categorical)
        found: list[Test | None] = []
        cut = None
        for column in numeric:
            cut = cut or self.cutoff(inputs, done=len(found), planned=planned)
            if cut is None:
                found.append(self.numeric(reference[column], frame[column]))
        for column in categorical:
            cut = cut or self.cutoff(inputs, done=len(found), planned=planned)
            if cut is None:
                found.append(self.categorical(reference[column], frame[column]))
        return [test for test in found if test is not None], cut

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Tests every input column and corrects across them.

        Args:
            inputs: The evaluation data, with the development rows.

        Returns:
            The verdict on the smallest adjusted p-value against `alpha`.
        """
        frame = self.frame(inputs)
        if inputs.reference is None:
            return self.refuse("no development rows to compare with")
        if frame is None:
            return self.refuse("no rows to compare with the development rows")
        found, cut = self.scan(inputs, frame)
        if cut is not None:
            return cut
        if not found:
            return self.refuse("no input column has values on both sides")
        adjusted = Family(pvalues=[test.pvalue for test in found]).bh()
        order = numpy.lexsort(
            (-numpy.array([t.statistic for t in found]), adjusted)
        )
        named = [
            {
                "feature": found[k].feature,
                "statistic": found[k].statistic,
                "pvalue": found[k].pvalue,
                "adjusted": float(adjusted[k]),
            }
            for k in order[: self.top]
        ]
        smallest = float(adjusted.min())
        drifted = [found[k].feature for k in order if adjusted[k] < self.alpha]
        logger.debug(
            "%s: %d of %d columns drifted", self.name, len(drifted), len(found)
        )
        return self.decide(
            probe.Interval(estimate=smallest, low=smallest, high=smallest),
            verdict.Floor(name="alpha", value=self.alpha),
            {"tests": len(found), "drifted": drifted, "top": named},
        )


class Domain(probe.Probe):
    """I1 (multivariate): can a classifier tell old rows from new rows?

    The out-of-fold AUC of `shift.Adversary`'s boosted classifier on the
    capped samples, with the one-sided rank-sum p-value of the out-of-fold
    scores of evaluation rows over development rows (the permutation test
    of the AUC with the scores held fixed; out-of-fold scores keep it
    honest, and out-of-fold anti-learning under no shift makes it
    conservative). Drift is declared when p is below `alpha`. Cites [168]
    and [9].

    Attributes:
        alpha: Size of the test, 0.05 (ml_testing.md section 0).
    """

    name = "drift_domain"
    ids = ("I1",)
    axis = verdict.Axis.SHIFT
    cost = verdict.Cost.CHEAP
    citations = ("[168]", "[9]")
    family = "drift"
    units = shift.FOLDS
    alpha: ClassVar[float] = 0.05

    def estimate(self, inputs: diagnostics.Input) -> float:
        """Predicts the seconds of the cross-validated classifier.

        Args:
            inputs: Evaluation data, with the reference rows attached.

        Returns:
            `shift.Adversary`'s fitted cost model.
        """
        return shift.Adversary().estimate(inputs)

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Cross-validates the domain classifier and tests its AUC.

        Args:
            inputs: The evaluation data, with the development rows.

        Returns:
            The verdict on the rank-sum p-value against `alpha`.
        """
        reference = inputs.reference
        if reference is None:
            return self.refuse("no development rows to compare with")
        adversary = shift.Adversary()
        columns = list(inputs.plan.sourced)
        rng = numpy.random.default_rng(inputs.seed)
        old = adversary.sample(reference[columns], rng)
        new = adversary.sample(inputs.features[columns], rng)
        encoded = adversary.encode(
            pandas.concat([old, new], ignore_index=True), inputs
        )
        labels = numpy.r_[numpy.zeros(len(old)), numpy.ones(len(new))]
        model = ensemble.HistGradientBoostingClassifier(
            max_iter=60, random_state=inputs.seed
        )
        splitter = model_selection.StratifiedKFold(
            shift.FOLDS, shuffle=True, random_state=inputs.seed
        )
        scores = numpy.zeros(len(labels))
        for done, (train, test) in enumerate(splitter.split(encoded, labels)):
            cut = self.cutoff(inputs, done=done, planned=shift.FOLDS)
            if cut is not None:
                return cut
            scores[test] = adversary.fold(model, encoded, labels, train, test)
        auc = float(metrics.roc_auc_score(labels, scores))
        pvalue = float(
            stats.mannwhitneyu(
                scores[labels == 1], scores[labels == 0], alternative="greater"
            ).pvalue  # pyright: ignore[reportAttributeAccessIssue]  # scipy.stats result types are untyped tuples
        )
        detail = {
            "auc": auc,
            "rows": {"reference": len(old), "evaluation": len(new)},
            "shifted": adversary.rank(old, new, inputs),
        }
        return self.decide(
            probe.Interval(estimate=pvalue, low=pvalue, high=pvalue),
            verdict.Floor(name="alpha", value=self.alpha),
            detail,
        )


class Serving(Features):
    """I11: drift and training-serving skew in a serving log.

    The log's feature columns are tested against the development rows as
    in `Features`; when the log keeps the served prediction in `column`,
    the logged requests are replayed through the fitted model and the
    share whose replayed prediction differs (beyond float tolerance) is
    held to `skew` by its exact interval. Any mismatch fails: the
    serving path computed a feature differently from the training path.
    Cites [28] and [2].

    Attributes:
        skew: Ceiling on the mismatched share, 0.0 (ml_testing.md 2.9:
            fail on any mismatch beyond tolerance).
        tolerance: Relative tolerance of a numeric prediction, 1e-8 (as
            acceptance.toml `reference_rel_tol`: float64 statistics
            computed in another order agree to about 1e-12).
    """

    name = "drift_serving"
    ids = ("I11",)
    citations = ("[28]", "[2]")
    family = "drift-serving"
    passes = 1.0
    skew: ClassVar[float] = 0.0
    tolerance: ClassVar[float] = 1e-8

    def __init__(
        self, log: pandas.DataFrame | None = None, column: str = "prediction"
    ) -> None:
        """Holds the serving log.

        Args:
            log: Logged requests (the feature columns) and, optionally,
                the served prediction; None when no log exists.
            column: The column holding the served prediction.
        """
        self.log = log
        self.column = column

    def frame(self, inputs: diagnostics.Input) -> pandas.DataFrame | None:  # noqa: ARG002 -- Features.frame
        """The logged requests, without the served prediction.

        Args:
            inputs: The evaluation data (unused: the log replaces it).

        Returns:
            The log's feature columns, or None without a log.
        """
        if self.log is None:
            return None
        return self.log.drop(columns=[self.column], errors="ignore")

    def mismatched(self, served: Any, replayed: Any) -> numpy.ndarray:
        """Which replayed predictions differ from the served ones.

        Args:
            served: The logged predictions.
            replayed: The fitted model's predictions of the same requests.

        Returns:
            One flag per request: True where they differ.
        """
        first, second = numpy.asarray(served), numpy.asarray(replayed)
        if numpy.issubdtype(first.dtype, numpy.number) and numpy.issubdtype(
            second.dtype, numpy.number
        ):
            same = numpy.isclose(first, second, rtol=self.tolerance, atol=0.0)
            return ~same
        return first.astype(str) != second.astype(str)

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Tests the log's drift and replays its predictions.

        Args:
            inputs: The fitted model and its development rows.

        Returns:
            Fail on any replay mismatch, else the drift verdict;
            unassessable without a log or with columns missing from it.
            The replay needs no development rows, so it runs even when
            the drift test is unassessable; a truncated drift test is
            returned as it is.
        """
        if self.log is None:
            return self.refuse("no serving log was given")
        absent = [c for c in inputs.features.columns if c not in self.log]
        if absent:
            return self.refuse(
                f"the serving log lacks {len(absent)} feature columns",
                {"absent": absent},
            )
        drift = super().assess(inputs)
        if (
            self.column not in self.log
            or drift.status is verdict.Status.TRUNCATED
        ):
            return drift
        requests = self.log[list(inputs.features.columns)]
        replayed = inputs.estimator.predict(requests)
        flags = self.mismatched(self.log[self.column], replayed)
        interval = probe.Interval.exact(int(flags.sum()), len(flags))
        detail = {
            **drift.detail,
            "mismatched": int(flags.sum()),
            "replayed": len(flags),
        }
        if interval.low is not None and interval.low > self.skew:
            return self.decide(
                interval, verdict.Ceiling(name="skew", value=self.skew), detail
            )
        return dataclasses.replace(drift, detail=detail)
