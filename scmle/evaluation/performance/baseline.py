"""Superiority over trivial and simple references (A2).

A model is worth serving only if it beats what needs no learning. Each
`Superiority` subclass fits a trivial reference (the class prior, the
mean) and a simple one (a linear model on the numeric columns) on the
development rows, scores them and the candidate on the same evaluation
resamples, and bootstraps the paired difference of the primary metric
(larger is better). Superiority must be shown: the release rule fails a
difference whose interval does not clear `margin` (`verdict.Lead`). The paired
test of the metric's own kind is reported beside it: DeLong for ROC AUC
(`Delong`), Diebold-Mariano for a series (`Diebold`).
"""

import abc
import dataclasses
import functools
import logging
import math
from typing import Any
from typing import ClassVar

import numpy
from scipy import stats
from sklearn import compose
from sklearn import dummy
from sklearn import impute
from sklearn import linear_model
from sklearn import pipeline
from sklearn import preprocessing

from scmle.contracts import errors
from scmle.contracts import tasks
from scmle.evaluation import bootstrap
from scmle.evaluation import diagnostics
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict
from scmle.evaluation.performance import heldout

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Delong:
    """The paired DeLong test of two ROC AUCs on the same rows.

    The fast midrank form of Sun and Xu (2014): the structural components
    of each AUC give the covariance of the two estimates, so their
    difference has a normal reference distribution.

    Attributes:
        truth: Whether each row is positive.
    """

    truth: numpy.ndarray

    def compare(
        self, first: numpy.ndarray, second: numpy.ndarray
    ) -> tuple[float, float | None]:
        """Tests whether the first scores rank better than the second.

        Args:
            first: Positive-class scores of the first model.
            second: Positive-class scores of the second, same rows.

        Returns:
            The AUC difference (first less second) and the one-sided
            p-value of "the first is not better"; the p-value is None when
            the difference has no variance or a class is missing.
        """
        truth = self.truth.astype(bool)
        positives, negatives = int(truth.sum()), int((~truth).sum())
        if positives == 0 or negatives == 0:
            return math.nan, None
        scores = numpy.vstack([first, second]).astype(float)
        upper, lower = scores[:, truth], scores[:, ~truth]
        joint = numpy.hstack([upper, lower])
        within = stats.rankdata(upper, axis=1)
        beneath = stats.rankdata(lower, axis=1)
        overall = stats.rankdata(joint, axis=1)
        areas = (
            overall[:, :positives].sum(axis=1) - positives * (positives + 1) / 2
        ) / (positives * negatives)
        placed = (overall[:, :positives] - within) / negatives
        exceeded = 1.0 - (overall[:, positives:] - beneath) / positives
        covariance = (
            numpy.cov(placed) / positives + numpy.cov(exceeded) / negatives
        )
        spread = covariance[0, 0] + covariance[1, 1] - 2 * covariance[0, 1]
        difference = float(areas[0] - areas[1])
        if spread <= 0.0:
            return difference, None
        return difference, float(stats.norm.sf(difference / math.sqrt(spread)))


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Diebold:
    """The Diebold-Mariano test of equal accuracy of two forecasts.

    The loss differential's mean is divided by its Newey-West long-run
    standard error with Bartlett weights and `floor(n ** (1/3))` lags, the
    usual automatic lag for a serially dependent series.

    Attributes:
        differential: Per-time loss of the reference less loss of the
            candidate (positive when the candidate is better).
    """

    differential: numpy.ndarray

    def pvalue(self) -> tuple[float, float | None]:
        """The statistic and the one-sided p-value of "no advantage".

        Returns:
            The Diebold-Mariano statistic and its p-value under the normal
            reference; (nan, None) for a series of fewer than 3 points or
            with no variance.
        """
        series = self.differential.astype(float)
        count = len(series)
        if count < 3:  # noqa: PLR2004 -- a lag and a variance need 3 points
            return math.nan, None
        centred = series - series.mean()
        lags = int(count ** (1.0 / 3.0))
        variance = float(centred @ centred) / count
        for lag in range(1, lags + 1):
            weight = 1.0 - lag / (lags + 1)
            variance += (
                2 * weight * float(centred[lag:] @ centred[:-lag]) / count
            )
        if variance <= 0.0:
            return math.nan, None
        statistic = float(series.mean() / math.sqrt(variance / count))
        return statistic, float(stats.norm.sf(statistic))


class Superiority(probe.Probe):
    """A2: the candidate's paired advantage over trivial and simple models.

    The trivial reference is fitted on the development rows and scored on
    the same bootstrap resamples as the candidate (`probe.Interval.resample`
    with one seed, so the resamples are paired); the statistic is the
    candidate's metric less the reference's, larger is better. The simple
    reference (a linear model on the imputed, scaled numeric columns) is
    reported beside it, not decided on: on an easy problem the candidate
    may honestly equal it. A subclass names the references of its tasks
    and the paired test of its metric. Catalogue id A2, reference [2] of
    ml_testing.md.

    Cost model: two prediction passes per reference and two scorings of
    cached predictions per resample, at `bootstrap`'s fitted per-resample
    cost; the smallest useful report is `probe.FEWEST` resamples of the
    trivial comparison.

    Attributes:
        margin: The advantage the interval must clear, 0.0 (`verdict.Lead`).
            Derivation: ml_testing.md section 3.2 sets `margin` = 0, "no
            improvement" being the defect; a practical margin is a
            release choice.
    """

    variables = ("margin",)
    axis = verdict.Axis.CORRECTNESS
    cost = verdict.Cost.CHEAP
    citations = ("[2]",)
    margin: ClassVar[float] = 0.0
    passes = 4.0
    fixed = 4 * probe.RESAMPLES * bootstrap.RESAMPLE_SECONDS
    rowcost = 4 * probe.RESAMPLES * bootstrap.RESAMPLE_ROW_SECONDS
    units = 2 * probe.RESAMPLES // probe.FEWEST

    @abc.abstractmethod
    def trivial(self) -> Any:
        """The unfitted trivial reference.

        Returns:
            A scikit-learn estimator that ignores the features.
        """

    @abc.abstractmethod
    def simple(self) -> Any:
        """The unfitted simple reference on prepared numeric columns.

        Returns:
            A linear scikit-learn estimator.
        """

    @abc.abstractmethod
    def paired(
        self,
        inputs: diagnostics.Input,
        candidate: heldout.Scorer,
        reference: heldout.Scorer,
    ) -> dict[str, float | str | None]:
        """The paired test of the metric's own kind, when it has one.

        Args:
            inputs: The evaluation data.
            candidate: The candidate's cached predictions.
            reference: The trivial reference's cached predictions.

        Returns:
            The test's name, statistic and p-value; empty when the metric
            or design has no such test.
        """

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Fits the references and bootstraps the paired advantage.

        Args:
            inputs: The fitted candidate and evaluation data, with the
                development rows and labels.

        Returns:
            Fail when the advantage over the trivial reference is not shown
            to clear `margin`, pass when it is; unassessable without
            development labels; truncated when the deadline cut the
            bootstrap.
        """
        if inputs.reference is None or inputs.labels is None:
            return self.refuse(
                "no development rows and labels: the references cannot be "
                "fitted"
            )
        candidate = heldout.Scorer.of(inputs)
        trivial = heldout.Scorer.of(
            inputs, self.trivial().fit(inputs.reference, inputs.labels)
        )
        interval = probe.Interval.resample(
            inputs, functools.partial(self.delta, candidate, trivial)
        )
        numeric = [c for c in inputs.plan.numeric if c in inputs.reference]
        extra = (
            {}
            if interval.truncated or not numeric
            else {"simple": self.versus(inputs, candidate, numeric)}
        )
        detail = {
            "metric": inputs.metric.name,
            **self.paired(inputs, candidate, trivial),
            **extra,
        }
        return self.decide(
            interval, verdict.Lead(name="margin", value=self.margin), detail
        )

    def versus(
        self,
        inputs: diagnostics.Input,
        candidate: heldout.Scorer,
        numeric: list[str],
    ) -> dict[str, float | int | None]:
        """The candidate's paired advantage over the simple reference.

        Args:
            inputs: The evaluation data, with the development rows.
            candidate: The candidate's cached predictions.
            numeric: The numeric columns the reference reads.

        Returns:
            The advantage (`delta`), its bounds and the resample counts.
        """
        fitted = self.prepared(numeric).fit(inputs.reference, inputs.labels)
        simple = heldout.Scorer.of(inputs, fitted)
        other = probe.Interval.resample(
            inputs, functools.partial(self.delta, candidate, simple)
        )
        return {
            "delta": other.estimate,
            "low": other.low,
            "high": other.high,
            **other.counts(),
        }

    def prepared(self, numeric: list[str]) -> pipeline.Pipeline:
        """The simple reference behind median imputation and scaling.

        Args:
            numeric: The numeric columns it reads.

        Returns:
            The unfitted pipeline.
        """
        steps = pipeline.make_pipeline(
            impute.SimpleImputer(strategy="median"),
            preprocessing.StandardScaler(),
        )
        columns = compose.ColumnTransformer([("numeric", steps, numeric)])
        return pipeline.make_pipeline(columns, self.simple())

    @staticmethod
    def delta(
        candidate: heldout.Scorer,
        reference: heldout.Scorer,
        positions: numpy.ndarray,
    ) -> float | None:
        """The candidate's advantage on one resample.

        Args:
            candidate: The candidate's cached predictions.
            reference: A reference's cached predictions.
            positions: The resample's row positions.

        Returns:
            The candidate's oriented metric less the reference's, None when
            either cannot be scored.
        """
        first, second = candidate.gain(positions), reference.gain(positions)
        if first is None or second is None:
            return None
        return first - second


class Classifier(Superiority):
    """A2 for classification: against the class prior and a logistic model.

    DeLong's paired test is reported when the metric is binary ROC AUC.
    """

    name = "baseline_classification"
    ids = ("A2",)
    tasks = diagnostics.CLASSIFICATION

    def trivial(self) -> Any:
        """The class-prior classifier.

        Returns:
            `DummyClassifier(strategy="prior")`.
        """
        return dummy.DummyClassifier(strategy="prior")

    def simple(self) -> Any:
        """A logistic regression.

        Returns:
            `LogisticRegression(max_iter=1000)`.
        """
        return linear_model.LogisticRegression(max_iter=1000)

    def paired(
        self,
        inputs: diagnostics.Input,
        candidate: heldout.Scorer,
        reference: heldout.Scorer,
    ) -> dict[str, float | str | None]:
        """DeLong's test of the two AUCs, for binary ROC AUC.

        Args:
            inputs: The evaluation data.
            candidate: The candidate's cached predictions.
            reference: The trivial reference's cached predictions.

        Returns:
            `test`, `difference` and `pvalue`; empty for another metric or a
            model without probabilities.
        """
        first = candidate.cache.probabilities
        second = reference.cache.probabilities
        if (
            inputs.task is not tasks.Task.BINARY
            or inputs.metric.name != "roc_auc"
            or first is None
            or second is None
        ):
            return {}
        classes = candidate.cache.classes_
        if classes is None:
            raise errors.ScmleError("cached probabilities without classes")
        column = list(classes).index(inputs.positive)
        truth = (candidate.target == inputs.positive).to_numpy()
        difference, chance = Delong(truth=truth).compare(
            first.iloc[:, column].to_numpy(), second.iloc[:, column].to_numpy()
        )
        return {"test": "delong", "difference": difference, "pvalue": chance}


class Regressor(Superiority):
    """A2 for regression: against the mean and a ridge model.

    The Diebold-Mariano test on squared errors is reported for a series.
    """

    name = "baseline_regression"
    ids = ("A2",)
    tasks = diagnostics.REGRESSION_ONLY

    def trivial(self) -> Any:
        """The mean regressor.

        Returns:
            `DummyRegressor(strategy="mean")`.
        """
        return dummy.DummyRegressor(strategy="mean")

    def simple(self) -> Any:
        """A ridge regression.

        Returns:
            `Ridge()`.
        """
        return linear_model.Ridge()

    def paired(
        self,
        inputs: diagnostics.Input,
        candidate: heldout.Scorer,
        reference: heldout.Scorer,
    ) -> dict[str, float | str | None]:
        """The Diebold-Mariano test on squared errors, for a series.

        Args:
            inputs: The evaluation data.
            candidate: The candidate's cached predictions.
            reference: The trivial reference's cached predictions.

        Returns:
            `test`, `statistic` and `pvalue`; empty when the rows are not a
            series.
        """
        if not inputs.temporal:
            return {}
        truth = candidate.target.to_numpy(dtype=float)
        mine = numpy.asarray(candidate.cache.predictions, dtype=float)
        theirs = numpy.asarray(reference.cache.predictions, dtype=float)
        differential = (truth - theirs) ** 2 - (truth - mine) ** 2
        statistic, chance = Diebold(differential=differential).pvalue()
        return {"test": "diebold", "statistic": statistic, "pvalue": chance}
