"""Closed-form influences of the metrics the bootstrap studentizes.

ROC AUC (`Rank`, DeLong), RMSE (`Square`, the delta method), average
precision (`Precision`), the label metrics (`Harmonize`, `Average`,
`Match`, `Balanced`) and the ranking metrics (`Queries`, a mean of
per-query scores) each give a metric and every row's share of its sampling
error, whose clustered sum of squares the bootstrap studentizes by
(`bootstrap.Sample.studentize`). Each is a subclass of `Influence` registered
under the metric names it covers, so the bootstrap finds it by name.
"""

import abc
import logging
from typing import Any
from typing import ClassVar

import numpy
import pandas

from scmle.evaluation import caching
from scmle.evaluation import diagnostics
from scmle.evaluation import ranking

logger = logging.getLogger(__name__)

# The label metrics the bootstrap studentizes (`Influence.registry`),
# by their influence classes below. They read only each row's cached label,
# so given the predictions a resample's metric is a smooth function of the
# resample's means: accuracy a mean (`Match`), F1 a ratio of means
# (`Harmonize`), macro F1 and balanced accuracy means of ratios (`Average`,
# `Balanced`). The threshold is the model's, fixed before the bootstrap and
# not re-chosen per resample, so it adds no non-smoothness. For a smooth
# function of means the bootstrap-t interval with a delta-method standard
# error is second-order accurate (coverage error O(1/n)) and the percentile
# interval only first-order (O(1/sqrt(n))), Hall (1988); the percentile's
# miss on binary_rows f1_macro (376 of 400) was of that order. Measured
# with benchmarks/evidence/calibration (trials 0..399, percentile ->
# studentized): binary_rows f1_macro 376 -> 383, f1 387 -> 387, accuracy
# 386 -> 388, balanced_accuracy 378 -> 381; multiclass_rows f1_macro 374 ->
# 378, accuracy 376 -> 378, balanced_accuracy 378 -> 378; the groups
# worlds 372..389 -> 377..389. At the 1,786 planned trials, studentized:
# 1,686..1,713 (0.944..0.959), each nominal.


class Influence(abc.ABC):
    """A metric with a closed-form influence of each row.

    Every subclass names the metrics it covers in `names`, and defining it
    registers one instance under each name in `registry`.

    Attributes:
        names: The metric names the subclass covers.
        registry: An instance of every subclass, by metric name.
    """

    __slots__ = ()

    names: ClassVar[frozenset[str]]
    registry: ClassVar[dict[str, "Influence"]] = {}

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Registers an instance of a subclass under each of its names.

        Args:
            **kwargs: Passed on to `object.__init_subclass__`.
        """
        super().__init_subclass__(**kwargs)
        for name in cls.names:
            Influence.registry[name] = cls()

    @abc.abstractmethod
    def measure(
        self, values: numpy.ndarray, truth: numpy.ndarray
    ) -> tuple[float, numpy.ndarray] | None:
        """The metric and each row's share of its sampling error.

        Args:
            values: The first array of `expose`.
            truth: Its second.

        Returns:
            The metric and each row's influence; None when the rows cannot
            be scored.
        """

    def responses(
        self,
        replay: caching.Cache,
        target: pandas.Series,
        positive: Any,  # noqa: ARG002 -- Influence.responses interface
    ) -> tuple[numpy.ndarray, numpy.ndarray] | None:
        """The cached responses and the truth `measure` reads.

        The label metrics read a classifier's predicted and true labels;
        a subclass that reads other arrays overrides this.

        Args:
            replay: Cached predictions of the evaluation rows.
            target: Their labels, in the same order.
            positive: The positive class; None for `classes_[1]`. Only
                `Harmonize` and `Precision` read it.

        Returns:
            The predicted and true labels; None without classes or with
            more than one prediction column.
        """
        if replay.classes_ is None or replay.predictions.ndim > 1:
            logger.debug("no labels to studentize: not a one-column classifier")
            return None
        return replay.predictions.to_numpy(), target.to_numpy()

    def expose(
        self,
        inputs: diagnostics.Input,
        replay: caching.Cache,
        target: pandas.Series,
        groups: pandas.Series | None,  # noqa: ARG002 -- Queries reads them
    ) -> tuple[numpy.ndarray, numpy.ndarray] | None:
        """The arrays `measure` reads for the evaluation rows.

        Args:
            inputs: The evaluation data, with the metric's positive class.
            replay: Cached predictions of the evaluation rows.
            target: Their truth, indexed from zero.
            groups: The evaluation groups, indexed from zero, if any; only
                `Queries` reads them.

        Returns:
            `responses` of the rows; None when the rows have no closed form.
        """
        return self.responses(replay, target, inputs.positive)

    @staticmethod
    def pair(replay: caching.Cache) -> list[Any] | None:
        """The two classes of a binary cache with one prediction column.

        Args:
            replay: Cached predictions of the evaluation rows.

        Returns:
            The class labels, in probability-column order; None unless the
            cache holds one prediction column of two classes.
        """
        classes = replay.classes_
        if (
            classes is None
            or len(classes) != 2  # noqa: PLR2004 -- two classes
            or replay.predictions.ndim != 1
        ):
            return None
        return list(classes)

    @staticmethod
    def column(
        replay: caching.Cache,
        target: pandas.Series,
        classes: list[Any],
        chosen: Any,
    ) -> tuple[numpy.ndarray, numpy.ndarray] | None:
        """One class's cached probabilities and the rows of that class.

        Args:
            replay: Cached predictions of a binary classifier.
            target: Their labels, in the same order.
            classes: The cache's classes, from `pair`.
            chosen: The class whose probabilities are read.

        Returns:
            The probabilities of `chosen` and whether each row is `chosen`;
            None without cached probabilities.
        """
        if replay.probabilities is None:
            logger.debug("no probabilities to studentize")
            return None
        return (
            replay.probabilities.to_numpy()[:, classes.index(chosen)],
            (target == chosen).to_numpy(),
        )

    @staticmethod
    def apportion(
        numerators: numpy.ndarray, denominators: numpy.ndarray
    ) -> tuple[float, numpy.ndarray] | None:
        """A ratio of sums and each row's share of its sampling error.

        For `R = sum x / sum y` the delta method gives row `i` the
        influence `(x_i - R y_i) / sum y`, whose clustered sum of squares is
        the variance of `R` (`bootstrap.Sample.studentize`).

        Args:
            numerators: Each row's `x`.
            denominators: Each row's `y`.

        Returns:
            The ratio and each row's influence; None when `sum y` is zero.
        """
        total = float(denominators.sum())
        if total <= 0:
            return None
        value = float(numerators.sum()) / total
        return value, (numerators - value * denominators) / total

    @staticmethod
    def mean(
        found: list[tuple[float, numpy.ndarray] | None],
    ) -> tuple[float, numpy.ndarray] | None:
        """The unweighted mean of per-class metrics and of their influences.

        Args:
            found: Each class's metric and influences.

        Returns:
            Their means; None when any class is None or there is none.
        """
        if not found or any(part is None for part in found):
            return None
        kept = [part for part in found if part is not None]
        return (
            float(numpy.mean([part[0] for part in kept])),
            numpy.mean([part[1] for part in kept], axis=0),
        )


class Rank(Influence):
    """ROC AUC and each row's share of its sampling error (DeLong)."""

    __slots__ = ()

    names = frozenset({"roc_auc"})

    def responses(
        self,
        replay: caching.Cache,
        target: pandas.Series,
        positive: Any,  # noqa: ARG002 -- Influence.responses interface
    ) -> tuple[numpy.ndarray, numpy.ndarray] | None:
        """Probabilities of `classes_[1]` and the positive flags.

        Args:
            replay: Cached predictions of the evaluation rows.
            target: Their labels, in the same order.
            positive: Not read: ROC AUC is the same for either class.

        Returns:
            `column` of `classes_[1]`; None unless the cache is binary (`pair`)
            with probabilities.
        """
        classes = self.pair(replay)
        if classes is None:
            logger.debug("roc_auc not studentized: not binary")
            return None
        return self.column(replay, target, classes, classes[1])

    def measure(
        self, values: numpy.ndarray, truth: numpy.ndarray
    ) -> tuple[float, numpy.ndarray] | None:
        """ROC AUC and each row's influence.

        Args:
            values: Scores of the positive class.
            truth: Whether each row is positive.

        Returns:
            The area (ties count one half) and each row's influence: for a
            positive row, its placement among the negatives minus the area,
            over the number of positives; likewise for a negative row. None
            when a class is absent.
        """
        positives, negatives = values[truth], values[~truth]
        if not len(positives) or not len(negatives):
            return None
        ordered = numpy.sort(negatives)
        wins = (
            numpy.searchsorted(ordered, positives, "left")
            + numpy.searchsorted(ordered, positives, "right")
        ) / (2 * len(negatives))
        ordered = numpy.sort(positives)
        losses = 1 - (
            numpy.searchsorted(ordered, negatives, "left")
            + numpy.searchsorted(ordered, negatives, "right")
        ) / (2 * len(positives))
        area = float(wins.mean())
        effects = numpy.empty(len(values))
        effects[truth] = (wins - area) / len(positives)
        effects[~truth] = (losses - area) / len(negatives)
        return area, effects


class Square(Influence):
    """RMSE and each row's share of its sampling error (delta method)."""

    __slots__ = ()

    names = frozenset({"rmse"})

    def responses(
        self,
        replay: caching.Cache,
        target: pandas.Series,
        positive: Any,  # noqa: ARG002 -- Influence.responses interface
    ) -> tuple[numpy.ndarray, numpy.ndarray] | None:
        """Predictions and observed values.

        Args:
            replay: Cached predictions of the evaluation rows.
            target: Their observed values, in the same order.
            positive: Not read.

        Returns:
            The predictions and the observed values, as floats.
        """
        return replay.predictions.to_numpy(float), target.to_numpy(float)

    def measure(
        self, values: numpy.ndarray, truth: numpy.ndarray
    ) -> tuple[float, numpy.ndarray] | None:
        """RMSE and each row's influence.

        Args:
            values: Predictions.
            truth: Observed values.

        Returns:
            The RMSE and each row's influence, `(e^2 - MSE) / (2 n RMSE)`;
            None when the RMSE is zero (no spread to studentize by).
        """
        squares = (truth - values) ** 2
        mean = float(squares.mean())
        if mean <= 0:
            return None
        error = numpy.sqrt(mean)
        return float(error), (squares - mean) / (2 * len(values) * error)


class Harmonize(Influence):
    """F1 of positive flags and each row's influence."""

    __slots__ = ()

    names = frozenset({"f1"})

    def responses(
        self, replay: caching.Cache, target: pandas.Series, positive: Any
    ) -> tuple[numpy.ndarray, numpy.ndarray] | None:
        """Predicted and true positive flags of a binary classifier.

        Args:
            replay: Cached predictions of the evaluation rows.
            target: Their labels, in the same order.
            positive: The positive class; None for `classes_[1]`.

        Returns:
            The predicted and true flags of the positive class when the
            cache is binary; otherwise the labels (`Influence.responses`).
        """
        classes = self.pair(replay)
        if classes is None:
            return super().responses(replay, target, positive)
        chosen = classes[1] if positive is None else positive
        return (
            (replay.predictions == chosen).to_numpy(),
            (target == chosen).to_numpy(),
        )

    def measure(
        self, values: numpy.ndarray, truth: numpy.ndarray
    ) -> tuple[float, numpy.ndarray] | None:
        """F1 and each row's influence.

        F1 is `2 TP / (2 TP + FP + FN)`, the ratio of `2 [predicted and
        true]` to `[predicted] + [true]` summed over rows (`apportion`).

        Args:
            values: Whether each row is predicted positive.
            truth: Whether each row is positive.

        Returns:
            F1 and each row's influence; None when no row is predicted or
            truly positive (scikit-learn's zero-division case).
        """
        flags = numpy.asarray(values, bool)
        actual = numpy.asarray(truth, bool)
        return self.apportion(
            2.0 * (flags & actual), flags.astype(float) + actual.astype(float)
        )


class Average(Influence):
    """Macro F1 and each row's influence."""

    __slots__ = ()

    names = frozenset({"f1_macro"})

    def measure(
        self, values: numpy.ndarray, truth: numpy.ndarray
    ) -> tuple[float, numpy.ndarray] | None:
        """Macro F1 and each row's influence.

        Args:
            values: Predicted labels.
            truth: True labels.

        Returns:
            The mean over the labels predicted or present (scikit-learn's
            labels) of each label's F1 (`Harmonize`), and the mean of their
            influences.
        """
        harmonize = Harmonize()
        return self.mean(
            [
                harmonize.measure(values == label, truth == label)
                for label in numpy.union1d(values, truth)
            ]
        )


class Match(Influence):
    """Accuracy and each row's influence, `(correct_i - accuracy) / n`."""

    __slots__ = ()

    names = frozenset({"accuracy"})

    def measure(
        self, values: numpy.ndarray, truth: numpy.ndarray
    ) -> tuple[float, numpy.ndarray] | None:
        """Accuracy and each row's influence.

        Args:
            values: Predicted labels.
            truth: True labels.

        Returns:
            The share of correct rows and each row's influence; None for no
            rows.
        """
        correct = (numpy.asarray(values) == numpy.asarray(truth)).astype(float)
        return self.apportion(correct, numpy.ones(len(correct)))


class Balanced(Influence):
    """Balanced accuracy and each row's influence."""

    __slots__ = ()

    names = frozenset({"balanced_accuracy"})

    def measure(
        self, values: numpy.ndarray, truth: numpy.ndarray
    ) -> tuple[float, numpy.ndarray] | None:
        """Balanced accuracy and each row's influence.

        Args:
            values: Predicted labels.
            truth: True labels.

        Returns:
            The mean over the labels present in `truth` (scikit-learn's) of
            each label's recall, a ratio of the correct rows of the label
            to its rows (`apportion`), and the mean of their influences.
        """
        correct = numpy.asarray(values) == numpy.asarray(truth)
        return self.mean(
            [
                self.apportion(
                    (correct & (truth == label)).astype(float),
                    (truth == label).astype(float),
                )
                for label in numpy.unique(truth)
            ]
        )


class Precision(Influence):
    """Average precision (PR AUC) and each row's influence.

    scikit-learn's average precision is `AP = (1 / P) sum_i y_i r_i` over
    the `P` positive rows, with `r_i = A_i / B_i` the precision at row
    `i`'s score: `A_i` positives and `B_i` rows scored at least `s_i`
    (ties included, as its thresholds group them). Weighting the rows by
    `w` and differentiating at `w = 1` (the infinitesimal jackknife,
    Efron 1982, ch. 6) gives row `k` the influence

        `[y_k (r_k - AP) + sum_(i: s_i <= s_k) y_i (y_k - r_i) / B_i] / P`,

    the first term its own precision and its weight in `P`, the sum its
    weight in the precision of every positive it is ranked at or above.
    The influences sum to zero, and their clustered sum of squares is the
    delta-method variance of AP (`bootstrap.Sample.studentize`).

    The percentile interval of AP on 60 groups covered 0.918 in the C3
    `binary_groups` world: AP is biased at small `n` and its spread moves
    with the estimate (the delta-method error correlated -0.77 with the
    estimate over 1,500 draws), which the bootstrap-t pivot divides out.
    Measured on that world after the change: 938 of 1,000 trials of the
    harness's `measure` (2,000 resamples, a model refitted per trial),
    943 of 1,000 at 1,000 resamples against one fixed model, and 0.945
    and 0.948 over two runs of 1,500 trials at 1,000 resamples (against
    0.933 and 0.929 for the percentile interval, and 0.929 for BCa with a
    grouped-jackknife acceleration, on the same draws). Rows
    (`binary_rows`): 946 of 1,000.
    """

    __slots__ = ()

    names = frozenset({"pr_auc"})

    def responses(
        self, replay: caching.Cache, target: pandas.Series, positive: Any
    ) -> tuple[numpy.ndarray, numpy.ndarray] | None:
        """Probabilities of the positive class and the positive flags.

        Args:
            replay: Cached predictions of the evaluation rows.
            target: Their labels, in the same order.
            positive: The positive class; None for `classes_[1]`.

        Returns:
            `column` of the positive class; None unless the cache is binary
            with probabilities.
        """
        classes = self.pair(replay)
        if classes is None:
            logger.debug("pr_auc not studentized: not binary")
            return None
        chosen = classes[1] if positive is None else positive
        return self.column(replay, target, classes, chosen)

    def measure(
        self, values: numpy.ndarray, truth: numpy.ndarray
    ) -> tuple[float, numpy.ndarray] | None:
        """Average precision and each row's influence.

        Args:
            values: Scores of the positive class.
            truth: Whether each row is positive.

        Returns:
            Average precision, as `sklearn.metrics.average_precision_score`,
            and each row's influence; None when no row is positive.
        """
        scores = numpy.asarray(values, dtype=float)
        flags = numpy.asarray(truth, dtype=bool).astype(float)
        positives = flags.sum()
        if positives <= 0:
            return None
        order = numpy.argsort(scores, kind="stable")
        ordered = scores[order]
        below = numpy.searchsorted(ordered, scores, "left")
        through = numpy.searchsorted(ordered, scores, "right")
        lower = numpy.concatenate([[0.0], numpy.cumsum(flags[order])])
        reached = len(scores) - below
        found = positives - lower[below]
        precision = found / reached
        value = float((flags * precision).sum() / positives)
        shares = numpy.concatenate(
            [[0.0], numpy.cumsum((flags / reached)[order])]
        )
        weighted = numpy.concatenate(
            [[0.0], numpy.cumsum((flags * precision / reached)[order])]
        )
        effects = (
            flags * (precision - value)
            + flags * shares[through]
            - weighted[through]
        ) / positives
        return value, effects


class Queries(Influence):
    """A ranking metric as the mean of its queries' scores (bootstrap-t).

    NDCG, MAP, MRR and precision and recall at 10 (`ranking.Metric.registry`)
    are each the unweighted mean of one score per scorable query, and a
    query's score depends only on its own documents. Given the cached
    predictions, a bootstrap that draws whole queries (each drawn copy its
    own query, `separate`) therefore draws whole per-query scores, and the
    resample metric is the mean of the `K` drawn scores. Its influence is
    closed-form: query `q` moves the mean by `(score_q - mean) / K`, whose
    clustered sum of squares is the variance of the mean
    (`bootstrap.Sample.studentize`).

    Each row carries its query's score and the weight `1 / n_q` of its
    query's `n_q` rows (0 for a query that cannot be scored), so a drawn
    copy of a query adds weight 1, and the metric is the ratio of sums
    `sum w s / sum w` (`Influence.apportion`), whose row influences
    `w (s - mean) / K` sum to `(score_q - mean) / K` per query.

    The percentile interval of this mean of `K = 15` queries (the C3
    ranking world) has the spread `sqrt((K - 1) / K)` of the standard
    error read against `z` rather than `t_(K-1)`, so it covers about
    `P(|t_14| < 1.96 sqrt(14 / 15)) = 0.921` (recorded 0.908 to 0.917);
    the bootstrap-t interval reads its quantiles off the resampled pivots,
    which carry the `t`-like tails of a standard error estimated from `K`
    units. Measured on that world (800 trials each, 2,000 resamples):
    NDCG 0.949, MAP 0.950, precision at 10 0.958, recall at 10 0.945.
    """

    __slots__ = ()

    names = frozenset(ranking.Metric.registry)

    def responses(
        self,
        replay: caching.Cache,  # noqa: ARG002 -- Influence.responses interface
        target: pandas.Series,  # noqa: ARG002 -- Influence.responses interface
        positive: Any,  # noqa: ARG002 -- Influence.responses interface
    ) -> tuple[numpy.ndarray, numpy.ndarray] | None:
        """No row arrays: a query's score needs the query column (`expose`).

        Args:
            replay: Cached predictions of the evaluation rows.
            target: Their relevance grades.
            positive: Not read.

        Returns:
            None.
        """
        logger.debug("ranking responses need the query column and groups")
        return None

    def expose(
        self,
        inputs: diagnostics.Input,
        replay: caching.Cache,
        target: pandas.Series,
        groups: pandas.Series | None,
    ) -> tuple[numpy.ndarray, numpy.ndarray] | None:
        """The query scores and row weights of the evaluation rows.

        Args:
            inputs: The evaluation data, with the metric and query column.
            replay: Cached predictions of the evaluation rows.
            target: Their relevance grades, indexed from zero.
            groups: The evaluation groups, indexed from zero, if any.

        Returns:
            `gather` of the rows.
        """
        return self.gather(inputs, replay.predictions, target, groups)

    def measure(
        self, values: numpy.ndarray, truth: numpy.ndarray
    ) -> tuple[float, numpy.ndarray] | None:
        """The mean of the drawn query scores and each row's influence.

        Args:
            values: Each row's query score (`spread`).
            truth: Each row's weight (`spread`).

        Returns:
            `sum w s / sum w` and each row's influence (`apportion`); None
            when no scorable query was drawn.
        """
        return self.apportion(values * truth, truth)

    @staticmethod
    def spread(
        name: str,
        relevance: numpy.ndarray,
        predictions: numpy.ndarray,
        queries: numpy.ndarray,
    ) -> tuple[numpy.ndarray, numpy.ndarray]:
        """Each row's query score and weight.

        Args:
            name: A key of `ranking.Metric.registry`.
            relevance: Relevance grade of each row.
            predictions: Predicted score of each row.
            queries: Query label of each row.

        Returns:
            The score of each row's query (0 where the query cannot be
            scored) and the row's weight, `1 / n_q` for a scorable query
            of `n_q` rows and 0 otherwise.
        """
        metric = ranking.Metric.registry[name]
        grades = numpy.asarray(relevance, dtype=float)
        values = numpy.asarray(predictions, dtype=float)
        scores = numpy.zeros(len(grades))
        weights = numpy.zeros(len(grades))
        for rows in ranking.Queries.group(queries):
            found = metric.measure(
                ranking.Queries(
                    relevance=grades[rows],
                    scores=values[rows],
                    labels=numpy.zeros(len(rows)),
                )
            )
            if numpy.isfinite(found):
                scores[rows] = found
                weights[rows] = 1.0 / len(rows)
        return scores, weights

    @classmethod
    def gather(
        cls,
        inputs: diagnostics.Input,
        predictions: pandas.Series | pandas.DataFrame,
        target: pandas.Series,
        groups: pandas.Series | None,
    ) -> tuple[numpy.ndarray, numpy.ndarray] | None:
        """The query scores and row weights of the evaluation rows.

        Args:
            inputs: The evaluation data, with the metric and the query
                column.
            predictions: The cached predictions of the evaluation rows.
            target: Their relevance grades, indexed from zero.
            groups: The evaluation groups, indexed from zero, if any.

        Returns:
            `spread` of the rows when groups are resampled and every query
            lies within one group (`nested`), so whole queries are drawn;
            None otherwise (a bootstrap of rows splits queries, and the
            resample metric is then not a mean of fixed query scores).
        """
        column = getattr(inputs.estimator, "query_column", None)
        if (
            groups is None
            or column is None
            or column not in inputs.features.columns
            or predictions.ndim > 1
        ):
            return None
        queries = inputs.features[column].to_numpy()
        if not cls.nested(queries, groups.to_numpy()):
            return None
        return cls.spread(
            inputs.metric.name,
            target.to_numpy(float),
            predictions.to_numpy(float),
            queries,
        )

    @staticmethod
    def nested(queries: numpy.ndarray, groups: numpy.ndarray) -> bool:
        """Whether every query lies within one group.

        Only then does a bootstrap of groups draw whole queries, so that
        the per-query scores are fixed and `measure` is the resample metric.

        Args:
            queries: Query label of each row.
            groups: Group label of each row.

        Returns:
            True when no query spans two groups.
        """
        frame = pandas.DataFrame(
            {
                "query": pandas.Series(numpy.asarray(queries)).astype(str),
                "group": numpy.asarray(groups),
            }
        )
        return not frame.drop_duplicates().duplicated("query").any()

    @staticmethod
    def separate(
        frame: pandas.DataFrame, column: str | None, units: numpy.ndarray
    ) -> pandas.DataFrame:
        """Gives each drawn copy of a query its own query label.

        A group bootstrap may draw a query twice; under its own label the
        two copies would merge into one query of twice the documents, which
        a ranking metric scores as another query altogether. Each pair of
        independent unit and query becomes its own label.

        Args:
            frame: The resampled rows.
            column: The query column, or None when the model has none.
            units: The independent unit of each row
                (`bootstrap.Resampler.draw`).

        Returns:
            `frame` itself without a query column; else a copy whose query
            column numbers the distinct (unit, query) pairs.
        """
        if column is None:
            return frame
        pairs = pandas.MultiIndex.from_arrays([units, frame[column].to_numpy()])
        return frame.assign(**{column: pandas.factorize(pairs)[0]})
