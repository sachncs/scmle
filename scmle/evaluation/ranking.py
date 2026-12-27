"""Ranking metrics, averaged over queries."""

import abc
import dataclasses
import logging
from typing import Any
from typing import ClassVar

import numpy
import pandas
from sklearn import metrics

import scmle.contracts.metrics

logger = logging.getLogger(__name__)

CUTOFF = 10
MIN_DOCUMENTS = 2


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Queries:
    """Documents grouped into queries, with their grades and scores.

    Attributes:
        relevance: Relevance grade of each document.
        scores: Predicted score of each document, aligned with `relevance`.
        labels: Query label of each document.
        cutoff: Number of top-ranked documents considered.
    """

    relevance: numpy.ndarray
    scores: numpy.ndarray
    labels: Any
    cutoff: int = CUTOFF

    @staticmethod
    def group(labels: Any) -> list[numpy.ndarray]:
        """Row positions of each query.

        Args:
            labels: Query label of each row.

        Returns:
            One array of row positions per distinct query (labels compared
            as text), in order of first appearance.
        """
        codes, uniques = pandas.factorize(
            pandas.Series(numpy.asarray(labels)).astype(str)
        )
        return [
            numpy.flatnonzero(codes == code) for code in range(len(uniques))
        ]

    @staticmethod
    def average(values: list[float]) -> float:
        """Mean of the per-query values.

        Args:
            values: One value per scorable query.

        Returns:
            Their mean, or NaN when no query was scorable.
        """
        return float(numpy.mean(values)) if values else float("nan")

    def ndcgs(self) -> tuple[numpy.ndarray, int]:
        """NDCG of every scorable query and the number of excluded queries.

        A query with nothing relevant (or a single document) is excluded
        and counted, not scored as zero.

        Returns:
            The NDCG of each scorable query, in query order, and the number
            of excluded queries.
        """
        values = []
        excluded = 0
        for rows in self.group(self.labels):
            truth = numpy.asarray(self.relevance, dtype=float)[rows]
            if len(rows) < MIN_DOCUMENTS or truth.max() <= 0:
                excluded += 1
                continue
            values.append(
                metrics.ndcg_score(
                    truth[None, :],
                    numpy.asarray(self.scores, dtype=float)[rows][None, :],
                    k=self.cutoff,
                )
            )
        return numpy.asarray(values, dtype=float), excluded

    def cumulate(
        self,
        replicates: int = 1000,
        level: float = 0.95,
        seed: int = 0,
    ) -> dict[str, float]:
        """Mean NDCG with a percentile interval from resampling whole queries.

        Documents of one query are not independent, so queries are the
        resampling unit.

        Args:
            replicates: Number of bootstrap resamples of the queries.
            level: Confidence level of the interval.
            seed: Seed of the resampling.

        Returns:
            The `mean`, `lower` and `upper` limits (NaN when no query is
            scorable), the number of scored `queries` and the number
            `excluded` (queries with a single document or nothing relevant).
        """
        values, excluded = self.ndcgs()
        if values.size == 0:
            nan = float("nan")
            return {
                "mean": nan,
                "lower": nan,
                "upper": nan,
                "queries": 0,
                "excluded": excluded,
            }
        generator = numpy.random.default_rng(seed)
        draws = generator.integers(
            0, values.size, size=(replicates, values.size)
        )
        means = values[draws].mean(axis=1)
        tail = (1.0 - level) / 2.0
        return {
            "mean": float(values.mean()),
            "lower": float(numpy.quantile(means, tail)),
            "upper": float(numpy.quantile(means, 1.0 - tail)),
            "queries": int(values.size),
            "excluded": excluded,
        }

    def sort(self, rows: numpy.ndarray) -> numpy.ndarray:
        """Relevance (above zero) of one query's documents in score order.

        Args:
            rows: Row positions of the query's documents.

        Returns:
            A boolean array, highest score first (ties in row order): True
            where the grade is above zero.
        """
        truth = numpy.asarray(self.relevance, dtype=float)[rows] > 0
        order = numpy.argsort(
            -numpy.asarray(self.scores, dtype=float)[rows], kind="stable"
        )
        ranked: numpy.ndarray = truth[order]
        return ranked

    def ranked(self) -> list[numpy.ndarray]:
        """The sorted relevance of every scorable query.

        Returns:
            `sort` of each query with at least two documents and one
            relevant document, in query order.
        """
        found = []
        for rows in self.group(self.labels):
            hits = self.sort(rows)
            if len(rows) >= MIN_DOCUMENTS and hits.any():
                found.append(hits)
        return found


@dataclasses.dataclass(frozen=True, kw_only=True)
class Metric(scmle.contracts.metrics.Metric, abc.ABC):
    """A ranking metric read off a ranking estimator.

    Each subclass sets its `key` and overrides `measure`; defining it
    registers it in `registry`. Not slotted: before Python 3.14 a slotted
    dataclass breaks the zero-argument `super()` of `__init_subclass__`.

    Attributes:
        key: The metric name the subclass scores.
        registry: Every subclass, by its key.
    """

    key: ClassVar[str]
    registry: ClassVar[dict[str, type["Metric"]]] = {}

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Registers a subclass under its key.

        Args:
            **kwargs: Passed on to `object.__init_subclass__`.
        """
        super().__init_subclass__(**kwargs)
        Metric.registry[cls.key] = cls

    @staticmethod
    @abc.abstractmethod
    def measure(queries: Queries) -> float:
        """Scores the ranking of every query, as the mean over queries.

        Args:
            queries: The documents with their grades, scores and queries.

        Returns:
            The mean over the scorable queries, or NaN if there are none.
        """

    def weightable(self) -> bool:
        """Returns whether the metric can use row weights.

        Queries are the unit of scoring, not weighted rows.

        Returns:
            Always False.
        """
        return False

    def scorer(self, positive: Any = None) -> Any:  # noqa: ARG002 -- metric scorer interface
        """Builds a scorer `(estimator, features, relevance)`.

        Args:
            positive: Unused; ranking has no positive class.

        Returns:
            A function that scores the estimator's predictions for the
            features against the relevance grades, grouping documents by the
            estimator's `query_column`. It ignores sample weights.
        """
        measure = self.measure

        def score(
            estimator: Any,
            features: pandas.DataFrame,
            target: pandas.Series,
            sample_weight: Any = None,  # noqa: ARG001 -- scorer protocol passes sample_weight
        ) -> float:
            return measure(
                Queries(
                    relevance=numpy.asarray(target, dtype=float),
                    scores=numpy.asarray(
                        estimator.predict(features), dtype=float
                    ),
                    labels=features[estimator.query_column],
                )
            )

        return score


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Ndcg(Metric):
    """Normalized discounted cumulative gain at the cutoff."""

    key = "ndcg"

    @staticmethod
    def measure(queries: Queries) -> float:
        """Mean NDCG over the queries.

        Queries with fewer than two documents, or with nothing relevant,
        cannot be ranked and are skipped.

        Args:
            queries: The documents with their grades, scores and queries.

        Returns:
            The mean NDCG over the scorable queries, or NaN if there are
            none.
        """
        values = queries.ndcgs()[0]
        return float(numpy.mean(values)) if values.size else float("nan")


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Precision(Metric):
    """Average precision at the cutoff (relevant means grade above zero)."""

    key = "map"

    @staticmethod
    def measure(queries: Queries) -> float:
        """Mean average precision over the queries.

        Args:
            queries: The documents with their grades, scores and queries.

        Returns:
            The mean over queries with at least two documents and one
            relevant document, or NaN if there are none.
        """
        values = []
        for ranked in queries.ranked():
            hits = ranked[: queries.cutoff]
            precision = numpy.cumsum(hits) / (numpy.arange(len(hits)) + 1)
            values.append(
                float(
                    (precision * hits).sum() / min(ranked.sum(), queries.cutoff)
                )
            )
        return queries.average(values)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Reciprocal(Metric):
    """Average of one over the rank of the first relevant document."""

    key = "mrr"

    @staticmethod
    def measure(queries: Queries) -> float:
        """Mean reciprocal rank over the queries.

        Args:
            queries: The documents with their grades, scores and queries.

        Returns:
            The mean reciprocal rank over queries with at least two
            documents and one relevant document, or NaN if there are none.
        """
        return queries.average(
            [1.0 / (int(numpy.argmax(hits)) + 1) for hits in queries.ranked()]
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Topk(Metric):
    """Share of the top documents that are relevant, per query."""

    key = "precision_at_10"

    @staticmethod
    def measure(queries: Queries) -> float:
        """Mean precision at the cutoff over the queries.

        A query with fewer than `cutoff` documents is divided by its own
        document count.

        Args:
            queries: The documents with their grades, scores and queries.

        Returns:
            The mean over queries with at least two documents and one
            relevant document, or NaN if there are none.
        """
        cutoff = queries.cutoff
        return queries.average(
            [
                float(hits[:cutoff].sum() / min(cutoff, len(hits)))
                for hits in queries.ranked()
            ]
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Recall(Metric):
    """Share of a query's relevant documents found in the top documents."""

    key = "recall_at_10"

    @staticmethod
    def measure(queries: Queries) -> float:
        """Mean recall at the cutoff over the queries.

        Args:
            queries: The documents with their grades, scores and queries.

        Returns:
            The mean over queries with at least two documents and one
            relevant document, or NaN if there are none.
        """
        cutoff = queries.cutoff
        return queries.average(
            [
                int(hits[:cutoff].sum()) / int(hits.sum())
                for hits in queries.ranked()
            ]
        )
