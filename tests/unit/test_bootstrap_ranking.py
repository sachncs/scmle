"""The studentized interval of the ranking metrics (claim C3).

NDCG, MAP, MRR and precision and recall at 10 are means of per-query
scores, so over whole resampled queries their influence is closed-form,
`(score_q - mean) / K` per query, and the bootstrap gets the bootstrap-t
interval (`resampling.Queries`).
"""

import dataclasses

import numpy
import pandas
import pytest

from benchmarks.evidence import coverage
from benchmarks.evidence.calibration import targets
from scmle.contracts import tasks
from scmle.evaluation import bootstrap
from scmle.evaluation import diagnostics
from scmle.evaluation import metrics
from scmle.evaluation import ranking
from scmle.evaluation import resampling


class TestQueries:
    """Per-query scores, weights and influences of the ranking metrics."""

    def build(self, name: str, seed: int = 0) -> diagnostics.Input:
        """The inputs of `targets.measure` for a ranking metric.

        Args:
            name: A ranking metric.
            seed: Seed of the draw.

        Returns:
            Fifteen queries of twenty documents, the queries as groups.
        """
        rng = numpy.random.default_rng(seed)
        task = tasks.Task.RANKING
        features, target = targets.simulate(task, rng, coverage.TEST_ROWS)
        return diagnostics.Input(
            targets.Predictor(task),
            features,
            target,
            task,
            metrics.CATALOG.resolve(name, task),
            targets.plan(task),
            seed,
            groups=features[targets.QUERY],
        )

    @pytest.mark.parametrize("name", sorted(ranking.FUNCTIONS))
    def test_pool_is_the_metric_and_the_query_influence(self, name):
        rng = numpy.random.default_rng(3)
        queries = numpy.repeat(numpy.arange(12), 8)
        relevance = rng.integers(0, 3, len(queries))
        relevance[queries == 0] = 0  # one query nothing relevant: excluded
        predictions = relevance + rng.normal(size=len(queries))

        scores, weights = resampling.Queries.spread(
            name, relevance, predictions, queries
        )
        value, effects = resampling.Queries.pool(scores, weights)

        function = ranking.FUNCTIONS[name]
        assert value == pytest.approx(function(relevance, predictions, queries))
        each = numpy.array(
            [
                function(
                    relevance[queries == q],
                    predictions[queries == q],
                    queries[queries == q],
                )
                for q in range(1, 12)
            ]
        )
        sums = numpy.bincount(queries, weights=effects)
        assert sums[0] == 0
        assert numpy.allclose(sums[1:], (each - each.mean()) / len(each))

    def test_a_query_drawn_twice_counts_twice(self):
        queries = numpy.repeat([0, 1], 4)
        scores = numpy.repeat([0.2, 0.8], 4)
        weights = numpy.full(8, 0.25)
        twice = numpy.concatenate([numpy.arange(4), numpy.arange(8)])

        value, ignored = resampling.Queries.pool(scores[twice], weights[twice])

        assert value == pytest.approx((0.2 + 0.2 + 0.8) / 3)
        assert resampling.Queries.nested(queries, queries // 2)

    def test_a_query_split_across_groups_is_not_nested(self):
        queries = numpy.array([0, 0, 1, 1])
        assert not resampling.Queries.nested(queries, numpy.array([0, 1, 1, 1]))

    def test_grouped_queries_get_the_bootstrap_t_interval(self):
        inputs = self.build("ndcg")
        cache, ignored, target, groups = bootstrap.align(inputs)

        exposed, centre = bootstrap.pivot(inputs, cache, target, groups)
        report = bootstrap.Uncertainty().compute(inputs)

        assert exposed is not None and centre is not None
        assert centre[0] == pytest.approx(report["estimate"])
        assert centre[1] > 0
        low, high = report["ci_95"]
        assert low < report["estimate"] < high

    def test_rows_or_split_queries_keep_the_scorer(self):
        inputs = self.build("map")
        split = dataclasses.replace(
            inputs,
            groups=pandas.Series(
                numpy.arange(len(inputs.target)) % 7,
                index=inputs.features.index,
            ),
        )
        for case in (dataclasses.replace(inputs, groups=None), split):
            cache, ignored, target, groups = bootstrap.align(case)
            exposed, centre = bootstrap.pivot(case, cache, target, groups)
            assert exposed is None and centre is None
