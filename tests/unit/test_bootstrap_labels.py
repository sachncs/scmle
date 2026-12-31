"""Tests for the studentized interval of the label metrics (claim C3).

Accuracy, balanced accuracy, F1 and macro F1 read only the cached label of
each row, so given the predictions they are smooth functions of means (a
mean, means of ratios, a ratio of means) and get the bootstrap-t interval
with a delta-method standard error, as ROC AUC and RMSE do.
"""

import dataclasses

import numpy
import pandas
import pytest
import sklearn.metrics

from scmle.contracts import tasks
from scmle.evaluation import bootstrap
from scmle.evaluation import caching
from scmle.evaluation import influence
from scmle.evaluation import metrics
from scmle.evaluation import resampling
from tests.unit import test_diagnostics

SCORERS = {
    "accuracy": sklearn.metrics.accuracy_score,
    "balanced_accuracy": sklearn.metrics.balanced_accuracy_score,
    "f1_macro": lambda truth, predicted, sample_weight=None: (
        sklearn.metrics.f1_score(
            truth, predicted, average="macro", sample_weight=sample_weight
        )
    ),
}


class TestBootstrapLabels:
    """The bootstrap labels tests."""

    @staticmethod
    def jackknife(scorer, predicted, truth):
        """The infinitesimal-jackknife standard error, the slow way.

        The influence of row i is the derivative of the metric under a weight
        `1 + eps` on that row; for a ratio of means the delta method gives the
        same, so a finite difference of the weighted metric checks it.
        """
        count = len(truth)
        centre = scorer(truth, predicted)
        effects = numpy.empty(count)
        step = 1e-6
        for row in range(count):
            weights = numpy.ones(count)
            weights[row] += step
            moved = scorer(truth, predicted, sample_weight=weights)
            effects[row] = (moved - centre) / step
        return centre, numpy.sqrt(count / (count - 1) * (effects**2).sum())

    @pytest.mark.parametrize("name", sorted(SCORERS))
    def test_label_metric_matches_scikit_learn_and_the_delta_method(self, name):
        rng = numpy.random.default_rng(5)
        truth = rng.integers(0, 3, 150)
        predicted = numpy.where(rng.uniform(size=150) < 0.6, truth, 2 - truth)
        units = numpy.arange(150)

        value, error = bootstrap.Sample.studentize(
            name, predicted, truth, units
        )

        expected, spread = self.jackknife(SCORERS[name], predicted, truth)
        assert numpy.isclose(value, SCORERS[name](truth, predicted))
        assert numpy.isclose(value, expected)
        assert numpy.isclose(error, spread, rtol=1e-3)

    def test_binary_f1_reads_positive_flags(self):
        rng = numpy.random.default_rng(6)
        truth = rng.uniform(size=200) < 0.4
        predicted = numpy.where(rng.uniform(size=200) < 0.7, truth, ~truth)

        value, error = bootstrap.Sample.studentize(
            "f1", predicted, truth, numpy.arange(200)
        )

        def weighted(t, p, sample_weight=None):
            return sklearn.metrics.f1_score(t, p, sample_weight=sample_weight)

        expected, spread = self.jackknife(weighted, predicted, truth)
        assert numpy.isclose(value, sklearn.metrics.f1_score(truth, predicted))
        assert numpy.isclose(value, expected)
        assert numpy.isclose(error, spread, rtol=1e-3)

    def test_label_metrics_decline_rows_they_cannot_score(self):
        empty = numpy.zeros(4, bool)
        assert influence.Harmonize().measure(empty, empty) is None

    @pytest.mark.parametrize(
        "name", ["f1", "f1_macro", "accuracy", "balanced_accuracy"]
    )
    def test_binary_label_metric_interval_is_studentized(self, name):
        inputs = dataclasses.replace(
            test_diagnostics.Diagnostics.make_clustered_inputs(),
            groups=None,
            metric=metrics.CATALOG.resolve(name, tasks.Task.BINARY),
        )
        sample = bootstrap.Sample.align(inputs)
        exposed, centre = sample.anchor()
        report = bootstrap.Uncertainty().compute(inputs)

        assert exposed is not None and centre is not None
        assert numpy.isclose(centre[0], report["estimate"])
        low, high = report["ci_95"]
        assert low <= report["estimate"] <= high

    def test_smooth_probability_metrics_keep_the_percentile_interval(self):
        inputs = dataclasses.replace(
            test_diagnostics.Diagnostics.make_clustered_inputs(),
            groups=None,
            metric=metrics.CATALOG.resolve("log_loss", tasks.Task.BINARY),
        )
        sample = bootstrap.Sample.align(inputs)
        exposed, centre = sample.anchor()

        assert exposed is None and centre is None

    def test_positive_class_names_the_f1_flags(self):
        cache = caching.Cache.__new__(caching.Replay)
        cache.classes_ = numpy.array(["no", "yes"])
        cache.predictions = pandas.Series(["yes", "no", "yes"])
        cache.probabilities = None
        target = pandas.Series(["yes", "yes", "no"])

        found = influence.Harmonize().responses(cache, target, "yes")

        assert found is not None
        assert numpy.array_equal(found[0], [True, False, True])
        assert numpy.array_equal(found[1], [True, True, False])

    def test_a_sample_at_the_ceiling_gets_the_exact_zero_failure_bound(self):
        """15 queries all at MRR 1 resample only to 1: a [1, 1] interval.

        With none of K units below the ceiling, the exact upper bound of the
        share below it is `1 - 0.025^(1/K)`, and each such unit lowers a mean
        of unit values in [0, 1] by at most 1/K of that share's weight.
        """
        found = resampling.Blocks(rows=15, block=None).edge(
            [1.0, 1.0], 1.0, 95, "mrr"
        )

        assert numpy.isclose(found[0], 0.025 ** (1 / 15))
        assert found[1] == 1.0

    def test_edge_leaves_a_varying_or_unbounded_interval_alone(self):
        assert resampling.Blocks(rows=15, block=None).edge(
            [0.9, 1.0], 1.0, 95, "mrr"
        ) == [0.9, 1.0]
        assert resampling.Blocks(rows=15, block=None).edge(
            [0.5, 0.5], 0.5, 95, "mrr"
        ) == [0.5, 0.5]
        assert resampling.Blocks(rows=15, block=None).edge(
            [0.0, 0.0], 0.0, 95, "qini"
        ) == [
            0.0,
            0.0,
        ]
        low, high = resampling.Blocks(rows=20, block=None).edge(
            [0.0, 0.0], 0.0, 95, "mae"
        )
        assert low == 0.0 and high == 0.0
        low, high = resampling.Blocks(rows=20, block=None).edge(
            [0.0, 0.0], 0.0, 95, "hamming"
        )
        assert low == 0.0 and numpy.isclose(high, 1 - 0.025 ** (1 / 20))

    def test_edge_counts_the_blocks_of_a_series(self):
        low, high = resampling.Blocks(rows=300, block=20).edge(
            [1.0, 1.0], 1.0, 95, "accuracy"
        )
        assert numpy.isclose(low, 0.025 ** (1 / 15)) and high == 1.0
