"""The studentized interval of average precision (claim C3).

Average precision has a closed-form influence (the infinitesimal
jackknife of scikit-learn's step-wise precision-recall area), so its
interval is the bootstrap-t interval with a standard error clustered by
group (`influence.Precision`).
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
from tests.unit import test_diagnostics


class TestPrecision:
    """Average precision, its influence and the interval it studentizes."""

    def jackknife(self, values, truth, units):
        """The clustered infinitesimal-jackknife error, the slow way.

        Args:
            values: Scores of the positive class.
            truth: Positive flags.
            units: Independent unit of each row.

        Returns:
            Average precision and its standard error from a finite
            difference of scikit-learn's weighted average precision.
        """
        centre = sklearn.metrics.average_precision_score(truth, values)
        step = 1e-6
        effects = numpy.empty(len(values))
        for row in range(len(values)):
            weights = numpy.ones(len(values))
            weights[row] += step
            moved = sklearn.metrics.average_precision_score(
                truth, values, sample_weight=weights
            )
            effects[row] = (moved - centre) / step
        labels = numpy.unique(units)
        sums = numpy.array([effects[units == u].sum() for u in labels])
        count = len(labels)
        return centre, numpy.sqrt(count / (count - 1) * (sums**2).sum())

    def test_influence_matches_scikit_learn_with_ties(self):
        rng = numpy.random.default_rng(0)
        values = numpy.round(rng.normal(size=150), 1)  # ties on purpose
        truth = rng.uniform(size=150) < 1 / (1 + numpy.exp(-2 * values))
        units = numpy.repeat(numpy.arange(30), 5)

        value, error = bootstrap.Sample.studentize(
            "pr_auc", values, truth, units
        )

        expected, spread = self.jackknife(values, truth, units)
        assert value == pytest.approx(expected)
        assert error == pytest.approx(spread, rel=1e-4)

    def test_influences_sum_to_zero_and_no_positive_declines(self):
        values = numpy.array([0.9, 0.4, 0.4, 0.1])
        truth = numpy.array([True, False, True, False])

        ignored, effects = influence.Precision().measure(values, truth)

        assert effects.sum() == pytest.approx(0.0)
        assert (
            influence.Precision().measure(values, numpy.zeros(4, bool)) is None
        )

    def test_named_positive_class_reads_its_own_column(self):
        cache = caching.Cache.__new__(caching.Replay)
        cache.classes_ = numpy.array(["no", "yes"])
        cache.predictions = pandas.Series(["yes", "no", "yes"])
        cache.probabilities = pandas.DataFrame(
            [[0.2, 0.8], [0.7, 0.3], [0.4, 0.6]]
        )
        target = pandas.Series(["yes", "no", "no"])

        found = influence.Precision().responses(cache, target, "no")

        assert found is not None
        assert numpy.allclose(found[0], [0.2, 0.7, 0.4])
        assert numpy.array_equal(found[1], [False, True, True])

    def test_grouped_interval_is_studentized_around_the_scorer(self):
        inputs = dataclasses.replace(
            test_diagnostics.Diagnostics.make_clustered_inputs(),
            metric=metrics.CATALOG.resolve("pr_auc", tasks.Task.BINARY),
        )
        sample = bootstrap.Sample.align(inputs)
        exposed, centre = sample.anchor()
        report = bootstrap.Uncertainty().compute(inputs)

        assert exposed is not None and centre is not None
        assert centre[0] == pytest.approx(report["estimate"])
        low, high = report["ci_95"]
        assert low <= report["estimate"] <= high
