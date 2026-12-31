"""Tests for resource measurement and limits."""

import numpy
import pandas
import pytest
from sklearn import dummy
from sklearn import ensemble
from sklearn import linear_model

from scmle.evaluation import resources


class TestResources:
    """The resources tests."""

    @staticmethod
    def fitted(model, rows=300):
        rng = numpy.random.default_rng(0)
        features = pandas.DataFrame(
            {"a": rng.normal(size=rows), "b": rng.normal(size=rows)}
        )
        target = pandas.Series((features.a > 0).astype(int))
        return model.fit(features, target), features

    def test_bigger_models_are_larger_and_slower(self):
        small, features = self.fitted(linear_model.LogisticRegression())
        large = self.fitted(
            ensemble.RandomForestClassifier(n_estimators=300, random_state=0)
        )[0]
        tiny = resources.Usage.measure(small, features)
        big = resources.Usage.measure(large, features)
        assert big.size > 10 * tiny.size
        assert big.latency > tiny.latency
        assert tiny.timed == resources.LATENCY_ROWS and "python" in tiny.machine

    def test_measurement_does_not_modify_the_model_or_data(self):
        model, features = self.fitted(dummy.DummyClassifier())
        before = features.copy()
        resources.Usage.measure(model, features)
        pandas.testing.assert_frame_equal(features, before)

    def test_limits_report_each_violation(self):
        usage = resources.Usage(size=5.0, latency=20.0, timed=30, machine="m")
        assert resources.Constraints().violations(usage) == []
        assert not resources.Constraints().active
        limits = resources.Constraints(size=1.0, latency=10.0)
        broken = limits.violations(usage)
        assert limits.active and len(broken) == 2
        assert "size" in broken[0] and "latency" in broken[1]
        assert resources.Constraints(size=10.0).violations(usage) == []

    def test_usage_serializes(self):
        usage = resources.Usage(size=1.5, latency=2.5, timed=30, machine="m")
        assert usage.encode() == {
            "size": 1.5,
            "latency": 2.5,
            "timed": 30,
            "machine": "m",
        }
        assert pytest.approx(usage.size) == 1.5
