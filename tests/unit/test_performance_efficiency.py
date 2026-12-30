"""Tests for the serving-cost probes (M3)."""

import dataclasses
import itertools
import time

import numpy
import pytest
from scipy import stats

from scmle.evaluation import diagnostics
from scmle.evaluation import resources
from scmle.evaluation.holistic import verdict
from scmle.evaluation.performance import efficiency
from tests import planted


class Slow:
    """A fitted model that sleeps before every prediction.

    Attributes:
        base: The fitted model.
        pause: Seconds slept per call.
        classes_: The base model's classes.
    """

    def __init__(self, base, pause):
        """Wraps a fitted model.

        Args:
            base: The fitted model.
            pause: Seconds slept per call.
        """
        self.base = base
        self.pause = pause
        self.classes_ = base.classes_

    def predict(self, features):
        """Sleeps, then predicts.

        Args:
            features: Rows to predict.

        Returns:
            The base model's labels.
        """
        time.sleep(self.pause)
        return self.base.predict(features)


class TestLatency:
    def test_slow_model_breaks_the_limit(self, monkeypatch):
        monkeypatch.setattr(efficiency.Latency, "timed", 80)
        problem = planted.Planted.binary(rows=100)
        slow = dataclasses.replace(
            problem, estimator=Slow(problem.estimator, 0.02)
        )
        limits = resources.Constraints(latency=5.0)
        found = verdict.Verdict.decode(
            efficiency.Latency(limits).compute(slow.inputs())
        )
        assert found.status is verdict.Status.FAIL
        assert found.low is not None and found.low > 5.0
        assert found.detail["basis"].startswith("estimate")

    def test_fast_model_is_within_the_limit(self, monkeypatch):
        monkeypatch.setattr(efficiency.Latency, "timed", 80)
        limits = resources.Constraints(latency=200.0)
        found = verdict.Verdict.decode(
            efficiency.Latency(limits).compute(
                planted.Planted.binary(rows=100).inputs()
            )
        )
        assert found.status is verdict.Status.PASS
        assert found.detail["p50"] <= found.detail["p95"]
        assert found.detail["throughput"] > 0

    def test_headroom_scales_the_statistic(self, monkeypatch):
        monkeypatch.setattr(efficiency.Latency, "timed", 80)
        problem = planted.Planted.binary(rows=100)
        slow = dataclasses.replace(
            problem, estimator=Slow(problem.estimator, 0.004)
        )
        limits = resources.Constraints(latency=6.0, headroom=4.0)
        found = efficiency.Latency(limits).compute(slow.inputs())
        assert found["status"] == "fail"
        assert found["statistic"] > 4 * 4.0

    def test_without_a_limit_it_reports_the_measurement(self, monkeypatch):
        monkeypatch.setattr(efficiency.Latency, "timed", 40)
        found = efficiency.Latency().compute(
            planted.Planted.regression(rows=100).inputs()
        )
        assert found["status"] == "unassessable"
        assert found["statistic"] is not None
        assert "no latency limit" in found["reason"]

    def test_deadline_mid_timing_is_truncated(self, monkeypatch):
        ticks = itertools.count()
        monkeypatch.setattr(
            diagnostics.Input, "clock", staticmethod(lambda: next(ticks))
        )
        found = efficiency.Latency(resources.Constraints(latency=5.0)).compute(
            planted.Planted.binary(rows=100).inputs(deadline=10.0)
        )
        assert found["status"] == "truncated"
        assert 0 < found["detail"]["done"] < found["detail"]["planned"]

    def test_quantile_bounds_are_the_binomial_order_statistics(self):
        timings = list(numpy.arange(1.0, 201.0))
        found = efficiency.Latency.quantile(timings, 0.95)
        lower = int(stats.binom.ppf(0.025, 200, 0.95))
        upper = int(stats.binom.ppf(0.975, 200, 0.95)) + 1
        assert found.low == timings[lower - 1]
        assert found.high == timings[upper - 1]
        assert efficiency.Latency.quantile(timings, 0.99).high is None
        assert efficiency.Latency.quantile([], 0.5).estimate is None


class TestFootprint:
    @pytest.mark.parametrize(
        ("problem", "status"),
        [
            (planted.Planted.overfit, "fail"),
            (planted.Planted.binary, "pass"),
        ],
    )
    def test_size_is_held_to_the_limit(self, problem, status):
        limits = resources.Constraints(size=0.05)
        found = efficiency.Footprint(limits).compute(problem(rows=200).inputs())
        assert found["status"] == status
        assert found["low"] == found["high"] == found["statistic"]

    def test_without_a_limit_it_reports_the_size(self):
        found = efficiency.Footprint().compute(
            planted.Planted.binary(rows=100).inputs()
        )
        assert found["status"] == "unassessable"
        assert found["statistic"] > 0
