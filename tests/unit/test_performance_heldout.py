"""Tests for the held-out floor (A1) and the split-design gap (K8) probes."""

import dataclasses
import itertools

import numpy
import pandas
import pytest
from sklearn import ensemble

from scmle.contracts import tasks
from scmle.evaluation import diagnostics
from scmle.evaluation.holistic import verdict
from scmle.evaluation.performance import heldout
from tests import planted


class TestHeldout:
    def run(self, problem, floor=0.80, **changes):
        report = heldout.Heldout(floor=floor).compute(problem.inputs(**changes))
        return verdict.Verdict.decode(report)

    def test_overfit_model_falls_below_the_floor(self):
        found = self.run(planted.Planted.overfit(seed=1))
        assert found.status is verdict.Status.FAIL
        assert found.high is not None and found.high < 0.80
        assert found.detail["pvalue"] > 0.5
        assert found.threshold == verdict.Floor(name="floor", value=0.80)

    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_clean_twin_clears_the_floor(self, seed):
        found = self.run(planted.Planted.binary(seed=seed))
        assert found.status is verdict.Status.PASS
        assert found.low is not None and found.low >= 0.80
        assert found.detail["pvalue"] < 0.05

    def test_minimised_metric_holds_a_ceiling(self):
        found = self.run(planted.Planted.regression(), floor=0.6)
        assert found.status is verdict.Status.PASS
        assert found.threshold == verdict.Ceiling(name="floor", value=0.6)
        assert self.run(planted.Planted.regression(), floor=0.3).status is (
            verdict.Status.FAIL
        )

    def test_straddled_floor_is_unassessable(self):
        clean = planted.Planted.binary()
        estimate = self.run(clean).statistic
        found = self.run(clean, floor=estimate)
        assert found.status is verdict.Status.UNASSESSABLE
        assert "straddles" in found.reason
        assert found.statistic == pytest.approx(estimate)

    def test_undeclared_floor_reports_the_metric(self):
        found = self.run(planted.Planted.binary(), floor=None)
        assert found.status is verdict.Status.UNASSESSABLE
        assert found.statistic is not None and found.low is not None
        assert "no performance floor" in found.reason

    def test_uncovered_task_is_unassessable(self):
        problem = planted.Planted.binary()
        found = self.run(problem, task=tasks.Task.SURVIVAL)
        assert found.status is verdict.Status.UNASSESSABLE

    def test_deadline_mid_bootstrap_is_truncated(self, monkeypatch):
        ticks = itertools.count()
        monkeypatch.setattr(
            diagnostics.Input, "clock", staticmethod(lambda: next(ticks))
        )
        found = self.run(planted.Planted.binary(), deadline=60.0)
        assert found.status is verdict.Status.TRUNCATED
        assert 0 < found.detail["done"] < found.detail["planned"]

    def test_passed_deadline_is_skipped(self):
        problem = planted.Planted.binary()
        found = self.run(problem, deadline=diagnostics.Input.clock() - 1.0)
        assert found.status is verdict.Status.SKIPPED


class TestSplits:
    def entities(self, seed, leak):
        """Rows of 20 entities each; with a leak, the label is per entity.

        Args:
            seed: The seed.
            leak: Whether each entity's label is fixed by an entity code.

        Returns:
            A forest fitted on the first half and the evaluation input with
            entity groups.
        """
        rng = numpy.random.default_rng(seed)
        count = 800
        entity = numpy.repeat(numpy.arange(count // 20), 20)
        code = rng.normal(size=count // 20)[entity]
        signal = rng.normal(size=count)
        if leak:
            label = (rng.normal(size=count // 20)[entity] > 0).astype(int)
        else:
            label = (signal + rng.normal(0, 0.5, count) > 0).astype(int)
        frame = pandas.DataFrame({"signal": signal, "code": code})
        draw = planted.Draw(seed, 400)
        draw.frame = frame
        problem = planted.Planted.split(
            draw,
            pandas.Series(label),
            ensemble.RandomForestClassifier(n_estimators=30, random_state=seed),
        )
        groups = pandas.Series(entity[400:])
        return problem.inputs(groups=groups, sensitive=())

    def test_entity_leak_flatters_the_random_split(self):
        found = verdict.Verdict.decode(
            heldout.Splits().compute(self.entities(0, leak=True))
        )
        assert found.status is verdict.Status.FAIL
        assert found.low is not None and found.low > 0.0
        assert found.detail["design"] == "groups"

    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_clean_twin_shows_no_gap(self, seed):
        found = verdict.Verdict.decode(
            heldout.Splits().compute(self.entities(seed, leak=False))
        )
        assert found.status is verdict.Status.PASS

    def test_without_groups_or_order_it_is_unassessable(self):
        found = heldout.Splits().compute(planted.Planted.binary().inputs())
        assert found["status"] == "unassessable"
        assert "no groups" in found["reason"]

    def test_too_few_groups_are_refused(self):
        inputs = planted.Planted.binary().inputs(
            groups=pandas.Series(numpy.arange(400) % 3)
        )
        found = heldout.Splits().compute(inputs)
        assert found["status"] == "unassessable"
        assert "fewer than 5 folds" in found["reason"]

    def test_series_uses_contiguous_folds(self):
        found = heldout.Splits().compute(
            planted.Planted.binary().inputs(temporal=True)
        )
        assert found["detail"]["design"] == "time"
        assert found["status"] in {"pass", "fail"}

    def test_unscorable_folds_are_refused_not_passed(self, monkeypatch):
        inputs = self.entities(0, leak=True)
        monkeypatch.setattr(
            type(inputs.metric), "score", lambda *args: float("nan")
        )
        found = heldout.Splits().compute(inputs)
        assert found["status"] == "unassessable"
        assert "scorable folds" in found["reason"]
        assert found["detail"]["unscorable"] == [5, 5]

    def test_deadline_between_refits_is_truncated(self, monkeypatch):
        ticks = itertools.count()
        monkeypatch.setattr(
            diagnostics.Input, "clock", staticmethod(lambda: next(ticks))
        )
        inputs = dataclasses.replace(self.entities(0, leak=True), deadline=4.0)
        found = heldout.Splits().compute(inputs)
        assert found["status"] == "truncated"
        assert 0 < found["detail"]["done"] < found["detail"]["planned"] == 10
