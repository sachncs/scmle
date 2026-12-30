"""Tests for the B2 monotonicity probe."""

import dataclasses
import itertools

import numpy
from sklearn import ensemble
from sklearn import svm
from sklearn import tree

from scmle.contracts import data
from scmle.contracts import tasks
from scmle.evaluation import diagnostics
from scmle.evaluation.behaviour import directional
from scmle.evaluation.holistic import verdict
from tests import planted


class TestMonotonicity:
    def verdict(self, problem, directions=None, **changes):
        detector = directional.Monotonicity(directions)
        return verdict.Verdict.decode(
            detector.compute(problem.inputs(**changes))
        )

    def sliced(self, model):
        """A problem whose label falls with `signal` in a 10% slice."""
        draw = planted.Draw(0, 400)
        sliced = draw.frame.noise > 1.28
        shift = numpy.where(sliced, -2.0 * draw.frame.signal, 0.0)
        target = draw.label(0.3, shift)
        return planted.Planted.split(draw, target, model, defect="reversed")

    def test_slice_reversal_fails(self):
        model = tree.DecisionTreeClassifier(max_depth=6, random_state=0)
        found = self.verdict(self.sliced(model), {"signal": 1})
        assert found.status is verdict.Status.FAIL
        assert found.detail["features"]["signal"]["violating"] > 0
        assert found.threshold.name == "violations"

    def test_monotone_constrained_learner_passes_exactly(self):
        model = ensemble.HistGradientBoostingClassifier(
            max_iter=30, monotonic_cst={"signal": 1}, random_state=0
        )
        found = self.verdict(self.sliced(model), {"signal": 1})
        assert found.status is verdict.Status.PASS
        assert found.statistic == 0.0

    def test_wrong_declared_direction_fails(self):
        found = self.verdict(planted.Planted.binary(), {"signal": -1})
        assert found.status is verdict.Status.FAIL
        assert found.statistic == 1.0

    def test_clean_twins_pass(self):
        for seed in range(3):
            for make in (planted.Planted.binary, planted.Planted.regression):
                found = self.verdict(make(seed=seed), {"signal": 1})
                assert found.status is verdict.Status.PASS, (make, seed)

    def test_plan_constraints_are_read_by_default(self):
        problem = planted.Planted.binary()
        plan = data.Blueprint(
            numeric=tuple(problem.features.columns),
            categorical=(),
            monotonic={"signal": -1},
        )
        found = self.verdict(problem, plan=plan)
        assert found.status is verdict.Status.FAIL

    def test_no_directions_is_unassessable(self):
        found = self.verdict(planted.Planted.binary())
        assert found.status is verdict.Status.UNASSESSABLE
        assert "no monotone directions" in found.reason

    def test_malformed_direction_is_unassessable(self):
        found = self.verdict(planted.Planted.binary(), {"signal": 2})
        assert found.status is verdict.Status.UNASSESSABLE
        found = self.verdict(planted.Planted.binary(), {"absent": 1})
        assert found.status is verdict.Status.UNASSESSABLE

    def test_constant_feature_is_unassessable(self):
        clean = planted.Planted.binary()
        flat = clean.features.assign(group=1)
        found = self.verdict(
            dataclasses.replace(clean, features=flat), {"group": 1}
        )
        assert found.status is verdict.Status.UNASSESSABLE
        assert found.detail["features"]["group"] == {"flat": True}

    def test_classifier_without_probabilities_is_unassessable(self):
        clean = planted.Planted.binary()
        model = svm.LinearSVC().fit(clean.reference, clean.labels)
        found = self.verdict(
            dataclasses.replace(clean, estimator=model), {"signal": 1}
        )
        assert found.status is verdict.Status.UNASSESSABLE
        assert "no probabilities" in found.reason

    def test_multiclass_is_unassessable(self):
        found = self.verdict(planted.Planted.multiclass(), {"signal": 1})
        assert found.status is verdict.Status.UNASSESSABLE
        assert found.reason.startswith("no method")

    def test_deadline_truncates_between_features(self, monkeypatch):
        ticks = itertools.count()
        monkeypatch.setattr(
            diagnostics.Input, "clock", staticmethod(lambda: next(ticks))
        )
        found = self.verdict(
            planted.Planted.binary(), {"signal": 1, "noise": 1}, deadline=1.0
        )
        assert found.status is verdict.Status.TRUNCATED
        assert found.detail["done"] == 1 and found.detail["planned"] == 2

    def test_every_covered_task_has_a_score(self):
        assert directional.Response.covered() == frozenset(
            {tasks.Task.BINARY, tasks.Task.REGRESSION}
        )
