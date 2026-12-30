"""Tests for the B3 templated minimum functionality probe."""

import dataclasses
import itertools

from sklearn import linear_model

from scmle.contracts import tasks
from scmle.evaluation import diagnostics
from scmle.evaluation.behaviour import functionality
from scmle.evaluation.holistic import verdict
from tests import planted


class TestFunctionality:
    templates = (
        functionality.Template(
            name="high",
            fixed={"signal": 2.5},
            expectation=functionality.Label(value=1),
        ),
        functionality.Template(
            name="low",
            fixed={"signal": -2.5},
            expectation=functionality.Label(value=0),
        ),
    )

    def verdict(self, problem, templates=templates, **changes):
        detector = functionality.Functionality(templates)
        return verdict.Verdict.decode(
            detector.compute(problem.inputs(**changes))
        )

    def zeroed(self, seed):
        """The clean problem refitted with its key feature zeroed."""
        clean = planted.Planted.binary(seed=seed)
        blind = clean.reference.assign(signal=0.0)
        model = linear_model.LogisticRegression().fit(blind, clean.labels)
        return dataclasses.replace(clean, estimator=model, defect="zeroed")

    def test_zeroed_key_feature_fails(self):
        for seed in range(3):
            found = self.verdict(self.zeroed(seed))
            assert found.status is verdict.Status.FAIL, seed
            assert found.high < functionality.Functionality.capability

    def test_clean_twins_pass(self):
        for seed in range(3):
            found = self.verdict(planted.Planted.binary(seed=seed))
            assert found.status is verdict.Status.PASS, seed
            assert found.detail["templates"]["high"]["passed"] == 100
            assert found.detail["level"] == 0.975

    def test_regression_band(self):
        band = functionality.Template(
            name="high",
            fixed={"signal": 2.0},
            expectation=functionality.Band(low=4.0, high=8.0),
        )
        found = self.verdict(planted.Planted.regression(), (band,))
        assert found.status is verdict.Status.PASS
        wrong = dataclasses.replace(
            band, expectation=functionality.Band(low=-8.0, high=-4.0)
        )
        found = self.verdict(planted.Planted.regression(), (wrong,))
        assert found.status is verdict.Status.FAIL

    def test_straddling_capability_is_unassessable(self):
        strict = tuple(
            dataclasses.replace(template, capability=0.99)
            for template in self.templates
        )
        found = self.verdict(planted.Planted.binary(), strict)
        assert found.status is verdict.Status.UNASSESSABLE
        assert "straddles" in found.reason

    def test_no_templates_is_unassessable(self):
        found = self.verdict(planted.Planted.binary(), ())
        assert found.status is verdict.Status.UNASSESSABLE
        assert "no capability templates" in found.reason

    def test_absent_pinned_column_is_unassessable(self):
        template = dataclasses.replace(self.templates[0], fixed={"absent": 1})
        found = self.verdict(planted.Planted.binary(), (template,))
        assert found.status is verdict.Status.UNASSESSABLE

    def test_uncovered_task_is_unassessable(self):
        found = self.verdict(planted.Planted.binary(), task=tasks.Task.FORECAST)
        assert found.status is verdict.Status.UNASSESSABLE

    def test_deadline_truncates_between_templates(self, monkeypatch):
        ticks = itertools.count()
        monkeypatch.setattr(
            diagnostics.Input, "clock", staticmethod(lambda: next(ticks))
        )
        found = self.verdict(planted.Planted.binary(), deadline=1.0)
        assert found.status is verdict.Status.TRUNCATED
        assert found.detail["done"] == 1 and found.detail["planned"] == 2
