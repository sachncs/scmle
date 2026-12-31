"""Tests for the regression residual gap (C15)."""

import itertools

import numpy

from scmle.evaluation import diagnostics
from scmle.evaluation.fairness import regression
from scmle.evaluation.holistic import verdict
from tests import planted


class Offset:
    """A regressor whose predictions are raised for group 1 only.

    Attributes:
        base: The fitted regressor.
        offset: Added to the prediction of group 1 rows.
    """

    def __init__(self, base, offset):
        self.base = base
        self.offset = offset

    def predict(self, features):
        raised = self.offset * (features["group"].to_numpy() == 1)
        return numpy.asarray(self.base.predict(features)) + raised


class TestResidual:
    def test_offset_for_one_group_fails(self):
        for seed in range(3):
            problem = planted.Planted.regression(seed=seed)
            inputs = problem.inputs(estimator=Offset(problem.estimator, 1.5))
            found = verdict.Verdict.decode(
                regression.Residual().compute(inputs)
            )
            assert found.status is verdict.Status.FAIL, seed
            assert found.low > regression.Residual.bias

    def test_clean_twin_passes(self):
        for seed in range(3):
            report = regression.Residual().compute(
                planted.Planted.regression(seed=seed).inputs()
            )
            assert report["status"] == "pass", (seed, report["reason"])
            assert {"absolute", "squared"} <= set(report["detail"])

    def test_classification_is_unassessable(self):
        report = regression.Residual().compute(
            planted.Planted.binary().inputs()
        )
        assert report["status"] == "unassessable"

    def test_constant_target_is_unassessable(self):
        problem = planted.Planted.regression()
        inputs = problem.inputs(target=problem.target * 0.0)
        report = regression.Residual().compute(inputs)
        assert report["status"] == "unassessable"
        assert "constant" in report["reason"]

    def test_tiny_groups_never_pass(self):
        problem = planted.Planted.regression(rows=400)
        noisy = Offset(problem.estimator, 0.0)
        inputs = problem.inputs(
            estimator=noisy,
            features=problem.features.iloc[:12].reset_index(drop=True),
            target=problem.target.iloc[:12].reset_index(drop=True),
        )
        report = regression.Residual().compute(inputs)
        assert report["status"] != "pass"

    def test_deadline_mid_bootstrap_is_truncated(self, monkeypatch):
        ticks = itertools.count()
        monkeypatch.setattr(
            diagnostics.Input, "clock", staticmethod(lambda: next(ticks))
        )
        problem = planted.Planted.regression()
        report = regression.Residual().compute(problem.inputs(deadline=100.0))
        assert report["status"] == "truncated"

    def test_passed_deadline_is_skipped(self):
        problem = planted.Planted.regression()
        inputs = problem.inputs(deadline=diagnostics.Input.clock() - 1.0)
        assert regression.Residual().compute(inputs)["status"] == "skipped"
