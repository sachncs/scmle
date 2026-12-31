"""Tests for the confusion-rate family (C5) and the base-rate grid (C20)."""

import itertools

import numpy
import pandas

from scmle.evaluation import diagnostics
from scmle.evaluation.fairness import dataset
from scmle.evaluation.fairness import family
from scmle.evaluation.fairness import settings
from scmle.evaluation.holistic import verdict
from tests import planted


class Split:
    """A model exact for group 1 and a fair coin for group 0.

    Both groups are selected at about their shared base rate of 0.5, so
    the statistical parity gap today is near 0; but group 1's decisions
    track the label (Youden index 1) and group 0's do not (index 0), so
    moving the base rate by delta moves group 1's selection rate by delta
    and group 0's by nothing.

    Attributes:
        truth: The evaluation target, by row index.
        classes_: The classes.
    """

    classes_ = numpy.array([0, 1])

    def __init__(self, truth: pandas.Series) -> None:
        self.truth = truth

    def predict(self, features):
        coin = numpy.random.default_rng(7).integers(0, 2, len(features))
        known = self.truth.reindex(features.index).to_numpy()
        return numpy.where(features["group"].to_numpy() == 1, known, coin)


class TestFamily:
    def test_planted_bias_fails_with_holm(self):
        report = family.Family().compute(
            planted.Planted.biased(seed=0, rows=1000).inputs()
        )
        found = verdict.Verdict.decode(report)
        assert found.status is verdict.Status.FAIL
        assert found.detail["pvalue"] < family.Family.alpha
        assert set(found.detail["rates"]) == set(family.RATES)
        assert found.detail["tradeoff"].startswith("base rates differ")

    def test_clean_twin_passes(self):
        for seed in range(3):
            problem = planted.Planted.binary(seed=seed, rows=2000)
            report = family.Family().compute(problem.inputs())
            assert report["status"] == "pass", (seed, report["reason"])
            assert "tradeoff" not in report["detail"]

    def test_several_comparisons_keep_every_rate(self):
        problem = planted.Planted.multiclass(seed=0, rows=600)
        report = family.Family().compute(problem.inputs())
        rates = report["detail"]["rates"]
        assert len(rates) == 3 * len(family.RATES)
        assert "fpr.2" in rates

    def test_small_groups_never_pass(self):
        for seed in range(3):
            problem = planted.Planted.binary(seed=seed, rows=300)
            report = family.Family().compute(problem.inputs())
            assert report["status"] != "pass", seed

    def test_regression_is_unassessable(self):
        report = family.Family().compute(planted.Planted.regression().inputs())
        assert report["status"] == "unassessable"

    def test_deadline_mid_bootstrap_is_truncated(self, monkeypatch):
        ticks = itertools.count()
        monkeypatch.setattr(
            diagnostics.Input, "clock", staticmethod(lambda: next(ticks))
        )
        inputs = planted.Planted.biased().inputs(deadline=100.0)
        assert family.Family().compute(inputs)["status"] == "truncated"


class TestShift:
    def test_planted_bias_fails(self):
        report = family.Shift().compute(
            planted.Planted.biased(seed=0, rows=1000).inputs()
        )
        assert report["status"] == "fail"
        assert report["detail"]["stress"] == family.Shift.stress

    def test_clean_twin_passes(self):
        for seed in range(3):
            problem = planted.Planted.binary(seed=seed, rows=1000)
            report = family.Shift().compute(problem.inputs())
            assert report["status"] == "pass", (seed, report["reason"])

    def test_grid_finds_a_gap_hidden_at_todays_base_rate(self):
        problem = planted.Planted.binary(seed=0, rows=2000)
        inputs = problem.inputs(estimator=Split(problem.target))
        panel = dataset.Panel.build(inputs)
        bridge, item = panel.pairs()[0]
        today = abs(bridge.metric(item).statistical_parity_difference())
        assert today < settings.PARITY / 2
        found = verdict.Verdict.decode(family.Shift().compute(inputs))
        assert found.status is verdict.Status.FAIL, found.reason
        assert found.low > settings.PARITY

    def test_undeclared_sensitive_is_unassessable(self):
        report = family.Shift().compute(
            planted.Planted.binary().inputs(sensitive=())
        )
        assert report["status"] == "unassessable"

    def test_passed_deadline_is_skipped(self):
        inputs = planted.Planted.biased().inputs(
            deadline=diagnostics.Input.clock() - 1.0
        )
        assert family.Shift().compute(inputs)["status"] == "skipped"

    def test_deadline_mid_bootstrap_is_truncated(self, monkeypatch):
        ticks = itertools.count()
        monkeypatch.setattr(
            diagnostics.Input, "clock", staticmethod(lambda: next(ticks))
        )
        inputs = planted.Planted.biased().inputs(deadline=100.0)
        assert family.Shift().compute(inputs)["status"] == "truncated"
