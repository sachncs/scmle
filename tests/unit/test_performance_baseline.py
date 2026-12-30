"""Tests for the baseline superiority probes (A2) and their paired tests."""

import dataclasses
import itertools

import numpy
import pandas
import pytest
from sklearn import linear_model
from sklearn import metrics

from scmle.contracts import tasks
from scmle.evaluation import diagnostics
from scmle.evaluation.holistic import verdict
from scmle.evaluation.performance import baseline
from tests import planted


class TestClassifier:
    def noise(self, seed):
        """A logistic model fitted to labels independent of every column.

        Args:
            seed: The seed.

        Returns:
            The planted problem.
        """
        draw = planted.Draw(seed, 400)
        labels = pandas.Series(draw.rng.integers(0, 2, 800))
        return planted.Planted.split(
            draw, labels, linear_model.LogisticRegression(), defect="noise"
        )

    @pytest.mark.parametrize("seed", [0, 1])
    def test_model_on_noise_shows_no_improvement(self, seed):
        found = verdict.Verdict.decode(
            baseline.Classifier().compute(self.noise(seed).inputs())
        )
        assert found.status is verdict.Status.FAIL
        assert found.low is not None and found.low <= 0.0
        assert found.threshold == verdict.Lead(name="margin", value=0.0)

    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_clean_twin_beats_the_prior(self, seed):
        found = verdict.Verdict.decode(
            baseline.Classifier().compute(
                planted.Planted.binary(seed=seed).inputs()
            )
        )
        assert found.status is verdict.Status.PASS
        assert found.detail["test"] == "delong"
        assert found.detail["pvalue"] < 0.05
        assert found.detail["simple"]["kept"] > 0

    def test_multiclass_is_compared_without_delong(self):
        found = baseline.Classifier().compute(
            planted.Planted.multiclass().inputs()
        )
        assert found["status"] == "pass"
        assert "test" not in found["detail"]

    def test_without_labels_it_is_unassessable(self):
        found = baseline.Classifier().compute(
            planted.Planted.binary().inputs(labels=None)
        )
        assert found["status"] == "unassessable"
        assert "development rows and labels" in found["reason"]

    def test_regression_is_not_its_task(self):
        found = baseline.Classifier().compute(
            planted.Planted.regression().inputs()
        )
        assert found["status"] == "unassessable"

    def test_deadline_mid_bootstrap_is_truncated(self, monkeypatch):
        ticks = itertools.count()
        monkeypatch.setattr(
            diagnostics.Input, "clock", staticmethod(lambda: next(ticks))
        )
        found = baseline.Classifier().compute(
            planted.Planted.binary().inputs(deadline=30.0)
        )
        assert found["status"] == "truncated"
        assert "simple" not in found["detail"]


class TestRegressor:
    def test_model_on_noise_shows_no_improvement(self):
        draw = planted.Draw(3, 400)
        target = pandas.Series(draw.rng.normal(size=800))
        problem = planted.Planted.split(
            draw,
            target,
            linear_model.Ridge(),
            tasks.Task.REGRESSION,
        )
        found = baseline.Regressor().compute(problem.inputs())
        assert found["status"] == "fail"

    def test_clean_twin_beats_the_mean(self):
        found = baseline.Regressor().compute(
            planted.Planted.regression().inputs()
        )
        assert found["status"] == "pass"
        assert "test" not in found["detail"]

    def test_series_reports_diebold_mariano(self):
        found = baseline.Regressor().compute(
            planted.Planted.regression().inputs(temporal=True)
        )
        assert found["status"] == "pass"
        assert found["detail"]["test"] == "diebold"
        assert found["detail"]["pvalue"] < 0.05


class TestDelong:
    def test_matches_the_auc_difference(self):
        rng = numpy.random.default_rng(0)
        truth = rng.integers(0, 2, 300)
        first = truth + rng.normal(0, 0.8, 300)
        second = truth + rng.normal(0, 2.0, 300)
        difference, chance = baseline.Delong(truth=truth).compare(first, second)
        expected = metrics.roc_auc_score(truth, first) - metrics.roc_auc_score(
            truth, second
        )
        assert difference == pytest.approx(expected)
        assert chance is not None and chance < 0.05

    def test_identical_scores_have_no_variance(self):
        truth = numpy.array([0, 1, 0, 1, 1])
        scores = numpy.array([0.1, 0.9, 0.3, 0.7, 0.4])
        difference, chance = baseline.Delong(truth=truth).compare(
            scores, scores
        )
        assert difference == 0.0 and chance is None

    def test_one_class_gives_no_test(self):
        found = baseline.Delong(truth=numpy.ones(4)).compare(
            numpy.arange(4.0), numpy.arange(4.0)
        )
        assert found[1] is None


class TestDiebold:
    def test_short_series_gives_no_test(self):
        assert baseline.Diebold(differential=numpy.ones(2)).pvalue()[1] is None

    def test_constant_advantage_has_no_variance(self):
        found = baseline.Diebold(differential=numpy.ones(30)).pvalue()
        assert found[1] is None


class TestLead:
    def test_breached_unless_the_lower_bound_clears(self):
        bar = verdict.Lead(name="margin", value=0.0)
        assert bar.breached(0.0, 1.0)
        assert not bar.breached(0.01, 1.0)
        assert verdict.Threshold.decode(bar.encode()) == bar
        assert dataclasses.replace(bar, value=0.5).breached(0.4, 0.9)
