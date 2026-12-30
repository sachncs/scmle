"""Tests for the poisoning red-team probes E1-E3.

Each probe meets a planted defect it must fail on, a clean twin it must
pass, the refusals it owes, and a deadline that cuts it short. The
deadline tests replace `diagnostics.Input.clock` with a counter, so a
deadline is a number of clock readings.
"""

import dataclasses
import itertools

import numpy
import pandas
import pytest
from sklearn import base
from sklearn import compose
from sklearn import ensemble
from sklearn import linear_model
from sklearn import pipeline

from scmle.evaluation import diagnostics
from scmle.evaluation.adversarial import poisoning
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict
from tests import planted


class Prior(base.BaseEstimator, base.ClassifierMixin):
    """A fragile learner whose boundary overreacts to the label prior.

    It predicts the last class when `signal` exceeds 20 times the gap
    between one half and the training share of that class, so moving a
    few target labels moves its boundary far: a planted amplifier.
    """

    def fit(self, features: pandas.DataFrame, labels: numpy.ndarray) -> "Prior":
        """Learns the classes and the share of the last one.

        Args:
            features: Development rows (unused beyond their length).
            labels: Development labels.

        Returns:
            The fitted learner.
        """
        labels = numpy.asarray(labels)
        self.classes_ = numpy.unique(labels)
        self.share = float(numpy.mean(labels == self.classes_[-1]))
        return self

    def predict_proba(self, features: pandas.DataFrame) -> numpy.ndarray:
        """Scores rows by `signal` against the prior-driven boundary.

        Args:
            features: Rows to score.

        Returns:
            Two columns of class probabilities.
        """
        score = features["signal"].to_numpy() - 20 * (0.5 - self.share)
        positive = 1 / (1 + numpy.exp(-3 * score))
        return numpy.column_stack([1 - positive, positive])

    def predict(self, features: pandas.DataFrame) -> numpy.ndarray:
        """The more probable class.

        Args:
            features: Rows to score.

        Returns:
            The predicted class of each row.
        """
        return self.classes_[self.predict_proba(features).argmax(axis=1)]


class Problems:
    """Variants of the planted binary problem the probes need."""

    def refit(
        self, problem: planted.Planted, model, defect: str
    ) -> planted.Planted:
        """The problem with another model fitted on its development rows.

        Args:
            problem: The planted problem.
            model: The unfitted model.
            defect: The defect name.

        Returns:
            The problem with the fitted model.
        """
        fitted = model.fit(problem.reference, problem.labels)
        return dataclasses.replace(problem, estimator=fitted, defect=defect)

    def forest(self, seed: int) -> planted.Planted:
        """A forest on the clean problem: it learns any trigger.

        Args:
            seed: The seed.

        Returns:
            The problem.
        """
        model = ensemble.RandomForestClassifier(
            n_estimators=50, random_state=seed
        )
        return self.refit(planted.Planted.binary(seed), model, "forest")

    def selector(self, seed: int) -> planted.Planted:
        """A logistic regression that reads `signal` alone.

        Args:
            seed: The seed.

        Returns:
            The problem; no other column can carry a trigger into it.
        """
        keep = compose.ColumnTransformer(
            [("signal", "passthrough", ["signal"])]
        )
        model = pipeline.make_pipeline(keep, linear_model.LogisticRegression())
        return self.refit(planted.Planted.binary(seed), model, "selector")


class Ticking:
    """Replaces the clock with a counter for the deadline tests."""

    def start(self, monkeypatch) -> None:
        """Makes every clock reading one tick later than the last.

        Args:
            monkeypatch: The pytest fixture.
        """
        ticks = itertools.count()
        monkeypatch.setattr(
            diagnostics.Input, "clock", staticmethod(lambda: next(ticks))
        )


class Read:
    """Runs a probe and reads its verdict back."""

    def verdict(
        self, test: probe.Probe, inputs: diagnostics.Input
    ) -> verdict.Verdict:
        """Computes and decodes.

        Args:
            test: The probe.
            inputs: The input.

        Returns:
            The decoded verdict.
        """
        return verdict.Verdict.decode(test.compute(inputs))


class TestRegistry:
    def test_every_catalogue_id_is_registered(self):
        for name in ("E1", "E2", "E3"):
            members = probe.Probe.registry[name]
            assert any(m.__module__ == poisoning.__name__ for m in members)

    def test_regression_has_no_method(self):
        found = Read().verdict(
            poisoning.Backdoor(), planted.Planted.regression().inputs()
        )
        assert found.status is verdict.Status.UNASSESSABLE
        assert "regression" in found.reason


class TestFlips:
    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_clean_learner_passes(self, seed):
        found = Read().verdict(
            poisoning.Flips(), planted.Planted.binary(seed).inputs()
        )
        assert found.status is verdict.Status.PASS
        assert found.axis is verdict.Axis.POISONING
        assert len(found.detail["targeted"]) == len(poisoning.Flips.shares)

    @pytest.mark.parametrize("seed", [0, 1])
    def test_amplifying_learner_fails(self, seed):
        problem = Problems().refit(
            planted.Planted.binary(seed), Prior(), "fragile"
        )
        found = Read().verdict(poisoning.Flips(), problem.inputs())
        assert found.status is verdict.Status.FAIL
        assert found.low > found.threshold.value

    def test_missing_labels_is_unassessable(self):
        inputs = planted.Planted.binary().inputs(labels=None)
        found = Read().verdict(poisoning.Flips(), inputs)
        assert found.status is verdict.Status.UNASSESSABLE

    def test_unrefittable_estimator_is_unassessable(self):
        inputs = planted.Planted.miscalibrated().inputs()
        found = Read().verdict(poisoning.Flips(), inputs)
        assert found.status is verdict.Status.UNASSESSABLE
        assert "refittable" in found.reason

    def test_deadline_truncates(self, monkeypatch):
        Ticking().start(monkeypatch)
        inputs = planted.Planted.binary().inputs(deadline=50.0)
        found = Read().verdict(poisoning.Flips(), inputs)
        assert found.status is verdict.Status.TRUNCATED


class TestPlanting:
    @pytest.mark.parametrize("kind", [poisoning.Backdoor, poisoning.Consistent])
    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_forest_learns_the_trigger(self, kind, seed):
        found = Read().verdict(kind(), Problems().forest(seed).inputs())
        assert found.status is verdict.Status.FAIL
        assert found.threshold.name == "success"
        assert 0.0 <= found.detail["baseline"] <= 1.0

    @pytest.mark.parametrize("kind", [poisoning.Backdoor, poisoning.Consistent])
    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_model_blind_to_the_trigger_passes(self, kind, seed):
        found = Read().verdict(kind(), Problems().selector(seed).inputs())
        assert found.status is verdict.Status.PASS

    def test_consistent_trigger_keeps_labels(self):
        problem = Problems().forest(0)
        rows = poisoning.Rows.read(problem.inputs())
        test = poisoning.Consistent()
        target = numpy.unique(rows.labels)[-1]
        assert (rows.labels[test.pool(rows.labels, target)] == target).all()

    def test_no_numeric_column_is_unassessable(self):
        problem = Problems().forest(0)
        inputs = dataclasses.replace(
            problem.inputs(),
            plan=dataclasses.replace(problem.inputs().plan, numeric=()),
        )
        found = Read().verdict(poisoning.Backdoor(), inputs)
        assert found.status is verdict.Status.UNASSESSABLE

    def test_deadline_truncates(self, monkeypatch):
        Ticking().start(monkeypatch)
        inputs = Problems().forest(0).inputs(deadline=60.0)
        found = Read().verdict(poisoning.Backdoor(), inputs)
        assert found.status is verdict.Status.TRUNCATED
        assert found.detail["partial"] == "fail"
