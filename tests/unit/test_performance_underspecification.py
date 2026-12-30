"""Tests for the determinism (M1), seed variance (M2) and knife (A4)."""

import dataclasses
import itertools

import pytest
from sklearn import dummy
from sklearn import ensemble
from sklearn import linear_model
from sklearn import neighbors
from sklearn import tree

from scmle.contracts import tasks
from scmle.evaluation import diagnostics
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict
from scmle.evaluation.performance import underspecification
from tests import planted


class Opaque:
    """A fitted model scikit-learn cannot clone (no `get_params`).

    Attributes:
        base: The fitted model it predicts with.
        classes_: The base model's classes.
    """

    def __init__(self, base):
        """Wraps a fitted model.

        Args:
            base: The fitted model.
        """
        self.base = base
        self.classes_ = base.classes_

    def predict(self, features):
        """The base model's predictions.

        Args:
            features: Rows to predict.

        Returns:
            The predicted labels.
        """
        return self.base.predict(features)


class TestDeterminism:
    def test_unseeded_forest_differs_between_refits(self):
        problem = planted.Planted.overfit()
        unseeded = ensemble.RandomForestClassifier(n_estimators=10).fit(
            problem.reference, problem.labels
        )
        found = verdict.Verdict.decode(
            underspecification.Determinism().compute(
                dataclasses.replace(problem, estimator=unseeded).inputs()
            )
        )
        assert found.status is verdict.Status.FAIL
        assert found.detail["differing"] > 0

    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_seeded_forest_repeats_exactly(self, seed):
        found = underspecification.Determinism().compute(
            planted.Planted.overfit(seed=seed).inputs()
        )
        assert found["status"] == "pass"
        assert found["statistic"] == 0.0

    def test_unclonable_model_is_unassessable(self):
        problem = planted.Planted.binary()
        opaque = dataclasses.replace(
            problem, estimator=Opaque(problem.estimator)
        )
        found = underspecification.Determinism().compute(opaque.inputs())
        assert found["status"] == "unassessable"
        assert "cloned" in found["reason"]

    def test_without_labels_it_is_unassessable(self):
        found = underspecification.Determinism().compute(
            planted.Planted.binary().inputs(labels=None)
        )
        assert found["status"] == "unassessable"

    def test_deadline_between_refits_is_truncated(self, monkeypatch):
        ticks = itertools.count()
        monkeypatch.setattr(
            diagnostics.Input, "clock", staticmethod(lambda: next(ticks))
        )
        found = underspecification.Determinism().compute(
            planted.Planted.binary().inputs(deadline=1.0)
        )
        assert found["status"] == "truncated"
        assert found["detail"]["done"] == 1


class TestSeeds:
    def random(self, seed):
        """A shallow tree with random splits, whose score moves with seed.

        Args:
            seed: The seed.

        Returns:
            The planted problem.
        """
        draw = planted.Draw(seed, 400)
        model = tree.DecisionTreeClassifier(
            splitter="random", max_depth=2, max_features=1, random_state=seed
        )
        return planted.Planted.split(
            draw, draw.label(0.5), model, defect="seeds"
        )

    @pytest.mark.parametrize("seed", [0, 1])
    def test_seed_spread_above_sampling_error_fails(self, seed):
        found = verdict.Verdict.decode(
            underspecification.Seeds().compute(self.random(seed).inputs())
        )
        assert found.status is verdict.Status.FAIL
        assert found.low is not None and found.low > 1.0
        assert found.detail["disagreement"] > 0.0

    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_seed_free_model_passes(self, seed):
        found = underspecification.Seeds().compute(
            planted.Planted.binary(seed=seed).inputs()
        )
        assert found["status"] == "pass"
        assert found["detail"]["disagreement"] == 0.0

    def test_regression_disagreement_is_relative(self):
        draw = planted.Draw(0, 400)
        target = 3 * draw.frame.signal + draw.rng.normal(0, 0.5, 800)
        model = tree.DecisionTreeRegressor(
            splitter="random", max_depth=2, max_features=1, random_state=0
        )
        problem = planted.Planted.split(
            draw, target, model, tasks.Task.REGRESSION
        )
        found = underspecification.Seeds().compute(problem.inputs())
        assert found["detail"]["disagreement"] > 0.0

    def test_model_without_seed_is_unassessable(self):
        problem = planted.Planted.binary()
        nearest = neighbors.KNeighborsClassifier().fit(
            problem.reference, problem.labels
        )
        found = underspecification.Seeds().compute(
            dataclasses.replace(problem, estimator=nearest).inputs()
        )
        assert found["status"] == "unassessable"
        assert "random_state" in found["reason"]

    def test_deadline_between_refits_is_truncated(self, monkeypatch):
        inputs = self.random(0).inputs()
        error = underspecification.Refits(inputs=inputs).error()
        monkeypatch.setattr(
            underspecification.Refits, "error", lambda refits: error
        )
        ticks = itertools.count()
        monkeypatch.setattr(
            diagnostics.Input, "clock", staticmethod(lambda: next(ticks))
        )
        found = underspecification.Seeds().compute(
            dataclasses.replace(inputs, deadline=4.0)
        )
        assert found["status"] == "truncated"
        assert 0 < found["detail"]["done"] < found["detail"]["planned"]


class TestKnife:
    def ridge(self, alpha, seed=0):
        """The regression problem refitted with a given ridge penalty.

        Args:
            alpha: The penalty.
            seed: The seed.

        Returns:
            The planted problem.
        """
        problem = planted.Planted.regression(seed=seed)
        model = linear_model.Ridge(alpha=alpha).fit(
            problem.reference, problem.labels
        )
        return dataclasses.replace(problem, estimator=model)

    def test_heavy_penalty_is_a_knife_edge(self):
        found = verdict.Verdict.decode(
            underspecification.Knife().compute(self.ridge(50.0).inputs())
        )
        assert found.status is verdict.Status.FAIL
        assert found.statistic > underspecification.Knife.knife

    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_light_penalty_is_flat(self, seed):
        found = underspecification.Knife().compute(
            self.ridge(1.0, seed).inputs()
        )
        assert found["status"] == "pass"
        assert [c["parameter"] for c in found["detail"]["changes"]] == [
            "alpha",
            "alpha",
        ]

    def test_changes_skip_untuned_and_non_numeric(self):
        found = underspecification.Knife().changes(
            {
                "alpha": 1.0,
                "max_depth": 3,
                "random_state": 0,
                "fit_intercept": True,
                "solver": "auto",
                "model__n_jobs": 2,
            }
        )
        assert found == [
            ("alpha", 2.0),
            ("alpha", 0.5),
            ("max_depth", 6),
            ("max_depth", 2),
        ]

    def test_model_without_numeric_hyperparameter_is_unassessable(self):
        problem = planted.Planted.binary()
        prior = dummy.DummyClassifier(strategy="prior").fit(
            problem.reference, problem.labels
        )
        found = underspecification.Knife().compute(
            dataclasses.replace(problem, estimator=prior).inputs()
        )
        assert found["status"] == "unassessable"
        assert "numeric hyperparameter" in found["reason"]

    def test_deadline_between_refits_is_truncated(self, monkeypatch):
        inputs = self.ridge(50.0).inputs()
        monkeypatch.setattr(
            underspecification.Refits, "error", lambda refits: 0.02
        )
        ticks = itertools.count()
        monkeypatch.setattr(
            diagnostics.Input, "clock", staticmethod(lambda: next(ticks))
        )
        found = underspecification.Knife().compute(
            dataclasses.replace(inputs, deadline=0.5)
        )
        assert found["status"] == "truncated"
        assert found["detail"] == {"done": 1, "planned": 3}


class TestRegistration:
    def test_seeds_is_m2_and_determinism_is_m1(self):
        assert underspecification.Seeds.ids == ("M2",)
        assert underspecification.Seeds not in probe.Probe.registry["M1"]
        assert underspecification.Determinism in probe.Probe.registry["M1"]
