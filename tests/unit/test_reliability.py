"""Calibration error for binary and multiclass probabilities."""

import dataclasses

import numpy
import pandas
import pytest
from sklearn import base
from sklearn import linear_model

import scmle.artifacts.bundle
from scmle.contracts import data
from scmle.contracts import errors
from scmle.contracts import tasks
from scmle.evaluation import reliability
from scmle.models import registry
from scmle.preparation import preprocessing


class Overconfident(base.ClassifierMixin, base.BaseEstimator):
    """Logistic regression whose log-odds are multiplied by a constant."""

    def __init__(self, sharpen: float = 6.0) -> None:
        self.sharpen = sharpen

    def fit(self, features, target):
        self.inner_ = linear_model.LogisticRegression(max_iter=500).fit(
            features, target
        )
        self.classes_ = self.inner_.classes_
        return self

    def predict_proba(self, features):
        scores = self.inner_.decision_function(features) * self.sharpen
        scores = scores - scores.max(axis=1, keepdims=True)
        weights = numpy.exp(scores)
        return weights / weights.sum(axis=1, keepdims=True)

    def predict(self, features):
        return self.classes_[self.predict_proba(features).argmax(axis=1)]


class TestReliability:
    """The reliability tests."""

    def test_a_perfectly_confident_correct_model_has_no_error(self):
        probabilities = numpy.array([[1.0, 0.0], [0.0, 1.0]])

        error, curve = reliability.Confidence(
            probabilities=probabilities, labels=[0, 1], classes=[0, 1]
        ).topclass()

        assert error == 0.0
        assert curve[0]["accuracy"] == 1.0

    def test_overconfidence_is_measured_as_the_gap_to_accuracy(self):
        probabilities = numpy.tile([0.9, 0.1], (10, 1))
        labels = [0] * 5 + [1] * 5  # right half the time at 0.9 confidence

        error = reliability.Confidence(
            probabilities=probabilities, labels=labels, classes=[0, 1]
        ).topclass()[0]

        assert error == pytest.approx(0.4)

    def test_calibrating_a_multiclass_bundle_lowers_its_calibration_error(self):
        rng = numpy.random.default_rng(0)
        features = pandas.DataFrame(
            {"a": rng.normal(size=900), "b": rng.normal(size=900)}
        )
        scores = numpy.column_stack(
            [features.a, features.b, -features.a - features.b]
        ) + rng.normal(0, 1.5, (900, 3))
        target = pandas.Series(scores.argmax(axis=1))
        plan = data.Blueprint(numeric=("a", "b"), categorical=())
        pipe = preprocessing.Candidate(plan=plan).instantiate(
            registry.Catalog.stock().get("logistic_regression"),
            tasks.Task.MULTICLASS,
            0,
        )
        pipe.steps[-1] = ("model", Overconfident())
        pipe.fit(features, target)
        bundle = scmle.artifacts.bundle.Bundle.create(
            pipe,
            plan,
            features,
            "y",
            "multiclass_classification",
            "log_loss",
            "x",
        )

        report = bundle.calibrate(features, target, method="isotonic")

        assert report["ece_after"] < report["ece_before"]
        probabilities = bundle.predict_proba(features)
        numpy.testing.assert_allclose(probabilities.sum(axis=1), 1.0, atol=1e-9)
        assert list(bundle.classes) == [0, 1, 2]

    @staticmethod
    def overconfident_bundle():
        rng = numpy.random.default_rng(0)
        features = pandas.DataFrame(
            {"a": rng.normal(size=900), "b": rng.normal(size=900)}
        )
        scores = numpy.column_stack(
            [features.a, features.b, -features.a - features.b]
        ) + rng.normal(0, 1.5, (900, 3))
        target = pandas.Series(scores.argmax(axis=1))
        plan = data.Blueprint(numeric=("a", "b"), categorical=())
        pipe = preprocessing.Candidate(plan=plan).instantiate(
            registry.Catalog.stock().get("logistic_regression"),
            tasks.Task.MULTICLASS,
            0,
        )
        pipe.steps[-1] = ("model", Overconfident())
        pipe.fit(features, target)
        bundle = scmle.artifacts.bundle.Bundle.create(
            pipe,
            plan,
            features,
            "y",
            "multiclass_classification",
            "log_loss",
            "x",
        )
        return bundle, features, target

    def test_dirichlet_calibration_lowers_error_and_survives_a_round_trip(
        self, tmp_path
    ):
        bundle, features, target = self.overconfident_bundle()

        report = bundle.calibrate(features, target, method="dirichlet")

        assert report["ece_after"] < report["ece_before"]
        assert report["brier_after"] < report["brier_before"]
        probabilities = bundle.predict_proba(features)
        numpy.testing.assert_allclose(probabilities.sum(axis=1), 1.0, atol=1e-9)
        loaded = scmle.artifacts.bundle.Bundle.load(
            bundle.save(tmp_path / "b"), trusted=True
        )
        numpy.testing.assert_allclose(
            loaded.predict_proba(features), probabilities
        )

    def test_dirichlet_calibration_refuses_binary_models(self):
        bundle, features, target = self.overconfident_bundle()
        binary = target.clip(upper=1)
        bundle.schema = dataclasses.replace(bundle.schema, classes=[0, 1])

        with pytest.raises(errors.ConfigError, match="three or more"):
            bundle.calibrate(features, binary, method="dirichlet")
