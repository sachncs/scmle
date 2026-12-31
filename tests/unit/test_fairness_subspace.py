"""Tests for the sensitive-subspace robustness audit (C25)."""

import dataclasses

import numpy
from sklearn import compose
from sklearn import linear_model
from sklearn import pipeline

from scmle.evaluation.fairness import subspace
from scmle.evaluation.holistic import verdict
from tests import planted

EXTRA = ("x0", "x1", "x2")


class Hard:
    """Decisions without probabilities.

    Attributes:
        classes_: The classes.
    """

    classes_ = numpy.array([0, 1])

    def predict(self, features):
        return numpy.zeros(len(features), dtype=int)


class TestSubspace:
    @staticmethod
    def problem(seed=0, reads=True):
        """`zip` tracks `group`; the model reads it when `reads`."""
        draw = planted.Draw(seed, planted.ROWS)
        rows = len(draw.frame)
        draw.frame["zip"] = 3.0 * draw.frame.group + draw.rng.normal(0, 1, rows)
        for name in EXTRA:
            draw.frame[name] = draw.rng.normal(size=rows)
        if reads:
            target = draw.label(0.5, draw.frame.zip - draw.frame.zip.mean())
            model = linear_model.LogisticRegression()
        else:
            target = draw.label(0.5)
            kept = ["signal", "noise", *EXTRA]
            model = pipeline.make_pipeline(
                compose.ColumnTransformer([("keep", "passthrough", kept)]),
                linear_model.LogisticRegression(),
            )
        return planted.Planted.split(draw, target, model, columns=("zip",))

    def test_a_model_reading_the_proxy_fails(self):
        found = subspace.Subspace().compute(self.problem().inputs())
        assert found["status"] == verdict.Status.FAIL
        assert found["low"] > 1.5

    def test_a_model_blind_to_the_proxy_passes(self):
        found = subspace.Subspace().compute(self.problem(reads=False).inputs())
        assert found["status"] == verdict.Status.PASS
        assert found["low"] <= 1.0

    def test_a_model_without_probabilities_is_refused(self):
        inputs = dataclasses.replace(self.problem().inputs(), estimator=Hard())
        found = subspace.Subspace().compute(inputs)
        assert found["status"] == verdict.Status.UNASSESSABLE

    def test_the_random_directions_are_orthogonal_to_the_sensitive_one(self):
        inputs = self.problem().inputs()
        groups = [inputs.features["group"].to_numpy() == 1]
        found = subspace.Directions.find(
            inputs.features, groups, ("group",), numpy.random.default_rng(0)
        )
        assert numpy.abs(found.random @ found.sensitive.T).max() < 1e-9
        assert found.random.shape == (subspace.RANDOMS, len(found.columns))
        assert found.radius[0] > 1.0
