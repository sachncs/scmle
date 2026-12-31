"""Tests for the sensitive-subspace robustness audit (C25)."""

import dataclasses

import numpy
import pandas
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


class Radial:
    """A classifier whose loss curvature is the same in every direction.

    Its logit is 6 less the squared length of the numeric features, so
    no direction of the feature space is read more than another.

    Attributes:
        classes_: The classes.
        reads: The columns it reads.
    """

    classes_ = numpy.array([0, 1])
    reads = tuple(f"x{index}" for index in range(6))

    def fit(self, features, target):
        return self

    def predict_proba(self, features):
        values = features[list(self.reads)].to_numpy(float)
        chance = 1.0 / (1.0 + numpy.exp((values**2).sum(axis=1) - 6.0))
        return numpy.column_stack([1.0 - chance, chance])

    def predict(self, features):
        return (self.predict_proba(features)[:, 1] > 0.5).astype(int)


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

    def test_a_model_reading_every_direction_alike_passes_two_columns(self):
        draw = planted.Draw(0, 2000)
        rows = len(draw.frame)
        draw.frame = pandas.DataFrame(
            {name: draw.rng.normal(size=rows) for name in Radial.reads}
        )
        for name, column in (("s1", "x0"), ("s2", "x1")):
            noise = draw.rng.normal(size=rows)
            draw.frame[name] = (draw.frame[column] + noise > 0).astype(int)
        chance = Radial().predict_proba(draw.frame)[:, 1]
        target = pandas.Series((draw.rng.random(rows) < chance).astype(int))
        problem = planted.Planted.split(draw, target, Radial())
        found = subspace.Subspace().compute(
            problem.inputs(sensitive=("s1", "s2"))
        )
        assert found["status"] == verdict.Status.PASS, found["detail"]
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
        assert found.random.shape == (subspace.RANDOMS, 1, len(found.columns))
        assert found.radius[0] > 1.0
