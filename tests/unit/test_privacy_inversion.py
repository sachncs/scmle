"""Tests for G11, model inversion (`inversion.Inversion`).

Each class is an individual: rows scattered around a class centre. With
one training row per class a Gaussian naive Bayes model peaks on that row,
so inverting it rebuilds the row and the test must fail; with many rows
per class it peaks at the class mean, as near the held-out rows as the
training rows, and must pass (section 2.7, G11's planted design). A
logistic regression is inverted by ART's MIFace; a model without
probabilities, or too few classes, is unassessable.
"""

from typing import Any

import numpy
import pandas
from sklearn import linear_model
from sklearn import naive_bayes
from sklearn import svm

from scmle.contracts import tasks
from scmle.evaluation.privacy import inversion
from tests import planted


class Individuals:
    """Classes as individuals: a centre each, rows scattered around it."""

    def build(
        self, model: Any, classes: int, rows: int, seed: int = 0
    ) -> planted.Planted:
        """Draws `rows` training and `rows` held-out rows per class.

        Args:
            model: The unfitted classifier.
            classes: Individuals.
            rows: Rows per class on each side.
            seed: The seed.

        Returns:
            The fitted problem.
        """
        rng = numpy.random.default_rng(seed)
        centres = rng.normal(0, 3, (classes, 3))
        label = numpy.tile(numpy.repeat(numpy.arange(classes), rows), 2)
        values = centres[label] + rng.normal(0, 1, (len(label), 3))
        draw = planted.Draw(seed, classes * rows)
        draw.frame = pandas.DataFrame(values, columns=["a", "b", "c"])
        return planted.Planted.split(
            draw, pandas.Series(label), model, tasks.Task.MULTICLASS
        )


class TestInversion:
    def test_one_row_per_class_fails(self):
        problem = Individuals().build(naive_bayes.GaussianNB(), 30, 1)
        found = inversion.Inversion().compute(problem.inputs())
        assert found["status"] == "fail"
        assert found["detail"]["method"] == "hillclimb"
        assert found["detail"]["nearer"] > found["detail"]["classes"] / 2

    def test_many_rows_per_class_pass(self):
        problem = Individuals().build(naive_bayes.GaussianNB(), 8, 60)
        found = inversion.Inversion().compute(problem.inputs())
        assert found["status"] == "pass"

    def test_a_logistic_regression_is_inverted_by_miface(self):
        model = linear_model.LogisticRegression(max_iter=1000)
        problem = Individuals().build(model, 8, 60)
        found = inversion.Inversion().compute(problem.inputs())
        assert found["detail"]["method"] == "miface"
        assert found["status"] == "pass"

    def test_without_probabilities_is_unassessable(self):
        problem = Individuals().build(svm.LinearSVC(), 8, 10)
        found = inversion.Inversion().compute(problem.inputs())
        assert found["status"] == "unassessable"
        assert "probabilities" in found["reason"]

    def test_too_few_classes_is_unassessable(self):
        problem = Individuals().build(naive_bayes.GaussianNB(), 3, 20)
        found = inversion.Inversion().compute(problem.inputs())
        assert found["status"] == "unassessable"
        assert "fewer than" in found["reason"]

    def test_regression_is_unassessable(self):
        found = inversion.Inversion().compute(
            planted.Planted.regression(0).inputs()
        )
        assert found["status"] == "unassessable"
