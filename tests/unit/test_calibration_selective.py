"""Tests for the selective-prediction probe (J11).

A model whose confidence is highest on its errors (anti-informative)
fails; the clean twin passes; a regression is unassessable; a deadline
cut in the bootstrap is truncated.
"""

import itertools

import numpy
import pytest

from scmle.evaluation import diagnostics
from scmle.evaluation.calibration import selective
from tests import planted


class Inverted:
    """A binary model whose confidence ranks its errors first.

    It keeps the base model's labels but reports, as the probability of
    the predicted label, one minus the base model's: rows it is surest
    of become the least confident.

    Attributes:
        base: The fitted binary classifier.
        classes_: Its classes.
    """

    def __init__(self, base):
        """Wraps a fitted classifier.

        Args:
            base: The classifier.
        """
        self.base = base
        self.classes_ = base.classes_

    def predict_proba(self, features):
        """Probabilities whose top label is the base label, confidence inverted.

        Args:
            features: Rows to score.

        Returns:
            Two columns; the base label keeps the larger one.
        """
        chance = self.base.predict_proba(features)[:, 1]
        sure = numpy.abs(chance - 0.5)
        top = 1.0 - sure
        positive = numpy.where(chance >= 0.5, top, 1.0 - top)
        return numpy.column_stack([1.0 - positive, positive])

    def predict(self, features):
        """The base model's labels.

        Args:
            features: Rows to score.

        Returns:
            One label per row.
        """
        return self.base.predict(features)


class TestRanking:
    def test_best_ordering_reaches_the_optimum(self):
        ranking = selective.Ranking.order(
            numpy.array([0.9, 0.8, 0.7, 0.6]), numpy.array([0, 0, 1, 1]), 0
        )
        assert ranking.area() == pytest.approx(ranking.optimum())
        assert ranking.gain() > 0

    def test_worst_ordering_has_negative_gain(self):
        ranking = selective.Ranking.order(
            numpy.array([0.9, 0.8, 0.7, 0.6]), numpy.array([1, 1, 0, 0]), 0
        )
        assert ranking.gain() < 0


class TestSelective:
    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_inverted_confidence_fails(self, seed):
        problem = planted.Planted.binary(seed)
        inputs = problem.inputs(estimator=Inverted(problem.estimator))
        found = selective.Selective().compute(inputs)
        assert found["status"] == "fail"
        assert found["high"] < selective.Selective.gain

    @pytest.mark.parametrize(
        "builder", [planted.Planted.binary, planted.Planted.multiclass]
    )
    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_clean_twin_passes(self, builder, seed):
        found = selective.Selective().compute(builder(seed).inputs())
        assert found["status"] == "pass"
        assert found["detail"]["excess"] >= 0

    def test_regression_is_unassessable(self):
        found = selective.Selective().compute(
            planted.Planted.regression().inputs()
        )
        assert found["status"] == "unassessable"

    def test_deadline_truncates(self, monkeypatch):
        ticks = itertools.count()
        monkeypatch.setattr(
            diagnostics.Input, "clock", staticmethod(lambda: next(ticks))
        )
        found = selective.Selective().compute(
            planted.Planted.binary().inputs(deadline=50)
        )
        assert found["status"] == "truncated"
        assert found["detail"]["attempted"] < found["detail"]["planned"]
