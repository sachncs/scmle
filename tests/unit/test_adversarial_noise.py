"""Tests for D17, the random-noise flip rate."""

import dataclasses
import itertools

import numpy
import pandas
import pytest
from sklearn import linear_model

from scmle.evaluation import diagnostics
from scmle.evaluation.adversarial import noise
from tests import planted


class Fragile:
    """A planted fragile problem: the label rests on a tiny-margin feature.

    `signal` is mostly N(0, 0.05) with a 10% N(0, 10) tail, so its standard
    deviation is about 3 while most rows sit within 0.05 of the boundary:
    noise of a tenth of a standard deviation crosses it.
    """

    def tiny(self, seed: int = 0, rows: int = 200) -> planted.Planted:
        """The fragile binary problem.

        Args:
            seed: The seed.
            rows: Development rows.

        Returns:
            A logistic regression on the tiny-margin feature.
        """
        draw = planted.Draw(seed, rows)
        rng = draw.rng
        tail = rng.random(2 * rows) < 0.1
        draw.frame["signal"] = numpy.where(
            tail, rng.normal(0, 10, 2 * rows), rng.normal(0, 0.05, 2 * rows)
        )
        latent = draw.frame.signal + rng.normal(0, 0.005, 2 * rows)
        target = pandas.Series((latent > 0).astype(int))
        model = linear_model.LogisticRegression()
        return planted.Planted.split(
            draw, target, model, defect="tiny", columns=("signal",)
        )


class TestNoise:
    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_clean_twin_passes(self, seed):
        found = noise.Noise().compute(planted.Planted.binary(seed).inputs())
        assert found["status"] == "pass"
        assert found["high"] <= noise.Noise.fragile

    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_planted_fragility_fails(self, seed):
        found = noise.Noise().compute(Fragile().tiny(seed).inputs())
        assert found["status"] == "fail"
        assert found["low"] > noise.Noise.fragile
        assert found["threshold"] == {
            "kind": "ceiling",
            "name": "fragile",
            "value": noise.Noise.fragile,
        }

    def test_regression_decision_is_thresholded(self):
        found = noise.Noise().compute(planted.Planted.regression(0).inputs())
        assert found["status"] == "pass"
        assert "median" in found["detail"]["decision"]

    def test_no_mutable_column_is_unassessable(self):
        problem = planted.Planted.binary(0)
        inputs = dataclasses.replace(
            problem.inputs(), sensitive=("signal", "noise", "group")
        )
        found = noise.Noise().compute(inputs)
        assert found["status"] == "unassessable"
        assert "mutable" in found["reason"]

    def test_deadline_between_chunks_truncates(self, monkeypatch):
        counter = itertools.count()
        monkeypatch.setattr(
            diagnostics.Input, "clock", staticmethod(lambda: next(counter))
        )
        found = noise.Noise().compute(Fragile().tiny(0).inputs(deadline=2.0))
        assert found["status"] == "truncated"
        assert found["detail"]["done"] < found["detail"]["planned"]
        assert found["statistic"] is not None

    def test_moves_repaired_past_the_budget_do_not_count(self, monkeypatch):
        inputs = Fragile().tiny(0).inputs()
        clean = noise.Noise().compute(inputs)
        assert clean["statistic"] > noise.Noise.fragile
        monkeypatch.setattr(
            noise.constraints.Constraints,
            "repair",
            lambda self, original, adversarial: adversarial + 1.0,
        )
        found = noise.Noise().compute(inputs)
        assert found["statistic"] == 0.0

    def test_same_seed_same_reading(self):
        inputs = Fragile().tiny(0).inputs()
        first = noise.Noise().compute(inputs)
        assert noise.Noise().compute(inputs) == first
