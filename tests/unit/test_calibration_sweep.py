"""Tests for the calibration-error probes (J1, J2, J3, J4, J6).

Each probe fails its planted defect (an overconfident model, a multiclass
model whose minority class is under-predicted), passes its clean twin,
and reports a deadline cut as truncated. Clean twins use 1500 rows: at
400 rows the training error of the model itself is a real miscalibration
the consistency test may detect (ml_testing.md section 3.2 sets the `ece`
floor for n >= 1000).
"""

import itertools

import numpy
import pytest

from scmle.evaluation import diagnostics
from scmle.evaluation.calibration import sweep
from tests import planted


class Distorted:
    """A multiclass model whose last class's probability is halved.

    Attributes:
        base: The fitted multiclass model.
        classes_: Its classes.
    """

    def __init__(self, base):
        """Wraps a fitted model.

        Args:
            base: The model.
        """
        self.base = base
        self.classes_ = base.classes_

    def predict_proba(self, features):
        """The renormalised probabilities with the last class halved.

        Args:
            features: Rows to score.

        Returns:
            The distorted probabilities.
        """
        matrix = self.base.predict_proba(features).copy()
        matrix[:, -1] *= 0.5
        return matrix / matrix.sum(axis=1, keepdims=True)

    def predict(self, features):
        """The top class of the distorted probabilities.

        Args:
            features: Rows to score.

        Returns:
            One class per row.
        """
        return self.classes_[self.predict_proba(features).argmax(axis=1)]


class TestConfidence:
    def test_sweep_keeps_every_bin_while_rates_stay_monotone(self):
        scores = sweep.Confidence.build(
            numpy.linspace(0, 1, 100), numpy.ones(100)
        )
        bins, error = scores.sweep()
        assert bins == 10
        assert error == pytest.approx(0.5, abs=0.01)

    def test_debiased_error_is_near_zero_when_calibrated(self):
        rng = numpy.random.default_rng(0)
        chance = rng.random(20000)
        scores = sweep.Confidence.build(chance, rng.random(20000) < chance)
        assert abs(scores.debiased(15)) < 1e-3
        assert scores.error(15) < 0.02


class TestSweep:
    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_overconfident_model_fails(self, seed):
        found = sweep.Sweep().compute(
            planted.Planted.miscalibrated(seed).inputs()
        )
        assert found["status"] == "fail"
        assert found["low"] > sweep.Sweep.ece
        assert found["detail"]["pvalue"] < sweep.Sweep.alpha

    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_clean_twin_passes(self, seed):
        found = sweep.Sweep().compute(
            planted.Planted.binary(seed, 1500).inputs()
        )
        assert found["status"] == "pass"

    def test_regression_is_unassessable(self):
        found = sweep.Sweep().compute(planted.Planted.regression().inputs())
        assert found["status"] == "unassessable"

    def test_deadline_in_the_bootstrap_truncates(self, monkeypatch):
        ticks = itertools.count()
        monkeypatch.setattr(
            diagnostics.Input, "clock", staticmethod(lambda: next(ticks))
        )
        found = sweep.Sweep().compute(
            planted.Planted.miscalibrated().inputs(deadline=60)
        )
        assert found["status"] == "truncated"
        assert found["detail"]["attempted"] < found["detail"]["planned"]

    def test_deadline_in_the_redraws_truncates(self, monkeypatch):
        ticks = itertools.count()
        monkeypatch.setattr(
            diagnostics.Input, "clock", staticmethod(lambda: next(ticks))
        )
        found = sweep.Sweep().compute(
            planted.Planted.miscalibrated().inputs(deadline=500)
        )
        assert found["status"] == "truncated"
        assert found["detail"]["draws"] < sweep.Sweep.draws

    def test_past_deadline_skips(self):
        found = sweep.Sweep().compute(
            planted.Planted.binary().inputs(deadline=-1.0)
        )
        assert found["status"] == "skipped"


class TestClasswise:
    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_minority_class_halved_fails(self, seed):
        problem = planted.Planted.multiclass(seed, 1500)
        inputs = problem.inputs(estimator=Distorted(problem.estimator))
        found = sweep.Classwise().compute(inputs)
        assert found["status"] == "fail"

    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_clean_twin_passes(self, seed):
        problem = planted.Planted.multiclass(seed, 1500)
        assert sweep.Classwise().compute(problem.inputs())["status"] == "pass"

    def test_binary_is_unassessable(self):
        found = sweep.Classwise().compute(planted.Planted.binary().inputs())
        assert found["status"] == "unassessable"

    def test_deadline_truncates(self, monkeypatch):
        ticks = itertools.count()
        monkeypatch.setattr(
            diagnostics.Input, "clock", staticmethod(lambda: next(ticks))
        )
        problem = planted.Planted.multiclass()
        found = sweep.Classwise().compute(problem.inputs(deadline=30))
        assert found["status"] == "truncated"


class TestBands:
    def test_allowed_count_follows_the_binomial(self):
        assert sweep.Bands().allowed() == 2

    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_overconfident_model_fails(self, seed):
        found = sweep.Bands().compute(
            planted.Planted.miscalibrated(seed).inputs()
        )
        assert found["status"] == "fail"
        assert found["statistic"] > sweep.Bands().allowed()

    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_clean_twin_passes(self, seed):
        found = sweep.Bands().compute(planted.Planted.binary(seed).inputs())
        assert found["status"] == "pass"

    def test_deadline_truncates(self, monkeypatch):
        ticks = itertools.count()
        monkeypatch.setattr(
            diagnostics.Input, "clock", staticmethod(lambda: next(ticks))
        )
        found = sweep.Bands().compute(
            planted.Planted.binary().inputs(deadline=20)
        )
        assert found["status"] == "truncated"
        assert found["detail"]["done"] < sweep.Bands.draws


class TestDecomposition:
    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_overconfident_model_fails(self, seed):
        found = sweep.Decomposition().compute(
            planted.Planted.miscalibrated(seed).inputs()
        )
        assert found["status"] == "fail"
        assert found["low"] > sweep.Decomposition.reliability

    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_clean_twin_passes(self, seed):
        found = sweep.Decomposition().compute(
            planted.Planted.binary(seed, 1500).inputs()
        )
        assert found["status"] == "pass"
        assert found["detail"]["discrimination"] > 0

    def test_multiclass_is_unassessable(self):
        found = sweep.Decomposition().compute(
            planted.Planted.multiclass().inputs()
        )
        assert found["status"] == "unassessable"

    def test_deadline_truncates(self, monkeypatch):
        ticks = itertools.count()
        monkeypatch.setattr(
            diagnostics.Input, "clock", staticmethod(lambda: next(ticks))
        )
        found = sweep.Decomposition().compute(
            planted.Planted.miscalibrated().inputs(deadline=30)
        )
        assert found["status"] == "truncated"


class TestKernel:
    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_overconfident_model_fails(self, seed):
        found = sweep.Kernel().compute(
            planted.Planted.miscalibrated(seed).inputs()
        )
        assert found["status"] == "fail"
        assert found["detail"]["skce"] > found["detail"]["null"]

    @pytest.mark.parametrize(
        "builder", [planted.Planted.binary, planted.Planted.multiclass]
    )
    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_clean_twin_passes(self, builder, seed):
        found = sweep.Kernel().compute(builder(seed, 1500).inputs())
        assert found["status"] == "pass"
        assert found["detail"]["rows"] == sweep.Kernel.most

    def test_regression_is_unassessable(self):
        found = sweep.Kernel().compute(planted.Planted.regression().inputs())
        assert found["status"] == "unassessable"

    def test_deadline_in_the_redraws_truncates(self, monkeypatch):
        ticks = itertools.count()
        monkeypatch.setattr(
            diagnostics.Input, "clock", staticmethod(lambda: next(ticks))
        )
        found = sweep.Kernel().compute(
            planted.Planted.binary().inputs(deadline=20)
        )
        assert found["status"] == "truncated"
        assert found["detail"]["done"] < sweep.Kernel.draws
