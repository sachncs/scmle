"""Tests for D19, the hardening check (`hardening.Hardening`).

The planted problem is a 1-nearest-neighbour model on well-separated
classes with 30% of its development labels flipped, so small pockets of
the wrong class surround the flipped rows. A real hardening (a smooth
25-neighbour model) removes the pockets and must pass; a reseeded
baseline (the planted defect of section 2.4: a "hardening" that changes
nothing) must fail, as must a hardening that buys robustness by giving up
clean accuracy.
"""

import dataclasses
from typing import Any

import numpy
import pytest
from sklearn import base
from sklearn import dummy
from sklearn import neighbors

from scmle.evaluation import diagnostics
from scmle.evaluation.adversarial import estimator
from scmle.evaluation.adversarial import hardening
from tests import planted


class Smooth(hardening.Hardening):
    """A real hardening: a 25-neighbour model on the same rows."""

    def harden(
        self, inputs: diagnostics.Input, bridge: estimator.Bridge
    ) -> Any:
        """Fits the smooth model.

        Args:
            inputs: The development rows.
            bridge: The baseline's bridge (unused).

        Returns:
            The fitted model.
        """
        del bridge
        model = neighbors.KNeighborsClassifier(25)
        return model.fit(inputs.reference, inputs.labels)


class Reseeded(hardening.Hardening):
    """The planted defect: the baseline refitted, nothing hardened."""

    def harden(
        self, inputs: diagnostics.Input, bridge: estimator.Bridge
    ) -> Any:
        """Refits a copy of the baseline.

        Args:
            inputs: The development rows.
            bridge: The baseline's bridge (unused).

        Returns:
            The refitted copy.
        """
        del bridge
        model = base.clone(inputs.estimator)
        return model.fit(inputs.reference, inputs.labels)


class Constant(hardening.Hardening):
    """Robust by giving up: the majority class everywhere."""

    def harden(
        self, inputs: diagnostics.Input, bridge: estimator.Bridge
    ) -> Any:
        """Fits the majority-class model.

        Args:
            inputs: The development rows.
            bridge: The baseline's bridge (unused).

        Returns:
            The fitted model.
        """
        del bridge
        model = dummy.DummyClassifier(strategy="most_frequent")
        return model.fit(inputs.reference, inputs.labels)


class Pockets:
    """The planted problem: 1-NN with flipped labels on separated classes."""

    def build(self, seed: int = 0) -> planted.Planted:
        """Draws and fits the problem.

        Args:
            seed: The seed.

        Returns:
            The fitted problem.
        """
        draw = planted.Draw(seed, 400)
        draw.frame = draw.frame[["signal", "noise"]]
        signal = draw.frame.signal
        draw.frame["signal"] = numpy.sign(signal) * (0.6 + signal.abs())
        target, marked = draw.flip(draw.label(0.01), 0.3)
        model = neighbors.KNeighborsClassifier(1)
        return planted.Planted.split(
            draw, target, model, defect="pockets", marked=tuple(marked)
        )


class TestHardening:
    @pytest.fixture(autouse=True)
    def budget(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Attacks 40 rows at a budget wide enough to reach the pockets.

        Args:
            monkeypatch: The pytest fixture.
        """
        monkeypatch.setattr(hardening.Hardening, "sample", 40)
        monkeypatch.setattr(hardening.Hardening, "epsilon", 0.5)

    def test_a_real_hardening_passes(self):
        found = Smooth().compute(Pockets().build(0).inputs())
        assert found["status"] == "pass"
        assert found["detail"]["baseline"] > found["detail"]["hardened"]

    def test_a_reseeded_baseline_fails(self):
        found = Reseeded().compute(Pockets().build(0).inputs())
        assert found["status"] == "fail"
        assert found["threshold"]["name"] == "gain"

    def test_robustness_bought_with_accuracy_fails(self):
        found = Constant().compute(Pockets().build(0).inputs())
        assert found["status"] == "fail"
        assert found["threshold"]["name"] == "margin"

    def test_the_default_augmentation_runs_and_decides(self):
        found = hardening.Hardening().compute(Pockets().build(0).inputs())
        assert found["status"] in {"pass", "fail"}
        assert found["detail"]["noise"] == hardening.Hardening.noise

    def test_without_development_rows_is_unassessable(self):
        problem = dataclasses.replace(Pockets().build(0), reference=None)
        found = Smooth().compute(problem.inputs(reference=None))
        assert found["status"] == "unassessable"
        assert "development" in found["reason"]

    def test_regression_is_unassessable(self):
        found = Smooth().compute(planted.Planted.regression(0).inputs())
        assert found["status"] == "unassessable"
