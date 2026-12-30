"""Tests for the certificates: clique verification, CLEVER and smoothing.

Each certificate is checked against an attack: a planted unsound bound
(an inflated clique bound, saturated gradients for CLEVER, a doubled
smoothing radius) must fail, and a sound one must pass.
"""

import copy
import dataclasses
import itertools

import numpy
import pandas
import pytest
from sklearn import ensemble

from scmle.evaluation import diagnostics
from scmle.evaluation.adversarial import certify
from scmle.evaluation.holistic import library
from tests import planted


class Problems:
    """Planted problems for the certificates."""

    def unit(self, seed: int = 0, striped: bool = False) -> planted.Planted:
        """A boosted model on two features in [0, 1].

        The clean twin has a gap around its single threshold, so every row
        is certified at the budget; the planted one learns stripes of
        width 0.05, so almost no row is.

        Args:
            seed: The seed.
            striped: Whether to plant the stripes.

        Returns:
            The fitted problem.
        """
        draw = planted.Draw(seed, 200)
        rng = draw.rng
        signal = rng.random(400)
        if striped:
            target = (numpy.floor(signal * 20) % 2).astype(int)
            model = ensemble.GradientBoostingClassifier(
                n_estimators=30, max_depth=3, random_state=seed
            )
        else:
            signal = numpy.where(
                signal < 0.5, signal * 0.8, 0.6 + (signal - 0.5) * 0.8
            )
            target = (signal > 0.5).astype(int)
            model = ensemble.GradientBoostingClassifier(
                n_estimators=5, max_depth=1, random_state=seed
            )
        draw.frame = pandas.DataFrame(
            {"signal": signal, "noise": rng.random(400)}
        )
        return planted.Planted.split(draw, pandas.Series(target), model)

    def saturated(self, seed: int = 0) -> planted.Planted:
        """The clean binary model with coefficients times 1000.

        Args:
            seed: The seed.

        Returns:
            Same decisions, vanishing gradients.
        """
        clean = planted.Planted.binary(seed, 200)
        model = copy.deepcopy(clean.estimator)
        model.coef_ = model.coef_ * 1e3
        model.intercept_ = model.intercept_ * 1e3
        return dataclasses.replace(clean, estimator=model, defect="saturated")

    def inputs(self, problem: planted.Planted, **changes: object) -> object:
        """A problem's input without sensitive columns.

        Args:
            problem: The problem.
            **changes: Input fields to set.

        Returns:
            The diagnostic input.
        """
        return problem.inputs(sensitive=(), **changes)

    def clock(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Replaces the deadline clock with a counter of its readings.

        Args:
            monkeypatch: The pytest fixture.
        """
        counter = itertools.count()
        monkeypatch.setattr(
            diagnostics.Input, "clock", staticmethod(lambda: next(counter))
        )


class Inflated:
    """A planted unsound verifier: it certifies a radius of 10."""

    def verify(self, *args: object, **kwargs: object) -> tuple[float, float]:
        """Claims every row robust far beyond any attack's distance.

        Args:
            *args: ART's verification arguments (ignored).
            **kwargs: Likewise.

        Returns:
            The inflated bound and no verified error.
        """
        del args, kwargs
        return 10.0, 0.0


class Doubled(certify.Smoothing):
    """A planted unsound smoothing certificate: twice the radius."""

    def radius(self, share: numpy.ndarray) -> numpy.ndarray:
        """Doubles the sound radius.

        Args:
            share: The lower-bounded vote shares.

        Returns:
            Twice `Smoothing.radius`.
        """
        return 2 * super().radius(share)


class TestClique:
    @pytest.mark.parametrize("seed", [0, 1])
    def test_planted_stripes_fail(self, monkeypatch, seed):
        monkeypatch.setattr(certify.Clique, "sample", 20)
        problem = Problems().unit(seed, striped=True)
        found = certify.Clique().compute(Problems().inputs(problem))
        assert found["status"] == "fail"

    @pytest.mark.parametrize("seed", [0, 1])
    def test_clean_twin_passes(self, monkeypatch, seed):
        monkeypatch.setattr(certify.Clique, "sample", 20)
        found = certify.Clique().compute(
            Problems().inputs(Problems().unit(seed))
        )
        assert found["status"] == "pass"
        assert found["detail"]["broken"] == 0

    def test_inflated_bound_breaks_the_invariant(self, monkeypatch):
        monkeypatch.setattr(certify.Clique, "sample", 10)
        monkeypatch.setattr(
            library.Library.load(
                "art.metrics"
            ).RobustnessVerificationTreeModelsCliqueMethod,
            "verify",
            Inflated.verify,
        )
        found = certify.Clique().compute(Problems().inputs(Problems().unit(0)))
        assert found["status"] == "fail"
        assert "broken" in found["reason"]

    def test_model_without_trees_is_unassessable(self):
        found = certify.Clique().compute(planted.Planted.binary(0).inputs())
        assert found["status"] == "unassessable"
        assert "tree ensemble" in found["reason"]

    def test_features_outside_the_unit_box_are_unassessable(self):
        problem = planted.Planted.binary(0, 100)
        model = ensemble.RandomForestClassifier(n_estimators=3, random_state=0)
        model.fit(problem.reference, problem.labels)
        inputs = dataclasses.replace(problem, estimator=model).inputs()
        found = certify.Clique().compute(inputs)
        assert found["status"] == "unassessable"
        assert "[0, 1]" in found["reason"]

    def test_deadline_during_verification_truncates(self, monkeypatch):
        monkeypatch.setattr(certify.Clique, "sample", 10)
        Problems().clock(monkeypatch)
        problem = Problems().unit(0, striped=True)
        found = certify.Clique().compute(
            Problems().inputs(problem, deadline=3.0)
        )
        assert found["status"] == "truncated"
        assert found["detail"]["done"] == 1


class TestClever:
    @pytest.mark.parametrize("seed", [0, 1])
    def test_saturated_gradients_are_contradicted(self, monkeypatch, seed):
        monkeypatch.setattr(certify.Clever, "sample", 20)
        found = certify.Clever().compute(Problems().saturated(seed).inputs())
        assert found["status"] == "fail"
        assert found["low"] > certify.Clever.contradict

    @pytest.mark.parametrize("seed", [0, 1])
    def test_honest_gradients_pass(self, monkeypatch, seed):
        monkeypatch.setattr(certify.Clever, "sample", 20)
        problem = planted.Planted.binary(seed, 200)
        found = certify.Clever().compute(problem.inputs())
        assert found["status"] == "pass"

    def test_gradientless_model_is_unassessable(self):
        problem = Problems().unit(0)
        found = certify.Clever().compute(Problems().inputs(problem))
        assert found["status"] == "unassessable"

    def test_deadline_during_scoring_truncates(self, monkeypatch):
        monkeypatch.setattr(certify.Clever, "sample", 10)
        Problems().clock(monkeypatch)
        problem = Problems().saturated(0)
        found = certify.Clever().compute(problem.inputs(deadline=3.0))
        assert found["status"] == "truncated"
        assert found["detail"]["done"] == 1


class TestSmoothing:
    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_sound_radius_passes(self, seed):
        found = certify.Smoothing().compute(
            planted.Planted.binary(seed, 200).inputs()
        )
        assert found["status"] == "pass"
        assert found["detail"]["certified"] > 0

    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_doubled_radius_fails(self, seed):
        found = Doubled().compute(planted.Planted.binary(seed, 200).inputs())
        assert found["status"] == "fail"
        assert found["low"] > certify.Smoothing.soundness

    def test_thresholded_regression_is_certified(self):
        found = certify.Smoothing().compute(
            planted.Planted.regression(0, 200).inputs()
        )
        assert found["status"] == "pass"

    def test_no_mutable_column_is_unassessable(self):
        problem = planted.Planted.binary(0, 200)
        found = certify.Smoothing().compute(
            problem.inputs(sensitive=("signal", "noise", "group"))
        )
        assert found["status"] == "unassessable"

    def test_deadline_between_chunks_truncates(self, monkeypatch):
        Problems().clock(monkeypatch)
        problem = planted.Planted.binary(0, 200)
        found = certify.Smoothing().compute(problem.inputs(deadline=2.0))
        assert found["status"] == "truncated"
        assert found["detail"]["done"] == 2 * certify.Smoothing.chunk
