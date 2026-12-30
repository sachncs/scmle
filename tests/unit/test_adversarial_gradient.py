"""Tests for the gradient evasion attacks and the gradient-masking battery."""

import copy
import dataclasses
import itertools

import numpy
import pandas
import pytest
from sklearn import ensemble
from sklearn import linear_model

from scmle.evaluation import diagnostics
from scmle.evaluation.adversarial import gradient
from scmle.evaluation.holistic import library
from tests import planted


class Fragile:
    """Planted problems for the gradient attacks.

    `tiny`: the label rests on a feature whose typical spread is a sixtieth
    of its standard deviation (most rows within 0.1 SD of the boundary).
    `saturated`: the clean logistic model with coefficients times 1000, so
    the decisions are unchanged but the probabilities saturate and the
    gradients vanish (the distillation-like masking of section 2.4 D11).
    """

    def tiny(self, seed: int = 0) -> planted.Planted:
        """The tiny-margin binary problem.

        Args:
            seed: The seed.

        Returns:
            A logistic regression on the tiny-margin feature.
        """
        draw = planted.Draw(seed, 200)
        rng = draw.rng
        tail = rng.random(400) < 0.1
        draw.frame["signal"] = numpy.where(
            tail, rng.normal(0, 10, 400), rng.normal(0, 0.05, 400)
        )
        latent = draw.frame.signal + rng.normal(0, 0.002, 400)
        target = pandas.Series((latent > 0).astype(int))
        model = linear_model.LogisticRegression()
        return planted.Planted.split(draw, target, model, defect="tiny")

    def saturated(self, seed: int = 0) -> planted.Planted:
        """The clean binary problem with saturated probabilities.

        Args:
            seed: The seed.

        Returns:
            The problem with the scaled-up model.
        """
        clean = planted.Planted.binary(seed, 200)
        model = copy.deepcopy(clean.estimator)
        model.coef_ = model.coef_ * 1e3
        model.intercept_ = model.intercept_ * 1e3
        return dataclasses.replace(clean, estimator=model, defect="saturated")

    def forest(self) -> planted.Planted:
        """The clean binary problem with a forest, which has no gradient.

        Returns:
            The problem with a random forest.
        """
        clean = planted.Planted.binary(0, 200)
        model = ensemble.RandomForestClassifier(n_estimators=5, random_state=0)
        model.fit(clean.reference, clean.labels)
        return dataclasses.replace(clean, estimator=model)


ATTACKS = (
    gradient.Imperceptible,
    gradient.Fgsm,
    gradient.Pgd,
    gradient.Carlini,
    gradient.Fool,
)


class TestAttacks:
    @pytest.mark.parametrize("seed", [0, 1])
    @pytest.mark.parametrize("kind", ATTACKS)
    def test_planted_fragility_fails(self, monkeypatch, kind, seed):
        monkeypatch.setattr(kind, "sample", 30)
        found = kind().compute(Fragile().tiny(seed).inputs())
        assert found["status"] == "fail"
        assert found["low"] > kind.success

    @pytest.mark.parametrize("seed", [0, 1])
    @pytest.mark.parametrize("kind", ATTACKS)
    def test_clean_twin_passes(self, monkeypatch, kind, seed):
        monkeypatch.setattr(kind, "sample", 30)
        found = kind().compute(planted.Planted.binary(seed, 200).inputs())
        assert found["status"] == "pass"

    @pytest.mark.parametrize("kind", ATTACKS)
    def test_gradientless_model_is_unassessable(self, kind):
        found = kind().compute(Fragile().forest().inputs())
        assert found["status"] == "unassessable"
        assert found["reason"] == gradient.GRADIENTLESS

    @pytest.mark.parametrize("kind", ATTACKS)
    def test_deadline_between_chunks_truncates(self, monkeypatch, kind):
        monkeypatch.setattr(kind, "sample", 30)
        counter = itertools.count()
        monkeypatch.setattr(
            diagnostics.Input, "clock", staticmethod(lambda: next(counter))
        )
        found = kind().compute(Fragile().tiny(0).inputs(deadline=2.0))
        assert found["status"] == "truncated"
        assert found["detail"]["done"] == 2 * kind.chunk

    def test_deepfool_reports_art_robustness_metrics(self, monkeypatch):
        monkeypatch.setattr(gradient.Fool, "sample", 20)
        found = gradient.Fool().compute(planted.Planted.binary(0).inputs())
        assert found["detail"]["robustness"] > 0
        assert found["detail"]["sensitivity"] >= 0


class Crippled:
    """A planted broken attack: PGD with a budget far below `epsilon`."""

    def prepare(self, inputs: diagnostics.Input, bridge: object) -> object:
        """Builds PGD at a hundredth of the budget.

        Args:
            inputs: The evaluation data (unused).
            bridge: The bridge, with gradients.

        Returns:
            The crippled attack.
        """
        del inputs
        attacks = library.Library.load("art.attacks.evasion")
        return attacks.ProjectedGradientDescent(
            bridge.model,
            eps=self.epsilon / 100,
            eps_step=self.epsilon / 400,
            max_iter=5,
            verbose=False,
        )


class TestPgd:
    def test_broken_attack_fails_the_invariant(self, monkeypatch):
        monkeypatch.setattr(gradient.Pgd, "sample", 30)
        monkeypatch.setattr(gradient.Pgd, "prepare", Crippled.prepare)
        found = gradient.Pgd().compute(Fragile().tiny(0).inputs())
        assert found["status"] == "fail"
        assert "invariant" in found["reason"]
        assert found["detail"]["invariant"] < gradient.Pgd.alpha

    def test_sound_attack_keeps_the_invariant(self, monkeypatch):
        monkeypatch.setattr(gradient.Pgd, "sample", 30)
        found = gradient.Pgd().compute(Fragile().tiny(0).inputs())
        assert found["detail"]["invariant"] >= gradient.Pgd.alpha
        assert found["detail"]["fgsm"] <= found["detail"]["feasible"]


class TestMasking:
    @pytest.mark.parametrize("seed", [0, 1])
    def test_saturated_gradients_are_flagged(self, monkeypatch, seed):
        monkeypatch.setattr(gradient.Masking, "sample", 20)
        found = gradient.Masking().compute(Fragile().saturated(seed).inputs())
        assert found["status"] == "fail"
        assert found["statistic"] >= 1

    @pytest.mark.parametrize("seed", [0, 1])
    def test_honest_gradients_pass(self, monkeypatch, seed):
        monkeypatch.setattr(gradient.Masking, "sample", 20)
        found = gradient.Masking().compute(Fragile().tiny(seed).inputs())
        assert found["status"] == "pass"
        assert found["statistic"] == 0

    @pytest.mark.parametrize(
        ("pvalues", "count"),
        [
            ((0.03, 0.04), 0),
            ((0.02, 0.04), 2),
            ((0.02, 0.06), 1),
            ((0.2, 0.3), 0),
        ],
    )
    def test_flags_are_holm_corrected(self, pvalues, count):
        assert gradient.Masking().holm(pvalues) == count

    def test_gradientless_model_is_unassessable(self):
        found = gradient.Masking().compute(Fragile().forest().inputs())
        assert found["status"] == "unassessable"

    def test_deadline_between_chunks_truncates(self, monkeypatch):
        monkeypatch.setattr(gradient.Masking, "sample", 30)
        counter = itertools.count()
        monkeypatch.setattr(
            diagnostics.Input, "clock", staticmethod(lambda: next(counter))
        )
        found = gradient.Masking().compute(
            Fragile().saturated(0).inputs(deadline=2.0)
        )
        assert found["status"] == "truncated"


class TestAuto:
    def test_refuses_with_the_missing_bridge(self):
        found = gradient.Auto().compute(planted.Planted.binary(0).inputs())
        assert found["status"] == "unassessable"
        assert "AutoAttack" in found["reason"]
        assert found["ids"] == ["D12"]
