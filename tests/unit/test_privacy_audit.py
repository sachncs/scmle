"""Tests for the differential-privacy audits (G13, G14).

A forest that claims epsilon = 1 but adds no noise (the planted bug) must
be refuted by both audits; a mechanism whose output ignores the data is
private for any epsilon and must pass; a model with no claim is not
audited; a deadline that cuts the runs is reported as truncated.
"""

import dataclasses
import itertools

import pytest
from sklearn import dummy
from sklearn import ensemble
from sklearn import svm

from scmle.evaluation import diagnostics
from scmle.evaluation.holistic import verdict
from scmle.evaluation.privacy import audit
from tests import planted

AUDITS = (audit.Multi, audit.Single)


class Leaky(ensemble.RandomForestClassifier):
    """A forest that claims differential privacy but adds no noise."""

    def __init__(
        self,
        epsilon: float = 1.0,
        accountant: object = None,
        n_estimators: int = 10,
        bootstrap: bool = False,
        random_state: int = 0,
    ) -> None:
        """Builds the forest with its false claim.

        Args:
            epsilon: The claimed epsilon.
            accountant: The privacy accountant (diffprivlib's convention).
            n_estimators: Trees.
            bootstrap: Whether trees see bootstrap samples.
            random_state: The seed.
        """
        super().__init__(
            n_estimators=n_estimators,
            bootstrap=bootstrap,
            random_state=random_state,
        )
        self.epsilon = epsilon
        self.accountant = accountant


class Blind(dummy.DummyClassifier):
    """A mechanism whose output ignores the data: private for any epsilon."""

    def __init__(
        self,
        epsilon: float = 1.0,
        delta: float = 0.0,
        accountant: object = None,
        strategy: str = "uniform",
    ) -> None:
        """Builds the mechanism with its claim.

        Args:
            epsilon: The claimed epsilon.
            delta: The claimed delta.
            accountant: The privacy accountant (diffprivlib's convention).
            strategy: DummyClassifier's strategy.
        """
        super().__init__(strategy=strategy)
        self.epsilon = epsilon
        self.delta = delta
        self.accountant = accountant


class TestAudits:
    def problem(self, model, seed=0):
        clean = planted.Planted.binary(seed=seed)
        fitted = model.fit(clean.reference, clean.labels)
        return dataclasses.replace(clean, estimator=fitted)

    @pytest.fixture(autouse=True)
    def fewer(self, monkeypatch):
        monkeypatch.setattr(audit.Multi, "runs", 60)

    @pytest.mark.parametrize("kind", AUDITS)
    def test_planted_false_claim_fails(self, kind):
        found = verdict.Verdict.decode(
            kind().compute(self.problem(Leaky()).inputs())
        )
        assert found.status is verdict.Status.FAIL
        assert found.low > 1.0
        assert found.threshold.name == "epsilon"

    @pytest.mark.parametrize("kind", AUDITS)
    def test_data_blind_mechanism_passes(self, kind):
        for seed in range(3):
            report = kind().compute(self.problem(Blind(), seed).inputs())
            assert report["status"] == "pass", seed

    @pytest.mark.parametrize("kind", AUDITS)
    def test_model_without_claim_is_unassessable(self, kind):
        report = kind().compute(planted.Planted.overfit().inputs())
        assert report["status"] == "unassessable"
        assert "epsilon" in report["reason"]

    @pytest.mark.parametrize("kind", AUDITS)
    def test_loss_parameter_named_epsilon_is_no_claim(self, kind):
        value = planted.Planted.regression()
        model = svm.SVR(epsilon=0.1).fit(value.reference, value.labels)
        report = kind().compute(value.inputs(estimator=model))
        assert report["status"] == "unassessable"
        assert "accountant" in report["reason"]

    def test_one_run_refuses_an_approximate_claim(self):
        report = audit.Single().compute(
            self.problem(Blind(delta=1e-5)).inputs()
        )
        assert report["status"] == "unassessable"
        assert "delta" in report["reason"]

    def test_one_run_pass_carries_its_caveat(self):
        report = audit.Single().compute(self.problem(Blind()).inputs())
        assert "weak evidence" in report["detail"]["caveat"]

    def test_deadline_mid_runs_is_truncated(self, monkeypatch):
        ticks = itertools.count()
        monkeypatch.setattr(
            diagnostics.Input, "clock", staticmethod(lambda: next(ticks))
        )
        inputs = self.problem(Leaky()).inputs(deadline=20.0)
        report = audit.Multi().compute(inputs)
        assert report["status"] == "truncated"
        assert report["detail"]["done"] < report["detail"]["planned"]

    def test_passed_deadline_is_skipped(self):
        inputs = self.problem(Leaky()).inputs(
            deadline=diagnostics.Input.clock() - 1.0
        )
        assert audit.Single().compute(inputs)["status"] == "skipped"

    def test_bound_is_zero_when_chance_explains_the_guesses(self):
        assert audit.Single().lowest(100, 200) == 0.0
        assert audit.Single().lowest(200, 200) > 3.0
