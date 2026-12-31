"""Tests for the black-box evasion attacks and the default `Excess` test.

Each attack runs on a small sample (a few seconds): a planted fragile
problem must fail, its clean twin must pass, an inapplicable model or task
is unassessable, and a deadline between chunks gives a truncated verdict
with the partial rate.
"""

import dataclasses
import itertools

import numpy
import pandas
import pytest
from sklearn import linear_model
from sklearn import svm
from sklearn import tree

from scmle.contracts import tasks
from scmle.evaluation import diagnostics
from scmle.evaluation.adversarial import blackbox
from scmle.evaluation.adversarial import evasion
from tests import planted


class Fragile:
    """Planted fragile problems for the attacks.

    `tiny`: the label rests on `signal`, mostly N(0, 0.05) with a 10%
    N(0, 10) tail, so its standard deviation is about 3 while most rows
    sit within a tenth of it from the boundary. `wide`: a near-linear model
    on many weak features, which random noise barely moves but the
    worst-case direction of the same norm flips (Goodfellow et al.).
    """

    def tiny(
        self,
        seed: int = 0,
        model: object = None,
        classes: int = 2,
    ) -> planted.Planted:
        """The tiny-margin problem.

        Args:
            seed: The seed.
            model: The unfitted model (a logistic regression by default).
            classes: 2 for binary, 3 for multiclass.

        Returns:
            The fitted problem.
        """
        draw = planted.Draw(seed, 200)
        rng = draw.rng
        tail = rng.random(400) < (0.1 if classes == 2 else 0.05)
        core = 0.05 if classes == 2 else 0.02
        draw.frame["signal"] = numpy.where(
            tail, rng.normal(0, 10, 400), rng.normal(0, core, 400)
        )
        latent = draw.frame.signal + rng.normal(0, 0.002, 400)
        task = tasks.Task.BINARY
        target = pandas.Series((latent > 0).astype(int))
        fitted = model or linear_model.LogisticRegression()
        if classes > 2:
            task = tasks.Task.MULTICLASS
            target = pandas.Series(numpy.digitize(latent, [-0.01, 0.01]))
            fitted = linear_model.LogisticRegression(C=1000, max_iter=2000)
        return planted.Planted.split(
            draw, target, fitted, task, defect="tiny", columns=("signal",)
        )

    def wide(self, seed: int = 0, width: int = 100) -> planted.Planted:
        """The near-linear model on many weak features.

        Args:
            seed: The seed.
            width: The number of features.

        Returns:
            A logistic regression on their sum plus noise.
        """
        draw = planted.Draw(seed, 200)
        rng = draw.rng
        draw.frame = pandas.DataFrame(
            {f"x{k}": rng.normal(size=400) for k in range(width)}
        )
        latent = draw.frame.sum(axis=1) + rng.normal(0, 1, 400)
        model = linear_model.LogisticRegression(max_iter=2000)
        return planted.Planted.split(
            draw, (latent > 0).astype(int), model, defect="wide"
        )

    def clock(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Replaces the deadline clock with a counter of its readings.

        Args:
            monkeypatch: The pytest fixture.
        """
        counter = itertools.count()
        monkeypatch.setattr(
            diagnostics.Input, "clock", staticmethod(lambda: next(counter))
        )


class TestExcess:
    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_clean_twin_passes(self, monkeypatch, seed):
        monkeypatch.setattr(evasion.Excess, "sample", 30)
        found = evasion.Excess().compute(planted.Planted.binary(seed).inputs())
        assert found["status"] == "pass"
        assert found["threshold"]["name"] == "excess"

    @pytest.mark.parametrize("seed", [0, 1])
    def test_planted_fragility_fails(self, monkeypatch, seed):
        monkeypatch.setattr(evasion.Excess, "sample", 30)
        found = evasion.Excess().compute(Fragile().tiny(seed).inputs())
        assert found["status"] == "fail"
        assert found["detail"]["attack"] > found["detail"]["random"]
        assert found["ids"] == ["D3", "D8", "D17"]

    def test_feasibility_counts_come_first(self, monkeypatch):
        monkeypatch.setattr(evasion.Excess, "sample", 20)
        found = evasion.Excess().compute(Fragile().tiny(0).inputs())
        keys = list(found["detail"])
        assert keys.index("raw") < keys.index("feasible")
        assert found["detail"]["feasible"] <= found["detail"]["raw"]

    def test_uncovered_task_is_unassessable(self):
        problem = planted.Planted.binary(0)
        inputs = dataclasses.replace(
            problem.inputs(), task=tasks.Task.MULTILABEL
        )
        assert evasion.Excess().compute(inputs)["status"] == "unassessable"


class TestJump:
    @pytest.mark.parametrize("seed", [0, 2])
    def test_planted_fragility_fails(self, monkeypatch, seed):
        monkeypatch.setattr(evasion.Jump, "sample", 30)
        found = evasion.Jump().compute(Fragile().tiny(seed).inputs())
        assert found["status"] == "fail"
        assert found["low"] > evasion.Jump.success

    @pytest.mark.parametrize("seed", [0, 1])
    def test_clean_twin_passes(self, monkeypatch, seed):
        monkeypatch.setattr(evasion.Jump, "sample", 20)
        found = evasion.Jump().compute(planted.Planted.binary(seed).inputs())
        assert found["status"] == "pass"

    def test_pvalue_tests_the_success_ceiling(self, monkeypatch):
        monkeypatch.setattr(evasion.Jump, "sample", 30)
        found = evasion.Jump().compute(Fragile().tiny(0).inputs())
        hits, rows = found["detail"]["feasible"], found["detail"]["attacked"]
        expected = evasion.stats.binomtest(
            hits, rows, evasion.Jump.success, alternative="greater"
        ).pvalue
        assert found["detail"]["pvalue"] == pytest.approx(expected)
        assert found["detail"]["pvalue"] < 0.05

    def test_regression_decision_is_attacked(self, monkeypatch):
        monkeypatch.setattr(evasion.Jump, "sample", 10)
        found = evasion.Jump().compute(planted.Planted.regression(0).inputs())
        assert found["status"] == "pass"
        assert "median" in found["detail"]["decision"]


class TestTransfer:
    @pytest.mark.parametrize("seed", [0, 1])
    def test_planted_linearity_fails(self, monkeypatch, seed):
        monkeypatch.setattr(evasion.Transfer, "sample", 30)
        found = evasion.Transfer().compute(Fragile().wide(seed).inputs())
        assert found["status"] == "fail"

    @pytest.mark.parametrize("seed", [0, 1])
    def test_clean_twin_passes(self, monkeypatch, seed):
        monkeypatch.setattr(evasion.Transfer, "sample", 30)
        problem = planted.Planted.binary(seed)
        assert evasion.Transfer().compute(problem.inputs())["status"] == "pass"

    def test_no_development_rows_is_unassessable(self):
        inputs = planted.Planted.binary(0).inputs(reference=None)
        found = evasion.Transfer().compute(inputs)
        assert found["status"] == "unassessable"
        assert "surrogate" in found["reason"]


class TestBoundary:
    def test_planted_fragility_fails(self, monkeypatch):
        monkeypatch.setattr(blackbox.Boundary, "sample", 20)
        model = tree.DecisionTreeClassifier(max_depth=3)
        found = blackbox.Boundary().compute(Fragile().tiny(0, model).inputs())
        assert found["status"] == "fail"

    def test_clean_twin_passes(self, monkeypatch):
        monkeypatch.setattr(blackbox.Boundary, "sample", 20)
        found = blackbox.Boundary().compute(planted.Planted.binary(0).inputs())
        assert found["status"] == "pass"

    def test_two_runs_agree(self, monkeypatch):
        monkeypatch.setattr(blackbox.Boundary, "sample", 20)
        model = tree.DecisionTreeClassifier(max_depth=3)
        inputs = Fragile().tiny(0, model).inputs()
        first = blackbox.Boundary().compute(inputs)
        second = blackbox.Boundary().compute(inputs)
        assert first["detail"]["attacked"] == 20
        assert first == second


class TestZoo:
    def test_planted_fragility_fails(self, monkeypatch):
        monkeypatch.setattr(blackbox.Zoo, "sample", 20)
        found = blackbox.Zoo().compute(Fragile().tiny(0).inputs())
        assert found["status"] == "fail"

    def test_clean_twin_passes(self, monkeypatch):
        monkeypatch.setattr(blackbox.Zoo, "sample", 20)
        found = blackbox.Zoo().compute(planted.Planted.binary(0).inputs())
        assert found["status"] == "pass"

    def test_without_probabilities_is_unassessable(self):
        problem = planted.Planted.binary(0)
        model = svm.LinearSVC().fit(problem.reference, problem.labels)
        inputs = dataclasses.replace(problem, estimator=model).inputs()
        found = blackbox.Zoo().compute(inputs)
        assert found["status"] == "unassessable"
        assert "probabilities" in found["reason"]

    def test_regression_is_unassessable(self):
        found = blackbox.Zoo().compute(planted.Planted.regression(0).inputs())
        assert found["status"] == "unassessable"


class TestBudget:
    def configure(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Shrinks Sign-OPT to a unit-test budget.

        Args:
            monkeypatch: The pytest fixture.
        """
        monkeypatch.setattr(blackbox.Budget, "sample", 12)
        monkeypatch.setattr(blackbox.Budget, "queries", 400)
        monkeypatch.setattr(blackbox.Budget, "iterations", 30)

    def test_planted_fragility_fails(self, monkeypatch):
        self.configure(monkeypatch)
        found = blackbox.Budget().compute(Fragile().tiny(0, classes=3).inputs())
        assert found["status"] == "fail"

    def test_clean_twin_passes(self, monkeypatch):
        self.configure(monkeypatch)
        problem = planted.Planted.multiclass(0)
        assert blackbox.Budget().compute(problem.inputs())["status"] == "pass"

    def test_binary_is_unassessable(self):
        found = blackbox.Budget().compute(planted.Planted.binary(0).inputs())
        assert found["status"] == "unassessable"


class TestBranch:
    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_planted_fragility_fails(self, monkeypatch, seed):
        monkeypatch.setattr(evasion.Branch, "sample", 30)
        stump = tree.DecisionTreeClassifier(max_depth=1)
        found = evasion.Branch().compute(Fragile().tiny(seed, stump).inputs())
        assert found["status"] == "fail"

    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_clean_twin_passes(self, monkeypatch, seed):
        monkeypatch.setattr(evasion.Branch, "sample", 30)
        problem = planted.Planted.binary(seed)
        model = tree.DecisionTreeClassifier(max_depth=2, random_state=0)
        model.fit(problem.reference, problem.labels)
        inputs = dataclasses.replace(problem, estimator=model).inputs()
        assert evasion.Branch().compute(inputs)["status"] == "pass"

    def test_not_a_tree_is_unassessable(self):
        found = evasion.Branch().compute(planted.Planted.binary(0).inputs())
        assert found["status"] == "unassessable"
        assert "decision tree" in found["reason"]


class TestTruncation:
    @pytest.mark.parametrize(
        "kind",
        [evasion.Jump, blackbox.Boundary, blackbox.Zoo, evasion.Branch],
    )
    def test_deadline_between_chunks_truncates(self, monkeypatch, kind):
        monkeypatch.setattr(kind, "sample", 30)
        Fragile().clock(monkeypatch)
        model = tree.DecisionTreeClassifier(max_depth=1)
        problem = Fragile().tiny(0, model if kind is evasion.Branch else None)
        found = kind().compute(problem.inputs(deadline=2.0))
        assert found["status"] == "truncated"
        assert found["detail"]["done"] == 2 * kind.chunk
        assert found["statistic"] is not None
        assert found["low"] is not None
        assert found["threshold"]["name"] == "success"

    @pytest.mark.parametrize("kind", [evasion.Excess, evasion.Transfer])
    def test_truncated_excess_reports_the_excess(self, monkeypatch, kind):
        monkeypatch.setattr(kind, "sample", 30)
        Fragile().clock(monkeypatch)
        found = kind().compute(Fragile().tiny(0).inputs(deadline=2.0))
        assert found["status"] == "truncated"
        assert found["detail"]["done"] == 2 * kind.chunk
        assert found["threshold"]["name"] == "excess"
        detail = found["detail"]
        assert found["statistic"] == pytest.approx(
            detail["attack"] - detail["random"]
        )
        assert found["low"] is None

    def test_deadline_before_any_chunk_has_no_reading(self, monkeypatch):
        monkeypatch.setattr(evasion.Jump, "sample", 30)
        Fragile().clock(monkeypatch)
        found = evasion.Jump().compute(Fragile().tiny(0).inputs(deadline=0.5))
        assert found["status"] == "truncated"
        assert found["statistic"] is None
        assert found["detail"]["done"] == 0
