"""Tests for the anchor and counterfactual probes (H22, H23, H24)."""

import dataclasses
import itertools

import numpy
import pandas
import pytest
from sklearn import linear_model
from sklearn import tree

from scmle.evaluation import diagnostics
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict
from scmle.explainability import anchors
from tests import planted


class Loose(anchors.Validity):
    """H23 with a search that ignores the immutable sensitive column."""

    def actionable(self, inputs: diagnostics.Input) -> list[str]:
        """Every numeric column, the sensitive one included.

        Args:
            inputs: The evaluation data.

        Returns:
            The numeric columns.
        """
        return self.columns(inputs)


class Clock:
    """A clock that ticks once per reading, for deadline tests."""

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Replaces `diagnostics.Input.clock` with a tick counter.

        Args:
            monkeypatch: The pytest monkeypatch fixture.
        """
        ticks = itertools.count()
        monkeypatch.setattr(
            diagnostics.Input, "clock", staticmethod(lambda: next(ticks))
        )


class TestRule:
    """Interval predicates and the anchor search."""

    def test_rule_holds_inside_its_bounds(self):
        rule = anchors.Rule(
            bounds={"signal": (0.0, 1.0)}, precision=1.0, coverage=0.5
        )
        frame = pandas.DataFrame({"signal": [-1.0, 0.0, 0.5, 1.0, 2.0]})
        assert rule.holds(frame).tolist() == [False, False, True, True, False]

    def test_search_anchors_a_far_row_on_signal(self):
        problem = planted.Planted.binary()
        search = anchors.Anchors(
            problem.estimator.predict,
            problem.reference,
            ["signal", "noise"],
            target=0.95,
            minimum=20,
        )
        row = pandas.Series({"signal": 2.0, "noise": 0.0, "group": 1})
        rule = search.search(row, 1)
        assert list(rule.bounds) == ["signal"]
        assert rule.precision >= 0.95


class TestPrecision:
    """H22: anchor precision on fresh rows."""

    def moved(self, seed: int) -> planted.Planted:
        """A model leaning on `noise`, with `noise` shifted at evaluation.

        Args:
            seed: The seed.

        Returns:
            A problem whose anchors on `signal` stop transferring.
        """
        draw = planted.Draw(seed, planted.ROWS)
        target = draw.label(0.3, 0.6 * draw.frame.noise)
        fitted = planted.Planted.split(
            draw, target, linear_model.LogisticRegression()
        )
        features = fitted.features.assign(noise=fitted.features.noise + 2.0)
        return dataclasses.replace(fitted, features=features)

    def test_untransferable_precision_fails(self):
        found = verdict.Verdict.decode(
            anchors.Precision().compute(self.moved(0).inputs())
        )
        assert found.status is verdict.Status.FAIL
        assert found.high is not None and found.high < 0.95

    def test_clean_twins_pass(self):
        for seed in range(2):
            for problem in (
                planted.Planted.binary(seed),
                planted.Planted.multiclass(seed),
            ):
                report = anchors.Precision().compute(problem.inputs())
                assert report["status"] == "pass", (seed, problem.task)

    def test_no_claimed_anchor_is_unassessable(self):
        report = anchors.Precision().compute(planted.Planted.overfit().inputs())
        assert report["status"] == "unassessable"
        assert report["detail"]["claimed"] == 0

    def test_few_claimed_anchors_are_unassessable(self):
        class Short(anchors.Precision):
            """Explains too few rows for an interval over anchors."""

            count = 4

        report = Short().compute(planted.Planted.binary().inputs())
        assert report["status"] == "unassessable"
        assert report["detail"]["claimed"] < 5

    def test_regression_is_unassessable(self):
        report = anchors.Precision().compute(
            planted.Planted.regression().inputs()
        )
        assert report["status"] == "unassessable"

    def test_deadline_truncates(self, monkeypatch):
        Clock().install(monkeypatch)
        inputs = planted.Planted.binary().inputs(deadline=3.5)
        found = verdict.Verdict.decode(anchors.Precision().compute(inputs))
        assert found.status is verdict.Status.TRUNCATED
        assert (found.detail["done"], found.detail["planned"]) == (3, 60)


class TestValidity:
    """H23: counterfactual validity and immutables."""

    def test_ignored_immutable_fails(self):
        problem = planted.Planted.biased(strength=8.0)
        found = verdict.Verdict.decode(Loose().compute(problem.inputs()))
        assert found.status is verdict.Status.FAIL
        assert found.detail["touched"] > 0

    def test_counterfactuals_are_valid(self):
        for problem in (planted.Planted.binary(), planted.Planted.biased()):
            found = verdict.Verdict.decode(
                anchors.Validity().compute(problem.inputs())
            )
            assert found.status is verdict.Status.PASS, problem.defect
            assert found.detail["stale"] == found.detail["touched"] == 0
            assert found.detail["found"] > 0

    def test_without_probabilities_is_unassessable(self):
        problem = planted.Planted.binary()
        model = tree.DecisionTreeRegressor(max_depth=2).fit(
            problem.reference, problem.labels
        )
        inputs = problem.inputs(estimator=model)
        report = anchors.Validity().compute(inputs)
        assert report["status"] == "unassessable"
        assert "probabilities" in report["reason"]

    def test_multiclass_is_unassessable(self):
        report = anchors.Validity().compute(
            planted.Planted.multiclass().inputs()
        )
        assert report["status"] == "unassessable"

    def test_deadline_truncates(self, monkeypatch):
        Clock().install(monkeypatch)
        inputs = planted.Planted.binary().inputs(deadline=3.5)
        found = verdict.Verdict.decode(anchors.Validity().compute(inputs))
        assert found.status is verdict.Status.TRUNCATED
        assert (found.detail["done"], found.detail["planned"]) == (3, 20)


class TestRetrained:
    """H24: counterfactual robustness to retraining."""

    def deep(self, seed: int) -> planted.Planted:
        """A fully grown tree on noisy labels, unstable under refits.

        Args:
            seed: The seed.

        Returns:
            The problem.
        """
        draw = planted.Draw(seed, planted.ROWS)
        model = tree.DecisionTreeClassifier(random_state=seed)
        return planted.Planted.split(draw, draw.label(1.0), model)

    def test_unstable_model_fails(self):
        found = verdict.Verdict.decode(
            anchors.Retrained().compute(self.deep(0).inputs())
        )
        assert found.status is verdict.Status.FAIL
        assert found.low is not None and found.low > 0.10

    def test_stable_model_passes(self):
        for seed in range(2):
            report = anchors.Retrained().compute(
                planted.Planted.binary(seed).inputs()
            )
            assert report["status"] == "pass", seed

    def test_without_labels_is_unassessable(self):
        inputs = planted.Planted.binary().inputs(labels=None)
        report = anchors.Retrained().compute(inputs)
        assert report["status"] == "unassessable"

    def test_few_counterfactuals_are_unassessable(self):
        class Short(anchors.Retrained):
            """Searches too few rows for an interval over counterfactuals."""

            count = 3

        report = Short().compute(planted.Planted.binary().inputs())
        assert report["status"] == "unassessable"
        assert report["detail"]["found"] <= 3

    def test_deadline_truncates(self, monkeypatch):
        Clock().install(monkeypatch)
        inputs = planted.Planted.binary().inputs(deadline=3.5)
        found = verdict.Verdict.decode(anchors.Retrained().compute(inputs))
        assert found.status is verdict.Status.TRUNCATED


class TestRegistry:
    """Every probe here is registered under its catalogue id."""

    def test_registered(self):
        for name, member in (
            ("H22", anchors.Precision),
            ("H23", anchors.Validity),
            ("H24", anchors.Retrained),
        ):
            assert member in probe.Probe.registry[name]
        assert numpy.isclose(anchors.Retrained.margin, 0.1)
