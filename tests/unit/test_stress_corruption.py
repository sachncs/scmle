"""Tests for the corruption-severity probe (I6) and its corruption types.

A tree fitted to a fine-grained label (sin of the signal) loses far more
than `fragile` under mild noise and fails; the clean logistic twin passes;
a model that returns NaN probabilities for blanked rows fails outright as
a silent mis-prediction; a model that refuses blanked rows is recorded as
guarded; every type and severity is reported; a deadline cut between
cells is truncated.
"""

import itertools

import numpy
import pandas
import pytest
from sklearn import base
from sklearn import tree

from scmle.contracts import data
from scmle.evaluation import diagnostics
from scmle.evaluation.stress import corruption
from tests import planted


class Careless(base.ClassifierMixin, base.BaseEstimator):
    """A binary model that returns NaN probabilities for incomplete rows.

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
        """The base probabilities, NaN on rows with a missing cell.

        Args:
            features: Rows to score.

        Returns:
            Two columns per row.
        """
        matrix = self.base.predict_proba(features.fillna(0.0))
        matrix[features.isna().any(axis=1).to_numpy()] = numpy.nan
        return matrix

    def predict(self, features):
        """The base labels with missing cells read as zero (silently).

        Args:
            features: Rows to score.

        Returns:
            One label per row.
        """
        return self.base.predict(features.fillna(0.0))


class Problems:
    """Local planted problems for the corruption probe."""

    def fragile(self, seed):
        """A tree fitted to the fine-grained label sin(15 signal) > 0.

        Args:
            seed: The seed.

        Returns:
            The planted problem: clean AUC above 0.9, broken by 0.1 SD.
        """
        draw = planted.Draw(seed, 400)
        target = (numpy.sin(15 * draw.frame.signal) > 0).astype(int)
        model = tree.DecisionTreeClassifier(random_state=seed)
        return planted.Planted.split(
            draw, target, model, defect="fragile", columns=("signal",)
        )


class Ticking:
    """Replaces the deadline clock with a counter."""

    @pytest.fixture
    def ticking(self, monkeypatch):
        """Makes every clock read one tick later than the last."""
        ticks = itertools.count()
        monkeypatch.setattr(
            diagnostics.Input, "clock", staticmethod(lambda: next(ticks))
        )


class TestGraded:
    def frame(self):
        """A small mixed frame and its plan.

        Returns:
            The frame and an input that reads it.
        """
        problem = planted.Planted.binary(0, 50)
        features = problem.features.assign(colour=["a", "b"] * 25)
        plan = data.Blueprint(
            numeric=("signal", "noise", "group"), categorical=("colour",)
        )
        return features, problem.inputs(features=features, plan=plan)

    def test_every_type_registers_with_three_severities(self):
        assert set(corruption.Graded.registry) == {
            "mcar", "mar", "mnar", "noise", "units", "shrink",
            "unseen", "remap", "merge", "swap", "drop",
        }  # fmt: skip

    @pytest.mark.parametrize("kind", sorted(corruption.Graded.registry))
    def test_every_type_changes_a_mixed_frame(self, kind):
        features, inputs = self.frame()
        stressor = corruption.Graded.registry[kind].grade(5)
        damaged = stressor.corrupt(
            features, inputs, numpy.random.default_rng(0)
        )
        assert not damaged.equals(features)
        assert features.equals(self.frame()[0])

    def test_mnar_blanks_the_largest_values(self):
        features, inputs = self.frame()
        damaged = corruption.Mnar.grade(2).corrupt(
            features, inputs, numpy.random.default_rng(0)
        )
        blanked = features.signal[damaged.signal.isna()]
        kept = features.signal[damaged.signal.notna()]
        assert blanked.min() > kept.max()

    def test_units_at_severity_five_is_a_thousandfold(self):
        assert corruption.Units.grade(5).factor == pytest.approx(1000.0)
        assert corruption.Shrink.grade(5).factor == pytest.approx(0.001)

    def test_merge_uses_the_most_frequent_level(self):
        values = pandas.Series(["a", "b", "b"])
        merged = corruption.Merge(1.0).replacement(
            values, numpy.random.default_rng(0)
        )
        assert set(merged) == {"b"}


class TestSeverity(Ticking):
    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_fragile_model_fails(self, seed):
        found = corruption.Severity().compute(Problems().fragile(seed).inputs())
        assert found["status"] == "fail"
        assert found["detail"]["worst"] == "noise"
        assert found["statistic"] > corruption.Severity.fragile

    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_clean_twin_passes(self, seed):
        found = corruption.Severity().compute(
            planted.Planted.binary(seed).inputs()
        )
        assert found["status"] == "pass"
        table = found["detail"]["table"]
        assert set(table) == set(corruption.Graded.registry)
        assert all(set(row) == {"1", "3", "5"} for row in table.values())
        assert table["mcar"]["1"] == "refused"
        assert table["unseen"]["1"] == "inapplicable"

    def test_silent_nan_fails_outright(self):
        problem = planted.Planted.binary()
        inputs = problem.inputs(estimator=Careless(problem.estimator))
        found = corruption.Severity().compute(inputs)
        assert found["status"] == "fail"
        assert found["threshold"]["name"] == "silent"
        assert "mcar@1" in found["detail"]["cells"]
        assert found["detail"]["silent"] == len(found["detail"]["cells"])

    def test_declared_types_replace_the_default_gate(self):
        problem = Problems().fragile(0)
        found = corruption.Severity(declared=("swap",)).compute(
            problem.inputs()
        )
        assert found["detail"]["declared"] == ["swap"]
        assert found["detail"]["worst"] == "swap"

    def test_nothing_scorable_at_the_gate_is_unassessable(self):
        problem = planted.Planted.binary()
        found = corruption.Severity(declared=("mcar",)).compute(
            problem.inputs()
        )
        assert found["status"] == "unassessable"

    def test_deadline_between_cells_truncates(self, ticking):
        found = corruption.Severity().compute(
            planted.Planted.binary().inputs(deadline=5)
        )
        assert found["status"] == "truncated"
        assert found["detail"]["done"] < found["detail"]["planned"]
