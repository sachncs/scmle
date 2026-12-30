"""Tests for the B1 invariance and A7 differential probes."""

import dataclasses
import itertools
from typing import Any

import numpy
import pandas
from sklearn import base
from sklearn import linear_model

from scmle.contracts import tasks
from scmle.evaluation import diagnostics
from scmle.evaluation.behaviour import invariance
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict
from tests import planted


class Rolled(base.ClassifierMixin, base.BaseEstimator):
    """A planted row-order defect: each row gets its neighbour's prediction."""

    def fit(self, features: pandas.DataFrame, target: pandas.Series) -> Any:
        """Fits a logistic regression.

        Args:
            features: Development rows.
            target: Their labels.

        Returns:
            The fitted model.
        """
        self.model = linear_model.LogisticRegression().fit(features, target)
        self.classes_ = self.model.classes_
        return self

    def predict(self, features: pandas.DataFrame) -> numpy.ndarray:
        """Predicts each row as the row before it.

        Args:
            features: Rows to score.

        Returns:
            The rolled predictions.
        """
        return numpy.roll(self.model.predict(features), 1)


class Centred(Rolled):
    """A planted serving defect: rows are centred on their batch's mean."""

    def predict(self, features: pandas.DataFrame) -> numpy.ndarray:
        """Predicts after subtracting the batch mean.

        Args:
            features: Rows to score.

        Returns:
            Labels that depend on the other rows of the batch.
        """
        return self.model.predict(features - features.mean() + 0.3)

    def predict_proba(self, features: pandas.DataFrame) -> numpy.ndarray:
        """Probabilities after subtracting the batch mean.

        Args:
            features: Rows to score.

        Returns:
            Class probabilities that depend on the batch.
        """
        return self.model.predict_proba(features - features.mean() + 0.3)


class Lossy(Rolled):
    """A planted packaging defect: stored coefficients lose precision."""

    def predict(self, features: pandas.DataFrame) -> numpy.ndarray:
        """Predicts with the inner model.

        Args:
            features: Rows to score.

        Returns:
            The predicted classes.
        """
        return self.model.predict(features)

    def predict_proba(self, features: pandas.DataFrame) -> numpy.ndarray:
        """Probabilities of the inner model.

        Args:
            features: Rows to score.

        Returns:
            The class probabilities.
        """
        return self.model.predict_proba(features)

    def __setstate__(self, state: dict) -> None:
        """Reads the state back with float16 coefficients.

        Args:
            state: The pickled attributes.
        """
        self.__dict__.update(state)
        coef = self.model.coef_.astype(numpy.float16).astype(float)
        self.model.coef_ = coef


class TestInvariance:
    def verdict(self, problem, *, probe=None, **changes):
        found = (probe or invariance.Invariance()).compute(
            problem.inputs(**changes)
        )
        return verdict.Verdict.decode(found)

    def test_id_shortcut_fails(self):
        found = self.verdict(planted.Planted.shortcut(seed=1))
        assert found.status is verdict.Status.FAIL
        assert found.low > invariance.Invariance.flips
        assert found.detail["flips"]["shuffle code"] > 0
        assert found.ids == ("B1",) and found.axis is verdict.Axis.BEHAVIOUR

    def test_clean_twins_pass(self):
        for seed in range(3):
            for make in (
                planted.Planted.binary,
                planted.Planted.multiclass,
                planted.Planted.regression,
            ):
                found = self.verdict(make(seed=seed))
                assert found.status is verdict.Status.PASS, (make, seed)
                assert found.statistic == 0.0

    def test_declared_irrelevant_signal_fails(self):
        detector = invariance.Invariance(irrelevant=("signal",))
        found = self.verdict(planted.Planted.binary(), probe=detector)
        assert found.status is verdict.Status.FAIL
        assert found.detail["flips"]["shuffle signal"] > 0

    def test_row_order_dependence_fails(self):
        clean = planted.Planted.binary()
        rolled = Rolled().fit(clean.reference, clean.labels)
        found = self.verdict(dataclasses.replace(clean, estimator=rolled))
        assert found.status is verdict.Status.FAIL
        assert found.detail["flips"]["rows"] > 0

    def test_refused_column_order_is_listed_not_counted(self):
        found = self.verdict(planted.Planted.binary())
        assert found.detail["refused"] == ["columns"]
        assert "columns" not in found.detail["flips"]

    def test_few_rows_straddle_and_are_unassessable(self):
        found = self.verdict(planted.Planted.binary(rows=100))
        assert found.status is verdict.Status.UNASSESSABLE
        assert found.statistic == 0.0
        assert found.high > invariance.Invariance.flips
        assert "straddles" in found.reason

    def test_whole_number_measurement_is_not_an_identifier(self):
        clean = planted.Planted.binary(rows=1000)
        amounts = {
            name: frame.assign(signal=(frame.signal * 2e4 + 6e4).round())
            for name, frame in (
                ("reference", clean.reference),
                ("features", clean.features),
            )
        }
        model = linear_model.LogisticRegression().fit(
            amounts["reference"], clean.labels
        )
        problem = dataclasses.replace(
            clean,
            estimator=model,
            reference=amounts["reference"],
            features=amounts["features"],
        )
        assert problem.features.signal.nunique() > 0.95 * 1000
        assert invariance.Invariance().identifiers(problem.inputs()) == ()
        assert self.verdict(problem).status is verdict.Status.PASS

    def test_absent_irrelevant_column_is_unassessable(self):
        detector = invariance.Invariance(irrelevant=("missing",))
        found = self.verdict(planted.Planted.binary(), probe=detector)
        assert found.status is verdict.Status.UNASSESSABLE
        assert "absent" in found.reason

    def test_uncovered_task_is_unassessable(self):
        found = self.verdict(planted.Planted.binary(), task=tasks.Task.RANKING)
        assert found.status is verdict.Status.UNASSESSABLE

    def test_deadline_truncates_between_perturbations(self, monkeypatch):
        ticks = itertools.count()
        monkeypatch.setattr(
            diagnostics.Input, "clock", staticmethod(lambda: next(ticks))
        )
        found = self.verdict(planted.Planted.shortcut(), deadline=1.0)
        assert found.status is verdict.Status.TRUNCATED
        assert found.detail["done"] == 1 < found.detail["planned"]

    def test_passed_deadline_is_skipped(self):
        found = self.verdict(
            planted.Planted.binary(), deadline=diagnostics.Input.clock() - 1.0
        )
        assert found.status is verdict.Status.SKIPPED

    def test_straddling_floor_is_unassessable(self):
        bar = verdict.Floor(name="capability", value=0.9)
        found = invariance.Invariance().judge(95, 100, bar, {})
        assert found.status is verdict.Status.UNASSESSABLE
        assert invariance.Invariance().judge(0, 0, bar, {}).reason


class TestDifferential:
    def verdict(self, problem, **changes):
        found = invariance.Differential().compute(problem.inputs(**changes))
        return verdict.Verdict.decode(found)

    def replaced(self, model):
        clean = planted.Planted.binary(seed=2)
        fitted = model.fit(clean.reference, clean.labels)
        return dataclasses.replace(clean, estimator=fitted)

    def test_batch_dependent_serving_fails(self):
        found = self.verdict(self.replaced(Centred()))
        assert found.status is verdict.Status.FAIL
        assert found.detail["served"] > 0 and found.detail["stored"] == 0

    def test_lossy_stored_model_fails(self):
        found = self.verdict(self.replaced(Lossy()))
        assert found.status is verdict.Status.FAIL
        assert found.detail["stored"] > 0
        assert found.detail["largest"] > invariance.Differential.tolerance

    def test_clean_twins_pass(self):
        for seed in range(3):
            for make in (
                planted.Planted.binary,
                planted.Planted.multiclass,
                planted.Planted.regression,
            ):
                found = self.verdict(make(seed=seed))
                assert found.status is verdict.Status.PASS, (make, seed)
                assert found.detail["upper"] < 0.01
                assert found.threshold.name == "mismatches"

    def test_unstorable_model_is_unassessable(self):
        clean = planted.Planted.binary()
        model = Lossy().fit(clean.reference, clean.labels)
        model.hook = lambda: None
        found = self.verdict(dataclasses.replace(clean, estimator=model))
        assert found.status is verdict.Status.UNASSESSABLE
        assert "cannot be stored" in found.reason

    def test_uncovered_task_is_unassessable(self):
        found = self.verdict(planted.Planted.binary(), task=tasks.Task.SURVIVAL)
        assert found.status is verdict.Status.UNASSESSABLE

    def test_deadline_truncates_the_single_rows(self, monkeypatch):
        ticks = itertools.count()
        monkeypatch.setattr(
            diagnostics.Input, "clock", staticmethod(lambda: next(ticks))
        )
        found = self.verdict(planted.Planted.binary(), deadline=1.0)
        assert found.status is verdict.Status.TRUNCATED
        assert found.detail["done"] == 2
        assert found.detail["planned"] == invariance.Differential.served + 1


class TestChange:
    def test_values_differ_beyond_their_spread(self):
        change = invariance.Change.build(tasks.Task.REGRESSION, 0.05)
        base = numpy.array([0.0, 1.0, 2.0, 3.0])
        moved = change.differs(base, base + numpy.array([0, 0.01, 0.2, 0]))
        assert moved.tolist() == [False, False, True, False]

    def test_every_covered_task_has_a_comparison(self):
        assert invariance.Change.covered() == (
            diagnostics.CLASSIFICATION | diagnostics.REGRESSION_ONLY
        )
        assert probe.LEVEL == 0.95
