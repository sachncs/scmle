"""Tests for the A5 metamorphic-relation probe and its relations."""

import dataclasses
import itertools
from typing import Any

import numpy
import pandas
from sklearn import base
from sklearn import linear_model
from sklearn import naive_bayes
from sklearn import svm
from sklearn import tree

from scmle.contracts import tasks
from scmle.evaluation import diagnostics
from scmle.evaluation.behaviour import metamorphic
from scmle.evaluation.holistic import verdict
from tests import planted


class Positional(base.ClassifierMixin, base.BaseEstimator):
    """A planted column-order mutant: it learns from the first column only."""

    def fit(self, features: pandas.DataFrame, target: pandas.Series) -> Any:
        """Fits a logistic regression on the first column.

        Args:
            features: Development rows.
            target: Their labels.

        Returns:
            The fitted model.
        """
        self.model = linear_model.LogisticRegression().fit(
            features.iloc[:, :1].to_numpy(), target
        )
        self.classes_ = self.model.classes_
        return self

    def predict(self, features: pandas.DataFrame) -> numpy.ndarray:
        """Predicts from the first column.

        Args:
            features: Rows to score.

        Returns:
            The predicted classes.
        """
        return self.model.predict(features.iloc[:, :1].to_numpy())


class Ordered(Positional):
    """A planted row-order mutant: it learns from the first eighth of rows."""

    def fit(self, features: pandas.DataFrame, target: pandas.Series) -> Any:
        """Fits a logistic regression on the first eighth of the rows.

        Args:
            features: Development rows.
            target: Their labels.

        Returns:
            The fitted model.
        """
        half = len(features) // 8
        self.model = linear_model.LogisticRegression().fit(
            features.iloc[:half], target.iloc[:half]
        )
        self.classes_ = self.model.classes_
        return self

    def predict(self, features: pandas.DataFrame) -> numpy.ndarray:
        """Predicts with the inner model.

        Args:
            features: Rows to score.

        Returns:
            The predicted classes.
        """
        return self.model.predict(features)


class Shifted(Ordered):
    """A planted class-index mutant: the predicted index is off by one."""

    def fit(self, features: pandas.DataFrame, target: pandas.Series) -> Any:
        """Fits a logistic regression on every row.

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
        """Predicts the class after the most probable one.

        Args:
            features: Rows to score.

        Returns:
            The shifted classes.
        """
        index = numpy.argmax(self.model.predict_proba(features), axis=1)
        return self.classes_[(index + 1) % len(self.classes_)]


class TestMetamorphic:
    def verdict(self, problem, detector=None, **changes):
        found = (detector or metamorphic.Metamorphic()).compute(
            problem.inputs(**changes)
        )
        return verdict.Verdict.decode(found)

    def refitted(self, problem, model):
        fitted = model.fit(problem.reference, problem.labels)
        return dataclasses.replace(problem, estimator=fitted, defect="mutant")

    def test_column_order_mutant_fails(self):
        mutant = self.refitted(planted.Planted.binary(), Positional())
        found = self.verdict(mutant)
        assert found.status is verdict.Status.FAIL
        assert found.detail["deciding"] == "columns"
        assert found.ids == ("A5",) and found.cost is verdict.Cost.MID

    def test_row_order_mutant_fails(self):
        mutant = self.refitted(planted.Planted.binary(seed=1), Ordered())
        found = self.verdict(mutant)
        assert found.status is verdict.Status.FAIL
        assert found.detail["deciding"] == "rows"

    def test_class_index_mutant_fails(self):
        mutant = self.refitted(planted.Planted.multiclass(), Shifted())
        found = self.verdict(mutant)
        assert found.status is verdict.Status.FAIL
        assert found.detail["deciding"] == "relabel"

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

    def test_learner_specific_relations_apply(self):
        clean = planted.Planted.binary()
        bayes = self.verdict(self.refitted(clean, naive_bayes.GaussianNB()))
        assert bayes.status is verdict.Status.PASS
        assert "duplicate" in bayes.detail["relations"]
        assert "rescale" not in bayes.detail["relations"]
        model = tree.DecisionTreeClassifier(random_state=0)
        grown = self.verdict(self.refitted(clean, model))
        assert grown.status is verdict.Status.PASS
        assert grown.detail["relations"]["rescale"]["disagree"] == 0
        assert grown.detail["relations"]["duplicate"]["disagree"] == 0

    def test_declared_invariance_adds_the_rescale(self):
        detector = metamorphic.Metamorphic(invariant=True)
        found = self.verdict(planted.Planted.regression(), detector)
        assert "rescale" in found.detail["relations"]

    def test_relations_a_learner_breaks_are_listed_not_applied(self):
        clean = planted.Planted.regression()
        lasso = self.verdict(
            self.refitted(clean, linear_model.Lasso(alpha=0.1))
        )
        assert lasso.status is verdict.Status.PASS
        assert "retarget" in lasso.detail["inapplicable"]
        assert "retarget" not in lasso.detail["relations"]
        kernel = self.verdict(self.refitted(clean, svm.SVR()))
        assert kernel.status is verdict.Status.PASS
        assert "constant" in kernel.detail["inapplicable"]

    def test_raising_refit_is_unassessable_not_pass(self, monkeypatch):
        def broken(self, sample, rng):
            return dataclasses.replace(
                sample, reference=sample.reference.assign(text="x")
            )

        monkeypatch.setattr(metamorphic.Constant, "morph", broken)
        found = self.verdict(planted.Planted.binary())
        assert found.status is verdict.Status.UNASSESSABLE
        assert "constant" in found.reason
        assert found.detail["relations"]["constant"] == {"error": "ValueError"}

    def test_reseeding_moves_a_set_seed(self):
        clean = planted.Planted.binary()
        model = tree.DecisionTreeClassifier(random_state=clean.seed + 1)
        problem = self.refitted(clean, model)
        moved = metamorphic.Metamorphic().reseeded(problem.inputs())
        assert moved.random_state == clean.seed + 2

    def test_no_labels_is_unassessable(self):
        found = self.verdict(planted.Planted.binary(), labels=None)
        assert found.status is verdict.Status.UNASSESSABLE
        assert "no development rows" in found.reason

    def test_unclonable_learner_is_unassessable(self):
        found = self.verdict(planted.Planted.miscalibrated())
        assert found.status is verdict.Status.UNASSESSABLE
        assert "cannot be refitted" in found.reason

    def test_uncovered_task_is_unassessable(self):
        found = self.verdict(planted.Planted.binary(), task=tasks.Task.UPLIFT)
        assert found.status is verdict.Status.UNASSESSABLE

    def test_deadline_truncates_between_refits(self, monkeypatch):
        ticks = itertools.count()
        monkeypatch.setattr(
            diagnostics.Input, "clock", staticmethod(lambda: next(ticks))
        )
        found = self.verdict(planted.Planted.binary(), deadline=1.0)
        assert found.status is verdict.Status.TRUNCATED
        assert found.detail["done"] == 2 < found.detail["planned"]


class TestRelations:
    def sample(self):
        clean = planted.Planted.multiclass()
        return metamorphic.Sample(
            reference=clean.reference,
            labels=clean.labels,
            features=clean.features,
        )

    def test_relabel_is_undone_by_restore(self):
        relation = metamorphic.Relabel()
        sample = self.sample()
        follow = relation.morph(sample, numpy.random.default_rng(0))
        assert (follow.labels != sample.labels).any()
        back = relation.restore(follow.labels.to_numpy())
        assert (back == sample.labels.to_numpy()).all()

    def test_constant_column_name_is_unused(self):
        sample = self.sample()
        sample = dataclasses.replace(
            sample, reference=sample.reference.assign(constant=0.0)
        )
        follow = metamorphic.Constant().morph(sample, None)
        assert "constantx" in follow.reference.columns

    def test_retarget_is_undone_by_restore(self):
        relation = metamorphic.Retarget()
        assert relation.restore(numpy.array([5.0]))[0] == 2.0
