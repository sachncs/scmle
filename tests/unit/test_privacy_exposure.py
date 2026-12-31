"""Tests for G16, the exposure of inserted canaries (`exposure.Exposure`).

A fully grown forest remembers canaries written ten times into its
training rows and must fail; a logistic regression cannot single them out
and must pass. Regression canaries work the same way, and a model that
cannot be refitted is unassessable.
"""

import dataclasses

from sklearn import ensemble
from sklearn import linear_model
from sklearn import svm

from scmle.evaluation.privacy import exposure
from tests import planted


class TestExposure:
    def test_a_memorising_forest_fails(self):
        found = exposure.Exposure().compute(planted.Planted.overfit(0).inputs())
        assert found["status"] == "fail"
        assert found["detail"]["exposure"] > 3.0

    def test_a_logistic_regression_passes(self):
        found = exposure.Exposure().compute(planted.Planted.binary(0).inputs())
        assert found["status"] == "pass"

    def test_a_memorising_regressor_fails(self):
        problem = planted.Planted.regression(0)
        forest = ensemble.RandomForestRegressor(
            n_estimators=30, bootstrap=False, random_state=0
        )
        fitted = forest.fit(problem.reference, problem.labels)
        inputs = dataclasses.replace(problem, estimator=fitted).inputs()
        assert exposure.Exposure().compute(inputs)["status"] == "fail"

    def test_a_linear_regressor_passes(self):
        problem = planted.Planted.regression(0)
        model = linear_model.LinearRegression()
        fitted = model.fit(problem.reference, problem.labels)
        inputs = dataclasses.replace(problem, estimator=fitted).inputs()
        assert exposure.Exposure().compute(inputs)["status"] == "pass"

    def test_without_probabilities_is_unassessable(self):
        problem = planted.Planted.binary(0)
        model = svm.LinearSVC().fit(problem.reference, problem.labels)
        inputs = dataclasses.replace(problem, estimator=model).inputs()
        found = exposure.Exposure().compute(inputs)
        assert found["status"] == "unassessable"

    def test_without_development_rows_is_unassessable(self):
        inputs = planted.Planted.binary(0).inputs(reference=None)
        found = exposure.Exposure().compute(inputs)
        assert found["status"] == "unassessable"
