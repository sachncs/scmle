"""Tests for the learning curve."""

import numpy
import pandas
from sklearn import dummy
from sklearn import linear_model
from sklearn import metrics

from scmle.evaluation import learning_curve

SCORER = metrics.get_scorer("r2")


class TestLearningCurve:
    """The learning curve tests."""

    @staticmethod
    def problem(rows, noise, seed=0):
        rng = numpy.random.default_rng(seed)
        features = pandas.DataFrame(rng.normal(size=(rows, 6)))
        weights = numpy.array([1.0, -2.0, 0.5, 0.0, 3.0, 1.5])
        target = pandas.Series(
            features.to_numpy() @ weights + rng.normal(0, noise, rows)
        )
        return features, target

    @staticmethod
    def run(rows, noise, estimator=None):
        features, target = TestLearningCurve.problem(rows, noise)
        split = int(rows * 0.8)
        return learning_curve.Curve.compute(
            estimator or linear_model.LinearRegression(),
            features,
            target,
            range(split),
            range(split, rows),
            SCORER,
            True,
        )

    def test_a_model_that_needs_more_data_keeps_climbing(self):
        curve = self.run(
            250,
            noise=3.0,
            estimator=linear_model.Ridge(alpha=1e-6),
        )

        assert curve.sizes[-1] > curve.sizes[0]
        assert curve.scores[-1] > curve.scores[0]

    def test_a_simple_problem_plateaus_early(self):
        curve = self.run(2000, noise=0.1)

        assert curve.verdict == "plateau"
        assert curve.scores[-1] > 0.99

    def test_a_constant_model_is_unclear_not_hopeful(self):
        curve = self.run(800, noise=1.0, estimator=dummy.DummyRegressor())

        assert curve.verdict in {"unclear", "plateau"}

    def test_judging_curves_directly(self):
        assert learning_curve.Curve.judge([0.5, 0.6, 0.7, 0.8, 0.9])[0] == (
            "more data likely helps"
        )
        assert (
            learning_curve.Curve.judge([0.5, 0.8, 0.88, 0.89, 0.89])[0]
            == "plateau"
        )
        assert (
            learning_curve.Curve.judge([0.8, 0.79, 0.78, 0.77, 0.76])[0]
            == "unclear"
        )

    def test_too_few_rows_or_a_stop_request_gives_no_curve(self):
        features, target = self.problem(60, 1.0)

        assert (
            learning_curve.Curve.compute(
                linear_model.LinearRegression(),
                features,
                target,
                range(40),
                range(40, 60),
                SCORER,
                True,
            )
            is None
        )
        features, target = self.problem(400, 1.0)
        assert (
            learning_curve.Curve.compute(
                linear_model.LinearRegression(),
                features,
                target,
                range(300),
                range(300, 400),
                SCORER,
                True,
                stop=lambda: True,
            )
            is None
        )

    def test_error_metrics_are_reported_in_natural_orientation(self):
        features, target = self.problem(600, 1.0)
        scorer = metrics.get_scorer("neg_root_mean_squared_error")

        curve = learning_curve.Curve.compute(
            linear_model.LinearRegression(),
            features,
            target,
            range(450),
            range(450, 600),
            scorer,
            False,
        )

        assert all(score > 0 for score in curve.scores)

    def test_slices_holding_a_single_class_are_skipped_not_fatal(self):
        rows = 300
        features = pandas.DataFrame(
            numpy.random.default_rng(0).normal(size=(rows, 3)),
            columns=list("abc"),
        )
        target = pandas.Series([0] * 120 + [1] * 120 + [2] * 60)
        curve = learning_curve.Curve.compute(
            linear_model.LogisticRegression(),
            features,
            target,
            range(240),
            range(240, rows),
            metrics.get_scorer("accuracy"),
            True,
        )

        assert curve is not None
        assert (
            min(curve.sizes) > 48
        )  # the first, single-class slice was skipped
