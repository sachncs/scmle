"""Per-row weights reach the model and count by their size."""

import numpy
import pandas
from sklearn import compose
from sklearn import linear_model
from sklearn import pipeline
from sklearn import preprocessing

from scmle.preparation import weighting


class NoWeights(linear_model.LinearRegression):
    """Model whose `fit` has no `sample_weight` parameter."""

    def fit(self, features, target):
        return super().fit(features, target)


class TestWeighting:
    """The weighting tests."""

    @staticmethod
    def frame_with_conflict(rows=400):
        """Two halves with opposite labels for the same feature value."""
        rng = numpy.random.default_rng(0)
        x = rng.normal(size=rows)
        first = numpy.arange(rows) < rows // 2
        return pandas.DataFrame(
            {"x": x, "w": numpy.where(first, 1.0, 0.0)}
        ), numpy.where(first, 1.0 * x, -1.0 * x)

    @staticmethod
    def scaler():
        return compose.ColumnTransformer(
            [("x", preprocessing.StandardScaler(), ["x"])], remainder="drop"
        )

    @staticmethod
    def regression_pipeline():
        return pipeline.Pipeline(
            [
                ("scale", TestWeighting.scaler()),
                ("model", linear_model.LinearRegression()),
            ]
        )

    def test_zero_weight_rows_do_not_influence_a_model_that_takes_weights(self):
        features, target = self.frame_with_conflict()
        model = weighting.Reweighter.of(self.regression_pipeline(), "w", 0).fit(
            features, target
        )

        assert model.weightable(model.estimator_)
        slope = model.estimator_.named_steps["model"].coef_[0]
        assert slope > 0

    def test_models_without_weight_support_are_fitted_on_a_weighted_draw(self):
        features, target = self.frame_with_conflict()
        plain = pipeline.Pipeline(
            [("scale", self.scaler()), ("model", NoWeights())]
        )
        model = weighting.Reweighter.of(plain, "w", 0).fit(features, target)

        assert not model.weightable(model.estimator_)
        assert model.estimator_.named_steps["model"].coef_[0] > 0

    def test_prediction_does_not_need_the_weight_column(self):
        features, target = self.frame_with_conflict()
        model = weighting.Reweighter.of(self.regression_pipeline(), "w", 0).fit(
            features, target
        )

        assert len(model.predict(features.drop(columns=["w"]))) == len(features)
