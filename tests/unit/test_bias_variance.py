"""Bootstrap bias and variance of known model families."""

import numpy
import pandas
import pytest
from sklearn import dummy
from sklearn import linear_model
from sklearn import tree

from scmle.evaluation import bias_variance


class TestBiasVariance:
    """The bias variance tests."""

    @staticmethod
    def curve(rows=400, seed=0, noise=0.3):
        rng = numpy.random.default_rng(seed)
        x = rng.uniform(-3, 3, rows)
        return pandas.DataFrame({"x": x}), pandas.Series(
            numpy.sin(2 * x) + rng.normal(0, noise, rows)
        )

    def test_a_straight_line_on_a_curve_is_bias_dominated(self):
        features, target = self.curve()

        found = bias_variance.Refits(
            build=linear_model.LinearRegression,
            features=features,
            target=target,
            classification=False,
            replicates=25,
        ).decompose()

        assert found.verdict == "bias-dominated"
        assert found.bias > 5 * found.variance
        assert found.noise == pytest.approx(0.09, abs=0.08)  # Noise is 0.3**2.

    def test_deeper_trees_have_more_variance(self):
        features, target = self.curve(noise=1.0)

        shallow = bias_variance.Refits(
            build=lambda: tree.DecisionTreeRegressor(max_depth=3),
            features=features,
            target=target,
            classification=False,
            replicates=25,
        ).decompose()
        deep = bias_variance.Refits(
            build=tree.DecisionTreeRegressor,
            features=features,
            target=target,
            classification=False,
            replicates=25,
        ).decompose()

        assert deep.variance > 2 * shallow.variance
        assert deep.noise == pytest.approx(1.0, abs=0.35)

    def test_the_parts_roughly_add_up_to_the_error_of_single_fits(self):
        features, target = self.curve(noise=0.6)

        found = bias_variance.Refits(
            build=lambda: tree.DecisionTreeRegressor(max_depth=4),
            features=features,
            target=target,
            classification=False,
            replicates=30,
        ).decompose()

        assert found.total == pytest.approx(
            found.confounded + found.variance, rel=0.15
        )

    def test_classification_uses_zero_one_error(self):
        rng = numpy.random.default_rng(1)
        features = pandas.DataFrame({"x": rng.normal(size=300)})
        target = pandas.Series(
            (features.x + rng.normal(0, 0.8, 300) > 0).astype(int)
        )

        stump = bias_variance.Refits(
            build=lambda: tree.DecisionTreeClassifier(max_depth=1),
            features=features,
            target=target,
            classification=True,
            replicates=20,
        ).decompose()
        prior = bias_variance.Refits(
            build=lambda: dummy.DummyClassifier(strategy="prior"),
            features=features,
            target=target,
            classification=True,
            replicates=20,
        ).decompose()

        assert stump.kind == "zero_one" and stump.bias < prior.bias
        assert 0.0 <= stump.variance <= 0.5

    def test_stopping_early_returns_nothing(self):
        features, target = self.curve()

        assert (
            bias_variance.Refits(
                build=linear_model.LinearRegression,
                features=features,
                target=target,
                classification=False,
                replicates=10,
                stop=lambda: True,
            ).decompose()
            is None
        )
