"""Ordinal estimator and metrics."""

import numpy
import pandas
import pytest
from sklearn import linear_model

from scmle.evaluation import ordinal
from scmle.models.ordinal import estimators


class TestOrdinal:
    """The ordinal tests."""

    @staticmethod
    def ladder(rows=900, seed=0, levels=4):
        rng = numpy.random.default_rng(seed)
        features = pandas.DataFrame(
            {"a": rng.normal(size=rows), "b": rng.normal(size=rows)}
        )
        latent = features.a * 1.5 - features.b + rng.logistic(size=rows)
        cuts = numpy.quantile(latent, numpy.linspace(0, 1, levels + 1)[1:-1])
        return features, numpy.searchsorted(cuts, latent)

    def test_probabilities_follow_the_level_order_and_sum_to_one(self):
        features, ranks = self.ladder()
        model = estimators.Threshold(linear_model.Ridge(), levels=4).fit(
            features, ranks
        )

        probabilities = model.predict_proba(features)

        assert probabilities.shape == (len(features), 4)
        numpy.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
        low_row = features.a.idxmin()
        high_row = features.a.idxmax()
        assert (
            probabilities[low_row].argmax() <= probabilities[high_row].argmax()
        )

    def test_predictions_are_valid_ranks_and_beat_a_constant_guess(self):
        features, ranks = self.ladder()
        model = estimators.Threshold(linear_model.Ridge(), levels=4).fit(
            features[:600], ranks[:600]
        )

        guess = model.predict(features[600:])

        assert set(numpy.unique(guess)) <= {0, 1, 2, 3}
        constant = numpy.full_like(guess, numpy.median(ranks[:600]))
        assert ordinal.Distance.measure(
            ranks[600:], guess
        ) < ordinal.Distance.measure(ranks[600:], constant)

    def test_a_missing_top_level_still_gives_a_full_probability_row(self):
        features, ranks = self.ladder()
        keep = ranks < 3

        model = estimators.Threshold(linear_model.Ridge(), levels=4).fit(
            features[keep], ranks[keep]
        )

        assert model.predict_proba(features.head(5)).shape == (5, 4)

    def test_quadratic_kappa_punishes_far_misses_more_than_near_ones(self):
        truth = numpy.array([0, 1, 2, 3, 0, 1, 2, 3])
        near = numpy.array([1, 1, 2, 3, 0, 1, 2, 2])
        far = numpy.array([3, 1, 2, 0, 0, 1, 2, 3])

        assert ordinal.Kappa.measure(truth, near) > (
            ordinal.Kappa.measure(truth, far)
        )
        assert ordinal.Kappa.measure(truth, truth) == pytest.approx(1.0)

    def test_mean_absolute_class_error_counts_levels(self):
        assert ordinal.Distance.measure(
            numpy.array([0, 2, 3]), numpy.array([1, 2, 1])
        ) == pytest.approx(1.0)
