"""Integrated Brier score and dynamic AUC against hand computations."""

import numpy
import pytest

from scmle.evaluation import survival


class TestSurvivalMetrics:
    """The survival metrics tests."""

    def test_the_brier_score_matches_a_hand_computation_without_censoring(self):
        duration = numpy.array([1.0, 2.0, 3.0])
        event = numpy.ones(3)
        times = numpy.array([1.5, 2.5])
        # Row 0 failed by both times, row 1 by 2.5, row 2 survived both.
        predicted = numpy.array([[0.2, 0.1], [0.9, 0.3], [0.8, 0.6]])

        scores = survival.Censored(duration=duration, event=event).scores(
            predicted, times
        )

        first = (0.2**2 + (1 - 0.9) ** 2 + (1 - 0.8) ** 2) / 3
        second = (0.1**2 + 0.3**2 + (1 - 0.6) ** 2) / 3
        assert scores == pytest.approx([first, second])

    def test_integrating_two_points_is_their_mean(self):
        duration = numpy.array([1.0, 2.0, 3.0])
        event = numpy.ones(3)
        times = numpy.array([1.5, 2.5])
        predicted = numpy.array([[0.2, 0.1], [0.9, 0.3], [0.8, 0.6]])

        value = survival.Censored(duration=duration, event=event).brier(
            predicted, times
        )

        scores = survival.Censored(duration=duration, event=event).scores(
            predicted, times
        )
        assert value == pytest.approx(scores.mean())

    def test_dynamic_auc_is_one_for_a_perfect_ordering_and_half_for_ties(self):
        duration = numpy.array([1.0, 2.0, 3.0, 4.0])
        event = numpy.ones(4)
        times = numpy.array([2.5])

        censored = survival.Censored(duration=duration, event=event)
        assert censored.auc(-duration, times) == 1.0
        assert censored.auc(numpy.zeros(4), times) == 0.5

    def test_a_better_model_has_a_lower_integrated_brier_score(self):
        rng = numpy.random.default_rng(0)
        rate = numpy.exp(rng.normal(size=600))
        happens = rng.exponential(1 / rate)
        stops = rng.exponential(2.0, 600)
        duration, event = (
            numpy.minimum(happens, stops),
            (happens <= stops).astype(int),
        )
        censored = survival.Censored(duration=duration, event=event)
        times = censored.horizons()

        informed = numpy.exp(-numpy.outer(rate, times))
        ignorant = numpy.tile(numpy.exp(-numpy.mean(rate) * times), (600, 1))

        assert censored.brier(informed, times) < censored.brier(ignorant, times)

    def test_heavy_censoring_does_not_break_the_weights(self):
        duration = numpy.array([1.0, 2.0, 3.0, 4.0, 5.0])
        event = numpy.array([1, 0, 0, 0, 0])

        censored = survival.Censored(duration=duration, event=event)
        probability = censored.survivor(censored.censor(), duration)

        assert (probability >= survival.MIN_CENSORING_PROBABILITY).all()
        assert (probability <= 1.0).all()
