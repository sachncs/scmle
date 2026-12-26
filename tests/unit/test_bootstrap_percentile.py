"""The small-sample factor of a percentile interval of K units (claim C3).

A percentile interval of a mean of K resampled units spreads as the
plug-in standard deviation and reads it against z, so it is widened by
`sqrt(K / (K - 1)) t_(K-1) / z`; a bootstrap-t interval is left alone.
"""

import math

import numpy
import pytest
from scipy import stats

from scmle.evaluation import bootstrap


class TestCorrect:
    """`Uncertainty.correct` and when `Uncertainty.finish` applies it."""

    def test_fifteen_units_widen_to_the_t_interval(self):
        found = bootstrap.Uncertainty().correct([0.4, 0.7], 0.5, 15, "ndcg")

        scale = (
            math.sqrt(15 / 14) * stats.t.ppf(0.975, 14) / stats.norm.ppf(0.975)
        )
        assert found == pytest.approx([0.5 - 0.1 * scale, 0.5 + 0.2 * scale])

    def test_the_widened_interval_stays_in_the_metric_range(self):
        found = bootstrap.Uncertainty().correct([0.9, 1.0], 0.95, 5, "ndcg")

        assert found[1] == 1.0

    def test_one_unit_is_left_alone(self):
        assert bootstrap.Uncertainty().correct([0.4, 0.7], 0.5, 1, "ndcg") == [
            0.4,
            0.7,
        ]

    def test_finish_widens_only_the_percentile_interval(self):
        rng = numpy.random.default_rng(0)
        scores = list(0.5 + 0.05 * rng.standard_normal(400))
        ratios = list(rng.standard_normal(400))
        uncertainty = bootstrap.Uncertainty()

        plain = uncertainty.finish(
            (scores, [], 400), None, 0.5, (15, 15, None), "ndcg"
        )
        pivoted = uncertainty.finish(
            (scores, ratios, 400), (0.5, 0.05), 0.5, (15, 15, None), "ndcg"
        )

        percentile = uncertainty.bound(scores, [], None, "ndcg")
        assert plain == pytest.approx(
            uncertainty.correct(percentile, 0.5, 15, "ndcg")
        )
        assert pivoted == pytest.approx(
            uncertainty.bound(scores, ratios, (0.5, 0.05), "ndcg")
        )
