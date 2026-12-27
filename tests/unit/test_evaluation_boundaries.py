"""Boundaries of the Holm step-down, the opportunity quorum and query size.

Each test pins the exact edge a comparison or an index sits on, so that a
step-down threshold off by one, `>=` turned into `>`, or a minimum moved by
one fails a fast unit test.
"""

import numpy
import pandas
import pytest

from scmle.evaluation import coverage
from scmle.evaluation import mitigation
from scmle.evaluation import ranking


class TestHolm:
    def test_the_thresholds_are_alpha_over_the_hypotheses_left(self):
        # Sorted p-values meet alpha / 3, alpha / 2 and alpha / 1 exactly.
        found = coverage.Holm(pvalues=[0.05, 0.025, 0.05 / 3]).rejected(0.05)

        assert found == [True, True, True]

    def test_one_more_hypothesis_in_the_divisor_rejects_less(self):
        # 0.02 passes alpha / 2 but would fail alpha / 3.
        found = coverage.Holm(pvalues=[0.01, 0.02, 0.04]).rejected(0.05)

        assert found == [True, True, True]

    def test_the_first_threshold_divides_by_every_hypothesis(self):
        # 0.02 fails alpha / 3 = 0.0167 but would pass alpha / 2.
        found = coverage.Holm(pvalues=[0.02, 0.5, 0.6]).rejected(0.05)

        assert found == [False, False, False]

    def test_the_step_down_stops_at_the_first_retained_hypothesis(self):
        # The second 0.03 would pass alpha / 1 had the first not stopped it.
        found = coverage.Holm(pvalues=[0.03, 0.03, 0.001]).rejected(0.05)

        assert found == [False, False, True]


class TestOpportunity:
    @pytest.mark.parametrize(
        ("positives", "expected"),
        [
            (mitigation.MIN_POSITIVES - 1, False),
            (mitigation.MIN_POSITIVES, True),
        ],
    )
    def test_a_group_needs_min_positives(self, positives, expected):
        rows = 3 * mitigation.MIN_POSITIVES
        actual = numpy.arange(rows) < positives
        groups = pandas.Series(["a"] * rows)
        rate = mitigation.Rate.of("equal_opportunity", groups, actual)

        assert rate.enough(numpy.ones(rows, dtype=bool)) is expected


class TestRanked:
    def test_a_query_of_min_documents_is_scored_and_one_fewer_is_not(self):
        size = ranking.MIN_DOCUMENTS
        relevance = numpy.array([1.0] * size + [1.0] * (size - 1))
        labels = numpy.array(["full"] * size + ["short"] * (size - 1))
        queries = ranking.Queries(
            relevance=relevance,
            scores=numpy.arange(len(relevance), dtype=float),
            labels=labels,
        )

        found = queries.ranked()

        assert len(found) == 1
        assert len(found[0]) == size

    def test_a_query_without_a_relevant_document_is_not_scored(self):
        queries = ranking.Queries(
            relevance=numpy.zeros(ranking.MIN_DOCUMENTS + 1),
            scores=numpy.zeros(ranking.MIN_DOCUMENTS + 1),
            labels=numpy.zeros(ranking.MIN_DOCUMENTS + 1),
        )

        assert queries.ranked() == []
