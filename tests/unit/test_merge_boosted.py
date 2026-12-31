"""The planner prices a small, short boosted classifier as its committee."""

import pytest

from scmle.models.sklearn import classical
from scmle.pipeline import rules
from scmle.runtime import budget


class TestMergeBoosted:
    """The merge boosted tests."""

    def test_the_boosted_cost_scales_with_the_fits_per_model(self):
        single = budget.Shape(rows=1000, columns=10, classes=2).boosted()
        assert budget.Shape(rows=1000, columns=10, classes=2).boosted(
            3
        ) == pytest.approx(3 * single)

    def test_a_small_classification_table_fits_a_committee(self):
        assert rules.Situation.committee(1000, 10, 2) == classical.MEMBERS

    def test_a_regression_table_fits_one_model(self):
        assert rules.Situation.committee(1000, 10, 0) == 1

    def test_folds_above_the_committee_rows_fit_one_model(self):
        # Each fold's fit sees (FOLDS - 1) / FOLDS of the rows; the committee
        # forms only when those labels are at most `COMMITTEE_ROWS`.
        largest = classical.COMMITTEE_ROWS * budget.FOLDS // (budget.FOLDS - 1)
        assert rules.Situation.committee(largest, 1, 2) == classical.MEMBERS
        assert rules.Situation.committee(largest + budget.FOLDS, 1, 2) == 1
