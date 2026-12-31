"""Properties of the decision budget: exact levels, never overspent."""

from fractions import Fraction

from hypothesis import given
from hypothesis import HealthCheck
from hypothesis import settings
from hypothesis import strategies
import pytest

import scmle.assurance.ledger.budget

SETTINGS = settings(
    max_examples=60,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
)
alphas = strategies.fractions(
    min_value=Fraction(1, 1000), max_value=Fraction(1, 2), max_denominator=1000
)
horizons = strategies.one_of(
    strategies.none(), strategies.integers(min_value=1, max_value=40)
)


class TestDecisionBudgetProperties:
    """The decision budget properties tests."""

    @SETTINGS
    @given(alphas, horizons, strategies.integers(min_value=0, max_value=60))
    def test_assigned_levels_never_exceed_the_promotion_level(
        self, alpha, horizon, count
    ):
        budget = scmle.assurance.ledger.budget.Decision(
            promotion=alpha, rollback=Fraction(1, 100), horizon=horizon
        )
        for index in range(count):
            try:
                budget, level = budget.enroll(f"e{index}")
            except scmle.assurance.ledger.budget.ExhaustedError:
                break
            assert level > 0
            assert budget.spent <= alpha
            assert budget.spent + budget.remaining == alpha

    @SETTINGS
    @given(alphas, strategies.integers(min_value=1, max_value=50))
    def test_the_open_ended_discount_sums_to_a_closed_form(self, alpha, count):
        budget = scmle.assurance.ledger.budget.Decision(
            promotion=alpha, rollback=Fraction(1, 100)
        )
        for index in range(count):
            budget, ignored = budget.enroll(f"e{index}")
        assert budget.spent == alpha * Fraction(count, count + 1)

    @SETTINGS
    @given(alphas, strategies.integers(min_value=1, max_value=30))
    def test_a_round_trip_keeps_every_level_bit_for_bit(self, alpha, count):
        budget = scmle.assurance.ledger.budget.Decision(
            promotion=alpha, rollback=Fraction(1, 100), horizon=30
        )
        for index in range(count):
            budget, ignored = budget.enroll(f"e{index}")
        budget, ignored = budget.watch("champion")
        assert (
            scmle.assurance.ledger.budget.Decision.decode(budget.encode())
            == budget
        )

    def test_a_horizon_budget_is_exhausted_after_horizon_experiments(self):
        budget = scmle.assurance.ledger.budget.Decision(
            promotion=Fraction(1, 50), rollback=Fraction(1, 100), horizon=3
        )
        for index in range(3):
            budget, ignored = budget.enroll(f"e{index}")
        assert budget.spent == Fraction(1, 50)
        with pytest.raises(scmle.assurance.ledger.budget.ExhaustedError):
            budget.enroll("e3")
