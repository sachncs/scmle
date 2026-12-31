"""Properties the error-budget algebra must keep for every input."""

from fractions import Fraction
import itertools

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
wealths = strategies.fractions(min_value=0, max_value=1, max_denominator=1000)
amounts = strategies.fractions(min_value=0, max_value=1, max_denominator=1000)
rules = strategies.sampled_from(list(scmle.assurance.ledger.budget.Correction))


class TestErrorBudgetProperties:
    """The error budget properties tests."""

    @staticmethod
    def budget_from(alpha, wealth):
        return scmle.assurance.ledger.budget.Alpha(
            confirmation=scmle.assurance.ledger.budget.Confirmation(
                alpha=alpha
            ),
            exploration=scmle.assurance.ledger.budget.Exploration(
                initial=wealth, wealth=wealth
            ),
            permutations=scmle.assurance.ledger.budget.MIN_PERMUTATIONS,
            tolerances=(),
        )

    @SETTINGS
    @given(alphas, wealths, strategies.lists(amounts, max_size=12))
    def test_wealth_never_goes_negative_and_spending_is_conserved(
        self, alpha, wealth, attempts
    ):
        budget = self.budget_from(alpha, wealth)
        accepted = Fraction(0)
        for amount in attempts:
            try:
                budget = budget.spend(amount)
            except scmle.assurance.ledger.budget.ExhaustedError:
                assert amount > budget.exploration.wealth
                continue
            accepted += amount
            assert budget.exploration.wealth >= 0
        assert budget.exploration.wealth + accepted == wealth
        assert budget.exploration.wealth <= budget.exploration.initial

    @SETTINGS
    @given(alphas, strategies.lists(amounts, min_size=1, max_size=5))
    def test_spend_is_order_independent(self, alpha, parts):
        total = sum(parts, Fraction(0))
        if total > 1:
            return
        results = set()
        for order in itertools.permutations(parts):
            budget = self.budget_from(alpha, Fraction(1))
            for amount in order:
                budget = budget.spend(amount)
            results.add(budget)
        assert len(results) == 1

    @SETTINGS
    @given(alphas, wealths, amounts)
    def test_exploration_spending_never_touches_the_confirmation_budget(
        self, alpha, wealth, amount
    ):
        budget = self.budget_from(alpha, wealth)
        before = [
            budget.allot(n, r)
            for n in (1, 5)
            for r in scmle.assurance.ledger.budget.Correction
        ]
        if amount <= wealth:
            budget = budget.spend(amount)
        after = [
            budget.allot(n, r)
            for n in (1, 5)
            for r in scmle.assurance.ledger.budget.Correction
        ]
        assert before == after
        assert budget.confirmation.alpha == alpha

    @SETTINGS
    @given(
        alphas,
        wealths,
        strategies.dictionaries(
            strategies.text(alphabet="abcdefgh", min_size=1, max_size=3),
            strategies.fractions(
                min_value=Fraction(1, 100), max_value=10, max_denominator=100
            ),
            min_size=1,
            max_size=6,
        ),
    )
    def test_split_shares_sum_exactly_and_stay_valid(
        self, alpha, wealth, weights
    ):
        budget = self.budget_from(alpha, wealth)
        parts = budget.apportion(weights)
        assert sum(p.confirmation.alpha for p in parts.values()) == alpha
        assert sum(p.exploration.initial for p in parts.values()) == wealth
        assert all(
            p.exploration.wealth <= p.exploration.initial
            for p in parts.values()
        )

    @SETTINGS
    @given(alphas, strategies.integers(min_value=1, max_value=500), rules)
    def test_confirmation_alpha_is_bounded_and_decreasing_in_n(
        self, alpha, n, rule
    ):
        budget = self.budget_from(alpha, Fraction(1, 10))
        here = budget.allot(n, rule)
        more = budget.allot(n + 1, rule)
        assert 0 < more <= here <= float(alpha)

    @SETTINGS
    @given(alphas, strategies.integers(min_value=1, max_value=500))
    def test_bonferroni_levels_add_back_to_alpha(self, alpha, n):
        budget = self.budget_from(alpha, Fraction(1, 10))
        level = budget.allot(
            n, scmle.assurance.ledger.budget.Correction.BONFERRONI
        )
        assert level * n == pytest.approx(float(alpha), rel=1e-12)

    @SETTINGS
    @given(alphas, strategies.integers(min_value=1, max_value=500))
    def test_benjamini_yekutieli_is_never_looser_than_benjamini_hochberg(
        self, alpha, n
    ):
        budget = self.budget_from(alpha, Fraction(1, 10))
        bh = budget.allot(n, scmle.assurance.ledger.budget.Correction.BH)
        by = budget.allot(n, scmle.assurance.ledger.budget.Correction.BY)
        assert by <= bh

    @SETTINGS
    @given(alphas, wealths, strategies.lists(amounts, max_size=6))
    def test_serialization_round_trips_exactly(self, alpha, wealth, attempts):
        budget = self.budget_from(alpha, wealth)
        for amount in attempts:
            if amount <= budget.exploration.wealth:
                budget = budget.spend(amount)
        assert (
            scmle.assurance.ledger.budget.Alpha.decode(budget.encode())
            == budget
        )
