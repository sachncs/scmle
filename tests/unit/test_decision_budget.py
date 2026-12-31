"""DecisionBudget: validation, assignment, rollback monitors, round trip."""

from fractions import Fraction

import pytest

import scmle.assurance.ledger.budget


class TestDecisionBudget:
    """The decision budget tests."""

    @staticmethod
    def fresh(**overrides):
        values = {
            "promotion": Fraction(1, 50),
            "rollback": Fraction(1, 100),
        }
        values.update(overrides)
        return scmle.assurance.ledger.budget.Decision(**values)

    def test_the_default_levels_follow_the_discount_exactly(self):
        budget = self.fresh()
        budget, first = budget.enroll("a")
        budget, second = budget.enroll("b")
        assert first == Fraction(1, 100)
        assert second == Fraction(1, 300)
        assert budget.spent == Fraction(4, 300)
        assert budget.remaining == Fraction(1, 50) - Fraction(4, 300)

    def test_an_explicit_level_may_not_overspend(self):
        budget = self.fresh()
        budget, level = budget.enroll("a", Fraction(1, 100))
        assert level == Fraction(1, 100)
        with pytest.raises(scmle.assurance.ledger.budget.ExhaustedError):
            budget.enroll("b", Fraction(1, 99))
        budget, ignored = budget.enroll("b", Fraction(1, 100))
        assert budget.remaining == 0

    def test_an_experiment_id_is_used_once_and_a_level_is_positive(self):
        budget, ignored = self.fresh().enroll("a")
        with pytest.raises(ValueError, match="already has a level"):
            budget.enroll("a")
        with pytest.raises(ValueError, match="positive"):
            budget.enroll("b", 0)
        with pytest.raises(ValueError):
            budget.enroll(" ")

    def test_the_original_budget_is_not_modified(self):
        budget = self.fresh()
        budget.enroll("a")
        assert budget.assigned == ()

    def test_the_rollback_level_is_per_champion_and_leaves_promotion_alone(
        self,
    ):
        budget = self.fresh()
        budget, level = budget.watch("v2")
        budget, again = budget.watch("v3")
        assert level == again == Fraction(1, 100)
        assert budget.remaining == Fraction(1, 50)
        with pytest.raises(ValueError, match="already monitored"):
            budget.watch("v2")

    @pytest.mark.parametrize(
        "overrides",
        [
            {"promotion": Fraction(0)},
            {"promotion": Fraction(1)},
            {"rollback": Fraction(3, 2)},
            {"assigned": (("a", Fraction(1, 2)),)},
            {"assigned": (("a", Fraction(1, 100)), ("a", Fraction(1, 100)))},
            {"assigned": (("a", Fraction(-1, 100)),)},
            {"monitored": ("v", "v")},
            {"horizon": 0},
        ],
    )
    def test_invalid_budgets_are_refused(self, overrides):
        with pytest.raises(ValueError):
            self.fresh(**overrides)

    def test_floats_are_read_as_written_and_records_reject_extras(self):
        budget = scmle.assurance.ledger.budget.Decision.create(0.02, 0.01)
        assert budget.promotion == Fraction(1, 50)
        record = budget.encode()
        assert scmle.assurance.ledger.budget.Decision.decode(record) == budget
        with pytest.raises(ValueError, match="unexpected"):
            scmle.assurance.ledger.budget.Decision.decode(
                {**record, "extra": 1}
            )

    def test_discount_weights(self):
        assert scmle.assurance.ledger.budget.Decision.gammas(
            1, None
        ) == Fraction(1, 2)
        assert scmle.assurance.ledger.budget.Decision.gammas(3, 4) == Fraction(
            1, 4
        )
        assert scmle.assurance.ledger.budget.Decision.gammas(5, 4) == 0
        with pytest.raises(ValueError):
            scmle.assurance.ledger.budget.Decision.gammas(0, None)
