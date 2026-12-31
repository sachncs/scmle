"""Error budget: validation, immutability, splitting and serialization."""

from fractions import Fraction
import json

import pytest

import scmle.assurance.ledger.budget


class TestErrorBudget:
    """The error budget tests."""

    @staticmethod
    def make_budget(**overrides):
        values = {"alpha": 0.05, "wealth": 0.1}
        values.update(overrides)
        return scmle.assurance.ledger.budget.Alpha.create(**values)

    def test_create_reads_decimals_exactly_as_written(self):
        budget = self.make_budget()
        assert budget.confirmation.alpha == Fraction(1, 20)
        assert budget.exploration.wealth == Fraction(1, 10)
        assert budget.exploration.initial == Fraction(1, 10)
        assert (
            budget.permutations
            == scmle.assurance.ledger.budget.MIN_PERMUTATIONS
        )

    @pytest.mark.parametrize("alpha", [0.0, 1.0, -0.1, float("nan"), True])
    def test_alpha_confirm_must_lie_strictly_inside_the_unit_interval(
        self, alpha
    ):
        with pytest.raises(ValueError, match="alpha_confirm"):
            self.make_budget(alpha=alpha)

    @pytest.mark.parametrize("wealth", [-0.1, 1.5, float("inf")])
    def test_wealth_must_lie_in_the_unit_interval(self, wealth):
        with pytest.raises(ValueError, match="wealth"):
            self.make_budget(wealth=wealth)

    def test_zero_wealth_means_no_exploration_budget(self):
        budget = self.make_budget(wealth=0.0)
        assert budget.remaining == 0.0

    def test_permutation_count_has_a_floor(self):
        with pytest.raises(ValueError, match="permutations"):
            self.make_budget(
                permutations=scmle.assurance.ledger.budget.MIN_PERMUTATIONS - 1
            )
        assert self.make_budget(permutations=100).permutations == 100

    def test_spending_returns_a_new_budget_and_never_mutates(self):
        budget = self.make_budget()
        spent = budget.spend(0.04)
        assert budget.remaining == pytest.approx(0.1)
        assert spent.remaining == pytest.approx(0.06)
        assert spent.confirmation is budget.confirmation
        with pytest.raises(AttributeError):
            budget.permutations = 5  # type: ignore[misc]

    def test_overspending_is_refused_and_leaves_the_budget_intact(self):
        budget = self.make_budget()
        with pytest.raises(
            scmle.assurance.ledger.budget.ExhaustedError, match="exceeds"
        ):
            budget.spend(0.11)
        assert budget.remaining == pytest.approx(0.1)

    def test_spending_everything_is_allowed_and_leaves_exactly_zero(self):
        spent = self.make_budget().spend(0.1)
        assert spent.exploration.wealth == 0

    @pytest.mark.parametrize("amount", [-0.01, float("nan"), True])
    def test_spend_rejects_invalid_amounts(self, amount):
        with pytest.raises(ValueError, match="amount"):
            self.make_budget().spend(amount)

    def test_exploration_and_confirmation_budgets_are_separate_types(self):
        budget = self.make_budget()
        assert not isinstance(budget.exploration, type(budget.confirmation))
        assert not isinstance(budget.confirmation, type(budget.exploration))
        assert not hasattr(budget, "total")
        assert not hasattr(budget.exploration, "__add__")
        assert not hasattr(budget.confirmation, "__add__")

    def test_exploration_budget_rejects_inconsistent_state(self):
        with pytest.raises(ValueError, match="wealth"):
            scmle.assurance.ledger.budget.Exploration(
                initial=Fraction(1, 10), wealth=Fraction(1, 5)
            )
        with pytest.raises(ValueError, match="initial"):
            scmle.assurance.ledger.budget.Exploration(
                initial=Fraction(3, 2), wealth=Fraction(1, 2)
            )

    def test_split_budget_shares_sum_exactly_to_the_totals(self):
        budget = self.make_budget().spend(0.03)
        parts = budget.apportion({"x": 1, "y": 2, "z": 0.5})
        assert set(parts) == {"x", "y", "z"}
        assert sum(p.confirmation.alpha for p in parts.values()) == (
            budget.confirmation.alpha
        )
        assert sum(p.exploration.wealth for p in parts.values()) == (
            budget.exploration.wealth
        )
        assert sum(p.exploration.initial for p in parts.values()) == (
            budget.exploration.initial
        )
        assert all(
            p.permutations == budget.permutations for p in parts.values()
        )

    @pytest.mark.parametrize(
        "weights", [{}, {"x": 0}, {"x": -1}, {"x": float("nan")}, {" ": 1}]
    )
    def test_split_budget_rejects_bad_weights(self, weights):
        with pytest.raises(ValueError):
            self.make_budget().apportion(weights)

    def test_confirmation_alpha_for_each_rule(self):
        budget = self.make_budget()
        assert budget.allot(
            10, scmle.assurance.ledger.budget.Correction.BONFERRONI
        ) == (pytest.approx(0.005))
        assert budget.allot(
            10, scmle.assurance.ledger.budget.Correction.HOLM
        ) == (pytest.approx(0.005))
        assert budget.allot(
            10, scmle.assurance.ledger.budget.Correction.BH
        ) == (pytest.approx(0.005))
        harmonic = sum(1 / k for k in range(1, 11))
        assert budget.allot(
            10, scmle.assurance.ledger.budget.Correction.BY
        ) == (pytest.approx(0.05 / (10 * harmonic)))

    def test_confirmation_alpha_with_no_survivors_is_the_full_alpha(self):
        assert self.make_budget().allot(
            0, scmle.assurance.ledger.budget.Correction.BH
        ) == pytest.approx(0.05)

    def test_confirmation_alpha_rejects_negative_counts(self):
        with pytest.raises(ValueError, match="n_survivors"):
            self.make_budget().allot(
                -1, scmle.assurance.ledger.budget.Correction.BH
            )

    def test_detector_tolerances_validate_and_round_trip(self):
        tolerance = scmle.assurance.ledger.budget.Tolerance(
            detector="label_noise", alarms=0.05, recall=0.8
        )
        budget = self.make_budget(tolerances=(tolerance,))
        assert budget.tolerances == (tolerance,)
        with pytest.raises(ValueError, match="alarms"):
            scmle.assurance.ledger.budget.Tolerance(
                detector="x", alarms=1.5, recall=0.8
            )
        with pytest.raises(ValueError, match="duplicate"):
            self.make_budget(tolerances=(tolerance, tolerance))

    def test_json_round_trip_is_exact(self):
        budget = self.make_budget(
            tolerances=(
                scmle.assurance.ledger.budget.Tolerance(
                    detector="d", alarms=0.05, recall=0.8
                ),
            ),
            permutations=50,
        ).spend(0.0123)
        record = json.loads(json.dumps(budget.encode()))
        assert scmle.assurance.ledger.budget.Alpha.decode(record) == budget

    def test_loading_rejects_unknown_fields_and_bad_fractions(self):
        record = self.make_budget().encode()
        with pytest.raises(ValueError, match="unexpected"):
            scmle.assurance.ledger.budget.Alpha.decode({**record, "extra": 1})
        record["confirmation"]["alpha_confirm"] = "not-a-fraction"
        with pytest.raises(ValueError, match="alpha_confirm"):
            scmle.assurance.ledger.budget.Alpha.decode(record)
