"""Error budget: exact boundaries, messages, signs and conservation.

Written against the mutmut survivors of `scmle/assurance/ledger/budget.py`; see
`MUTANTS_budget.md` for the one mutant that cannot be killed.
"""

from fractions import Fraction
import itertools
import math
import re

import pytest

import scmle.assurance.ledger.budget


class TestErrorBudgetBoundaries:
    """The error budget boundaries tests."""

    @staticmethod
    def make_budget(**overrides):
        values = {"alpha": 0.05, "wealth": 0.1}
        values.update(overrides)
        return scmle.assurance.ledger.budget.Alpha.create(**values)

    @staticmethod
    def message(text):
        return f"^{re.escape(text)}$"

    # --- interval boundaries --------------------------------------------------

    def test_exploration_budget_accepts_the_closed_unit_interval_ends(self):
        full = scmle.assurance.ledger.budget.Exploration(
            initial=Fraction(1), wealth=Fraction(1)
        )
        assert full.initial == 1
        empty = scmle.assurance.ledger.budget.Exploration(
            initial=Fraction(0), wealth=Fraction(0)
        )
        assert empty.wealth == 0

    def test_exploration_budget_rejects_just_outside_the_unit_interval(self):
        with pytest.raises(
            ValueError, match=self.message("initial must be within [0, 1]")
        ):
            scmle.assurance.ledger.budget.Exploration(
                initial=Fraction(10**9 + 1, 10**9), wealth=Fraction(0)
            )
        with pytest.raises(
            ValueError, match=self.message("initial must be within [0, 1]")
        ):
            scmle.assurance.ledger.budget.Exploration(
                initial=Fraction(-1, 10**9), wealth=Fraction(0)
            )

    def test_exploration_wealth_may_equal_initial_but_not_exceed_it_or_go_negative(
        self,
    ):
        assert scmle.assurance.ledger.budget.Exploration(
            initial=Fraction(1, 3), wealth=Fraction(1, 3)
        ).wealth == (Fraction(1, 3))
        text = "wealth must be between 0 and initial"
        with pytest.raises(ValueError, match=self.message(text)):
            scmle.assurance.ledger.budget.Exploration(
                initial=Fraction(1, 3),
                wealth=Fraction(1, 3) + Fraction(1, 10**9),
            )
        with pytest.raises(ValueError, match=self.message(text)):
            scmle.assurance.ledger.budget.Exploration(
                initial=Fraction(1, 3), wealth=Fraction(-1, 10**9)
            )

    def test_confirmation_alpha_is_open_at_both_ends_and_tight_inside(self):
        text = "alpha_confirm must be strictly between 0 and 1"
        for bad in (
            Fraction(0),
            Fraction(1),
            Fraction(-1, 10**9),
            Fraction(10**9 + 1, 10**9),
        ):
            with pytest.raises(ValueError, match=self.message(text)):
                scmle.assurance.ledger.budget.Confirmation(alpha=bad)
        assert (
            scmle.assurance.ledger.budget.Confirmation(
                alpha=Fraction(1, 10**9)
            ).alpha
            > 0
        )
        assert (
            scmle.assurance.ledger.budget.Confirmation(
                alpha=Fraction(10**9 - 1, 10**9)
            ).alpha
            < 1
        )

    def test_create_accepts_wealth_of_exactly_one_and_zero(self):
        assert self.make_budget(wealth=1).exploration.wealth == 1
        assert self.make_budget(wealth=Fraction(1)).exploration.initial == 1
        assert self.make_budget(wealth=0).exploration.wealth == 0

    def test_create_rejects_wealth_just_outside_with_the_exact_message(self):
        text = "wealth_exploration must be within [0, 1]"
        for bad in (Fraction(10**9 + 1, 10**9), Fraction(-1, 10**9)):
            with pytest.raises(ValueError, match=self.message(text)):
                self.make_budget(wealth=bad)

    def test_create_names_the_offending_argument_for_non_finite_input(self):
        with pytest.raises(
            ValueError, match=r"^alpha_confirm must be a finite number$"
        ):
            self.make_budget(alpha=float("inf"))
        with pytest.raises(
            ValueError, match=r"^wealth_exploration must be a finite number$"
        ):
            self.make_budget(wealth=float("nan"))

    # --- validation messages name the right field ----------------------------

    def test_detector_tolerance_names_each_invalid_field(self):
        with pytest.raises(ValueError, match=r"^detector must not be empty$"):
            scmle.assurance.ledger.budget.Tolerance(
                detector="  ", alarms=0.1, recall=0.9
            )
        with pytest.raises(ValueError, match=r"^alarms must be within"):
            scmle.assurance.ledger.budget.Tolerance(
                detector="d", alarms=1.1, recall=0.9
            )
        with pytest.raises(ValueError, match=r"^recall must be within"):
            scmle.assurance.ledger.budget.Tolerance(
                detector="d", alarms=0.1, recall=-0.1
            )
        with pytest.raises(ValueError, match=r"^recall must be a finite"):
            scmle.assurance.ledger.budget.Tolerance(
                detector="d", alarms=0.1, recall=float("nan")
            )

    def test_detector_tolerance_accepts_the_probability_ends(self):
        assert (
            scmle.assurance.ledger.budget.Tolerance(
                detector="d", alarms=0.0, recall=1.0
            ).recall
            == 1.0
        )
        assert (
            scmle.assurance.ledger.budget.Tolerance(
                detector="d", alarms=1.0, recall=0.0
            ).alarms
            == 1.0
        )

    def test_error_budget_validation_messages(self):
        with pytest.raises(
            ValueError, match=r"^permutations must be at least 20$"
        ):
            self.make_budget(
                permutations=scmle.assurance.ledger.budget.MIN_PERMUTATIONS - 1
            )
        assert (
            self.make_budget(
                permutations=scmle.assurance.ledger.budget.MIN_PERMUTATIONS
            ).permutations
            == 20
        )
        good = self.make_budget()
        with pytest.raises(ValueError, match=r"^tolerances must be a tuple$"):
            scmle.assurance.ledger.budget.Alpha(
                confirmation=good.confirmation,
                exploration=good.exploration,
                permutations=20,
                tolerances=[
                    scmle.assurance.ledger.budget.Tolerance(
                        detector="d", alarms=0.1, recall=0.9
                    )
                ],  # type: ignore[arg-type]
            )
        tolerance = scmle.assurance.ledger.budget.Tolerance(
            detector="d", alarms=0.1, recall=0.9
        )
        with pytest.raises(
            ValueError, match=r"^duplicate detector in tolerances$"
        ):
            self.make_budget(tolerances=(tolerance, tolerance))

    def test_from_dict_names_the_unparseable_field(self):
        for section, key in (
            ("confirmation", "alpha_confirm"),
            ("exploration", "initial"),
            ("exploration", "wealth"),
        ):
            record = self.make_budget().encode()
            record[section][key] = "oops"
            with pytest.raises(
                ValueError, match=f"^{key}: invalid fraction 'oops'$"
            ):
                scmle.assurance.ledger.budget.Alpha.decode(record)

    # --- spend ----------------------------------------------------------------

    def test_spending_zero_is_allowed_and_changes_nothing(self):
        budget = self.make_budget()
        assert budget.spend(0) == budget
        assert budget.spend(0.0) == budget

    def test_spending_the_smallest_overdraft_is_refused(self):
        budget = self.make_budget()
        just_over = budget.exploration.wealth + Fraction(1, 10**12)
        with pytest.raises(scmle.assurance.ledger.budget.ExhaustedError):
            budget.spend(just_over)
        just_under = budget.exploration.wealth - Fraction(1, 10**12)
        assert budget.spend(just_under).exploration.wealth == Fraction(
            1, 10**12
        )

    def test_spend_error_messages_name_the_amount_and_the_wealth(self):
        with pytest.raises(ValueError, match=r"^amount must be non-negative$"):
            self.make_budget().spend(Fraction(-1, 10**9))
        with pytest.raises(
            ValueError, match=r"^amount must be a finite number$"
        ):
            self.make_budget().spend(float("inf"))
        with pytest.raises(
            scmle.assurance.ledger.budget.ExhaustedError,
            match=r"^amount 0.25 exceeds remaining wealth 0.1$",
        ):
            self.make_budget().spend(0.25)

    def test_spend_keeps_the_initial_wealth_and_other_fields(self):
        budget = self.make_budget(
            permutations=77,
            tolerances=(
                scmle.assurance.ledger.budget.Tolerance(
                    detector="d", alarms=0.1, recall=0.9
                ),
            ),
        )
        spent = budget.spend(0.04)
        assert spent.exploration.initial == budget.exploration.initial
        assert spent.permutations == 77
        assert spent.tolerances == budget.tolerances

    def test_spend_conserves_wealth_and_is_order_independent(self):
        budget = self.make_budget(wealth=Fraction(1, 3))
        amounts = [Fraction(1, 10), Fraction(1, 7), Fraction(1, 50)]
        results = set()
        for order in itertools.permutations(amounts):
            current = budget
            for amount in order:
                current = current.spend(amount)
            results.add(current.exploration.wealth)
            assert (
                current.exploration.wealth + sum(amounts)
                == budget.exploration.wealth
            )
        assert results == {Fraction(1, 3) - sum(amounts)}

    # --- apportion ---------------------------------------------------------

    def test_split_budget_error_messages(self):
        with pytest.raises(ValueError, match=r"^weights must not be empty$"):
            self.make_budget().apportion({})
        with pytest.raises(
            ValueError, match=r"^family name must not be empty$"
        ):
            self.make_budget().apportion({" ": 1})
        with pytest.raises(
            ValueError, match=r"^weight\[x\] must be a finite number$"
        ):
            self.make_budget().apportion({"x": float("nan")})
        for weight in (0, -1, Fraction(-1, 10**9)):
            with pytest.raises(
                ValueError, match=r"^weight\[x\] must be positive$"
            ):
                self.make_budget().apportion({"x": weight})

    def test_split_budget_accepts_the_smallest_positive_weight(self):
        parts = self.make_budget().apportion({"a": Fraction(1, 10**9), "b": 1})
        assert parts["a"].confirmation.alpha > 0

    def test_split_budget_shares_are_exact_proportions_and_keep_order(self):
        budget = self.make_budget().spend(Fraction(1, 100))
        parts = budget.apportion({"z": 1, "a": 3})
        assert list(parts) == ["z", "a"]
        assert parts["z"].confirmation.alpha == Fraction(1, 80)
        assert parts["a"].confirmation.alpha == Fraction(3, 80)
        assert parts["z"].exploration.initial == Fraction(1, 40)
        assert parts["a"].exploration.wealth == Fraction(3, 4) * Fraction(
            9, 100
        )
        for part in parts.values():
            assert part.exploration.wealth <= part.exploration.initial

    def test_split_budget_does_not_depend_on_weight_scale_or_input_order(self):
        budget = self.make_budget()
        one = budget.apportion({"x": 1, "y": 2})
        scaled = budget.apportion({"y": 20, "x": 10})
        assert one["x"] == scaled["x"]
        assert one["y"] == scaled["y"]

    # --- harmonic and confirmation_alpha -------------------------------------

    @staticmethod
    def exact_harmonic(n):
        return math.fsum(1.0 / k for k in range(1, n + 1))

    def test_harmonic_small_values_are_exact(self):
        assert scmle.assurance.ledger.budget.Correction.harmonic(0) == 0.0
        assert scmle.assurance.ledger.budget.Correction.harmonic(1) == 1.0
        assert scmle.assurance.ledger.budget.Correction.harmonic(2) == 1.5

    def test_harmonic_uses_the_exact_sum_at_the_limit(self):
        assert scmle.assurance.ledger.budget.Correction.harmonic(
            scmle.assurance.ledger.budget.EXACT_HARMONIC_LIMIT
        ) == self.exact_harmonic(
            scmle.assurance.ledger.budget.EXACT_HARMONIC_LIMIT
        )

    def test_harmonic_asymptotic_series_matches_the_exact_sum_just_above(self):
        n = scmle.assurance.ledger.budget.EXACT_HARMONIC_LIMIT + 1
        assert (
            abs(
                scmle.assurance.ledger.budget.Correction.harmonic(n)
                - self.exact_harmonic(n)
            )
            < 1e-13
        )

    def test_harmonic_asymptotic_series_has_the_right_correction_terms(self):
        n = 50_000
        value = scmle.assurance.ledger.budget.Correction.harmonic(n)
        assert abs(value - self.exact_harmonic(n)) < 1e-13
        base = (
            math.log(n)
            + scmle.assurance.ledger.budget.EULER_GAMMA
            + 1 / (2 * n)
        )
        assert value == pytest.approx(base - 1 / (12 * n * n), abs=1e-15, rel=0)

    def test_confirmation_alpha_by_and_bonferroni_are_exact_at_rank_one(self):
        budget = self.make_budget()
        assert (
            budget.allot(1, scmle.assurance.ledger.budget.Correction.BY) == 0.05
        )
        assert (
            budget.allot(1, scmle.assurance.ledger.budget.Correction.BH) == 0.05
        )
        assert (
            budget.allot(2, scmle.assurance.ledger.budget.Correction.HOLM)
            == 0.025
        )
        assert budget.allot(
            2, scmle.assurance.ledger.budget.Correction.BY
        ) == pytest.approx(0.05 / 3)

    def test_confirmation_alpha_never_exceeds_alpha_and_shrinks_with_survivors(
        self,
    ):
        budget = self.make_budget()
        for rule in scmle.assurance.ledger.budget.Correction:
            levels = [budget.allot(n, rule) for n in range(12)]
            assert levels[0] == 0.05
            assert all(0 < x <= 0.05 for x in levels)
            assert levels == sorted(levels, reverse=True)

    def test_confirmation_alpha_input_validation(self):
        budget = self.make_budget()
        with pytest.raises(
            ValueError, match=r"^n_survivors must be non-negative$"
        ):
            budget.allot(-1, scmle.assurance.ledger.budget.Correction.BH)
        with pytest.raises(
            ValueError, match=r"^n_survivors must be an integer$"
        ):
            budget.allot(1.5, scmle.assurance.ledger.budget.Correction.BH)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match=r"^rule must be a Correction$"):
            budget.allot(1, "bh")  # type: ignore[arg-type]
