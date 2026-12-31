"""The decision budget's refusals, word for word, and its one-step horizon."""

from fractions import Fraction

import pytest

from scmle.assurance.ledger import budget
from scmle.contracts import errors


class TestMutationBudget:
    """The mutation budget tests."""

    @staticmethod
    def fresh(horizon: int | None = None) -> budget.Decision:
        return budget.Decision(
            promotion=Fraction(1, 20), rollback=Fraction(1, 20), horizon=horizon
        )

    def test_a_horizon_of_one_gives_the_first_experiment_everything(
        self,
    ) -> None:
        assert budget.Decision.gammas(1, 1) == Fraction(1)
        assert budget.Decision.gammas(2, 1) == Fraction(0)

    def test_a_horizon_below_one_is_refused_by_name(self) -> None:
        with pytest.raises(
            errors.InputError, match=r"^horizon must be at least 1$"
        ):
            self.fresh(horizon=0)

    def test_a_blank_experiment_id_is_refused_by_name(self) -> None:
        with pytest.raises(
            errors.InputError, match=r"^experiment_id must not be empty$"
        ):
            self.fresh().enroll(" ")

    def test_a_used_up_horizon_is_refused_word_for_word(self) -> None:
        first, level = self.fresh(horizon=1).enroll("a")
        assert level == Fraction(1, 20)
        with pytest.raises(
            budget.ExhaustedError, match=r"^the experiment horizon is used up$"
        ):
            first.enroll("b")
