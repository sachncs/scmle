"""C15 harness: a scmle arm's budget, kept by the product's account."""

from fractions import Fraction

import pytest

from benchmarks.evidence.lifecycle import account
from benchmarks.evidence.lifecycle import settings
from scmle.assurance.ledger.online_fdr import streams
from scmle.contracts import errors
from scmle.pipeline.stages import modes

# A stand-in data identity (the product's is a SHA-256 hex digest).
IDENTITY = "d" * 64
# Evidence one percent past a bar, on either side.
NEAR = 0.99


class TestKeeper:
    """The product's streams and fold register, read through the harness."""

    @pytest.fixture
    def config(self) -> settings.Settings:
        """The registered settings."""
        return settings.Settings.load()

    def keeper(self, config, home, mode: str, folded: bool) -> account.Keeper:
        """A keeper bound to the stand-in identity."""
        found = account.Keeper(
            config, mode, home, config.folds if folded else None
        )
        found.bind(IDENTITY)
        return found

    def test_the_budget_lives_in_the_product_account(self, config, tmp_path):
        """Every decision is a row of the product's book in the home."""
        found = self.keeper(config, tmp_path, "full", folded=True)
        found.decide("leakage", 1.0)
        book = tmp_path / IDENTITY / modes.BOOK
        lines = book.read_text("utf-8").splitlines()
        assert len(lines) == 2
        assert '"kind": "decision"' in lines[1]
        assert not hasattr(found, "book")
        assert not hasattr(found, "frozen")

    def test_folds_open_once_in_order(self, config, tmp_path):
        """Test j opens fold j; after the last fold nothing opens."""
        found = self.keeper(config, tmp_path, "full", folded=True)
        names = [found.unseal(f"candidate-{k}") for k in range(config.folds)]
        assert names == [str(k) for k in range(config.folds)]
        assert found.unseal("one more") is None
        assert found.snapshot().openings == 0
        opened = found.open().opened
        assert opened == {str(k): f"candidate-{k}" for k in range(config.folds)}

    def test_the_product_refuses_a_second_opening_or_decision(
        self, config, tmp_path
    ):
        """A fold opened or decided once cannot be reused for anything."""
        found = self.keeper(config, tmp_path, "full", folded=True)
        fold = found.unseal("first")
        with pytest.raises(errors.LeakageError, match="opened"):
            found.open().unseal(fold, "second")
        found.promote("first", fold, 1.0, 1.0)
        with pytest.raises(errors.LeakageError, match="decision"):
            found.promote("first", fold, 0.0, 1e12)
        with pytest.raises(errors.LeakageError, match="opened for"):
            found.promote("second", fold, 0.0, 1e12)

    def test_an_arm_without_folds_opens_none(self, config, tmp_path):
        """The ablations test on all of C and name no fold."""
        found = self.keeper(config, tmp_path, "off", folded=False)
        assert found.snapshot().openings == 1
        with pytest.raises(ValueError, match="no folds"):
            found.unseal("candidate")

    @pytest.mark.parametrize("mode", ["full", "promotion"])
    def test_promotion_is_alpha_spending_over_the_folds(
        self, config, tmp_path, mode
    ):
        """Each promotion test has level L / H; test H + 1 is exhausted."""
        found = self.keeper(config, tmp_path, mode, folded=True)
        verdicts = []
        for test in range(config.folds):
            fold = found.unseal(f"candidate-{test}")
            verdicts.append(found.promote(f"candidate-{test}", fold, 1.0, 1.0))
        assert {v.status for v in verdicts} == {streams.RETAINED}
        share = pytest.approx(config.level / config.folds)
        assert all(float(v.step.level) == share for v in verdicts)
        assert found.snapshot().mass == 0
        verdict = found.decide(streams.PROMOTION, 1.0, 1.0)
        assert verdict.status == streams.EXHAUSTED

    def test_off_gates_every_decision_at_alpha(self, config, tmp_path):
        """Without e-values every decision is a p-value gate at L."""
        found = self.keeper(config, tmp_path, "off", folded=False)
        pairs = [
            (
                found.decide(streams.PROMOTION, config.level * NEAR).status,
                found.decide(streams.PROMOTION, config.level / NEAR).status,
            )
            for test in range(3 * config.folds)
        ]
        assert set(pairs) == {(streams.REJECTED, streams.RETAINED)}
        assert found.snapshot().mass == Fraction(str(config.level))

    def test_decisions_tests_each_e_value_alone(self, config, tmp_path):
        """Per-decision e-values: e >= 1 / L, however often it is asked."""
        found = self.keeper(config, tmp_path, "decisions", folded=False)
        bar = 1 / config.level
        pairs = [
            (
                found.decide(streams.PROMOTION, 1.0, bar / NEAR).status,
                found.decide(streams.PROMOTION, 1.0, bar * NEAR).status,
            )
            for test in range(3 * config.folds)
        ]
        assert set(pairs) == {(streams.REJECTED, streams.RETAINED)}

    def test_a_fresh_keeper_reads_the_spent_budget(self, config, tmp_path):
        """The spending persists: a new keeper on the home sees it."""
        level = Fraction(str(config.level))
        found = self.keeper(config, tmp_path, "full", folded=True)
        assert found.snapshot() == account.Snapshot(level, level, config.folds)
        fold = found.unseal("candidate")
        found.promote("candidate", fold, 1.0, 1.0)
        spent = found.snapshot(level / 7)
        assert spent == account.Snapshot(
            level / 7, level - level / config.folds, config.folds - 1
        )
        again = self.keeper(config, tmp_path, "full", folded=True)
        assert again.snapshot(level / 7) == spent

    def test_before_any_identity_the_budget_is_whole(self, config, tmp_path):
        """A keeper with no identity reads the full budget and writes none."""
        level = Fraction(str(config.level))
        found = account.Keeper(config, "full", tmp_path, config.folds)
        assert found.snapshot() == account.Snapshot(level, level, config.folds)
        assert not any(tmp_path.iterdir())
        with pytest.raises(ValueError, match="no data identity"):
            found.decide("leakage", 1.0)

    def test_snapshot_detects_a_recovery(self, config):
        """More of any one part of the budget is a recovery; less is not."""
        level = config.level
        spent = account.Snapshot(Fraction(level) / 2, Fraction(level) / 2, 0)
        for wealth, mass, openings in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
            more = account.Snapshot(
                spent.wealth + wealth, spent.mass + mass, openings
            )
            assert more.exceeds(spent)
        assert not spent.exceeds(spent)
        less = account.Snapshot(spent.wealth / 2, spent.mass, 0)
        assert not less.exceeds(spent)

    def test_only_a_shared_budget_counts_a_recovery(self, config, tmp_path):
        """More budget after a round is a recovery for the full arm only."""
        found = self.keeper(config, tmp_path, "full", folded=True)
        less = account.Snapshot(Fraction(0), Fraction(0), 0)
        more = found.snapshot()
        assert found.record(less, more, shared=True)["recovered"]
        assert not found.record(less, more, shared=False)["recovered"]
        assert not found.record(more, less, shared=True)["recovered"]
