"""C15 harness: the full arm's anchored product ledger."""

from fractions import Fraction

import pytest

from benchmarks.evidence.lifecycle import account
from benchmarks.evidence.lifecycle import settings
from scmle.assurance.ledger.ledger import records

DATA = "fingerprint-of-x"


class TestAccount:
    """Openings, truncation, amendments and the budget snapshots."""

    @pytest.fixture
    def config(self) -> settings.Settings:
        """The registered settings."""
        return settings.Settings.load()

    @pytest.fixture
    def book(self, config, tmp_path) -> account.Account:
        """An account in a fresh project folder."""
        return account.Account(tmp_path, config, DATA)

    def seal(self, book: account.Account, seed: int = 1) -> dict:
        """Opens run 0 and decides one promotion on a weak e-value."""
        ledger = book.open(0, book.charter(seed, 0))
        ledger.expose("X", (DATA,))
        book.test(ledger, "leakage-r0", "no column leaks", 0.5, 100)
        book.freeze(ledger, "frozen")
        return book.promote(ledger, "frozen", 1.0)

    def test_charter_is_the_template(self, config, book):
        """alpha_confirm and exploration wealth equal lifecycle_alpha."""
        charter = book.charter(3, 0)
        assert float(charter.budget.confirmation.alpha) == config.level
        assert float(charter.budget.exploration.initial) == config.level
        assert charter.sets.confirmation == config.holdout
        assert book.charter(3, 1).digest != charter.digest

    def test_promotion_level_is_the_first_spending_mass(self, config, book):
        """The first promotion test gets lifecycle_alpha / analyst_rounds."""
        verdict = self.seal(book)
        assert verdict["status"] == "unconfirmed"
        assert verdict["level"] == pytest.approx(config.level / config.rounds)

    def test_second_opening_is_declined(self, book):
        """After the confirmation, only a refusal row may follow."""
        self.seal(book)
        ledger = book.open(0, book.charter(1, 0))
        assert ledger.confirmation is not None
        assert book.snapshot(0).openings == 0

    def test_truncation_is_refused(self, book):
        """A ledger cut to its open row does not pass its anchor."""
        self.seal(book)
        book.truncate(0)
        with pytest.raises(records.LedgerError, match="shorter than"):
            book.open(0, book.charter(1, 0))

    def test_new_directory_same_charter_is_refused(self, book):
        """A new run directory for the same charter and data is refused."""
        self.seal(book)
        with pytest.raises(records.LedgerError):
            book.open(1, book.charter(1, 0))

    def test_amendment_in_place_is_refused(self, book):
        """An amended charter cannot reopen the run's ledger."""
        self.seal(book)
        with pytest.raises(records.LedgerError, match="different charter"):
            book.open(0, book.charter(1, 1))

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

    def test_sealed_ledger_leaves_no_opening(self, config, book):
        """After the seal, run 0 holds no opening and less mass than L."""
        self.seal(book)
        found = book.snapshot(0)
        assert found.openings == 0
        assert found.mass == Fraction(str(config.level)) - Fraction(
            str(config.level / config.rounds)
        )
