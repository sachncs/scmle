"""A data identity's decision streams and opened folds persist in its home.

`modes.Account` keeps a ledger mode's streams (`Mode.book`) and the register
of opened confirmation folds in the identity's folder of the ledger home, so
the promotion budget and the single opening of each fold hold across runs
and processes: every `Account.open` replays what earlier ones decided.
"""

from fractions import Fraction
import json

import pytest

from scmle.assurance.ledger import online_fdr
from scmle.assurance.ledger.ledger import records
from scmle.contracts import errors
from scmle.contracts import signing
from scmle.pipeline.stages import modes

ALPHA = Fraction(1, 20)
IDENTITY = "identity"
# Promotion tests the project declares: gamma_j = 1 / FOLDS for each.
FOLDS = 3
# An e-value far above every promotion bar FOLDS / ALPHA = 60.
STRONG = 1e6


class Accounts:
    """Opens accounts of one identity in a shared home."""

    @classmethod
    def open(cls, home, mode="full", budget=None):
        """Opens the identity's account under `mode`."""
        return modes.Account.open(
            home,
            IDENTITY,
            modes.Mode.choose(mode),
            budget
            or modes.Budget(
                discovery=ALPHA, promotion=ALPHA, decisions=10, promotions=FOLDS
            ),
        )

    @classmethod
    def strong(cls):
        """Evidence that clears every promotion bar."""
        return online_fdr.Evidence(e=STRONG)


class TestPromotion:
    """The promotion budget and the folds hold across reopened accounts."""

    def test_each_run_spends_the_same_promotion_budget(self, tmp_path):
        first = Accounts.open(tmp_path).promote("a", "1", Accounts.strong())
        assert first.step.level == ALPHA / FOLDS
        again = Accounts.open(tmp_path)
        assert again.remaining()["promotion"] == ALPHA * 2 / 3
        second = again.promote("b", "2", Accounts.strong())
        assert second.status == "rejected"
        assert second.index == 2
        Accounts.open(tmp_path).promote("c", "3", Accounts.strong())
        last = Accounts.open(tmp_path).promote("d", "4", Accounts.strong())
        assert last.status == "exhausted"
        assert Accounts.open(tmp_path).remaining()["promotion"] == 0

    def test_a_fold_gives_one_decision_across_runs(self, tmp_path, caplog):
        Accounts.open(tmp_path).promote("a", "1", Accounts.strong())
        later = Accounts.open(tmp_path)
        assert later.opened == {"1": "a"}
        with pytest.raises(
            errors.LeakageError, match="already gave its decision"
        ):
            later.promote("a", "1", Accounts.strong())
        with pytest.raises(errors.LeakageError, match="opened once"):
            later.unseal("1", "b")
        assert "refusing" in caplog.text
        assert later.remaining()["promotion"] == ALPHA * 2 / 3

    def test_a_fold_opened_for_one_candidate_refuses_another(self, tmp_path):
        account = Accounts.open(tmp_path)
        account.unseal("1", "a")
        with pytest.raises(errors.LeakageError, match="opened for candidate"):
            Accounts.open(tmp_path).promote("b", "1", Accounts.strong())
        verdict = Accounts.open(tmp_path).promote("a", "1", Accounts.strong())
        assert verdict.status == "rejected"

    def test_discoveries_persist_in_their_own_stream(self, tmp_path):
        account = Accounts.open(tmp_path)
        account.decide("leakage", online_fdr.Evidence(e=STRONG))
        again = Accounts.open(tmp_path)
        assert again.remaining()["promotion"] == ALPHA
        assert again.remaining()["discovery"] < ALPHA


class TestRefusals:
    """The account cannot be reset by another mode, budget or edit."""

    def test_another_mode_or_budget_is_refused(self, tmp_path, caplog):
        Accounts.open(tmp_path).promote("a", "1", Accounts.strong())
        with pytest.raises(records.LedgerError, match="another mode"):
            Accounts.open(tmp_path, mode="promotion")
        with pytest.raises(records.LedgerError, match="another mode"):
            Accounts.open(
                tmp_path,
                budget=modes.Budget(
                    discovery=ALPHA, promotion=ALPHA, decisions=10, promotions=9
                ),
            )
        assert "refusing the account" in caplog.text

    def test_an_edited_decision_is_refused(self, tmp_path):
        account = Accounts.open(tmp_path)
        account.promote("a", "1", Accounts.strong())
        lines = account.path.read_text(encoding="utf-8").splitlines()
        row = json.loads(lines[-1])
        row["body"]["status"] = "retained"
        lines[-1] = json.dumps(row, sort_keys=True)
        account.path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        with pytest.raises(records.LedgerError, match="broken"):
            Accounts.open(tmp_path)
        content = {k: row[k] for k in ("seq", "kind", "body", "prev")}
        row["hash"] = signing.Signer.digest(content)
        lines[-1] = json.dumps(row, sort_keys=True)
        account.path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        with pytest.raises(records.LedgerError, match="replays a decision"):
            Accounts.open(tmp_path)

    def test_the_account_lives_in_the_identity_folder(self, tmp_path):
        account = Accounts.open(tmp_path)
        assert account.path == tmp_path / IDENTITY / modes.BOOK
        assert account.rows[0]["body"] == {
            "mode": "full",
            "budget": {
                "discovery": "1/20",
                "promotion": "1/20",
                "decisions": 10,
                "promotions": FOLDS,
            },
        }


class TestModes:
    """Each mode's account decides with that mode's rules."""

    def test_off_never_spends(self, tmp_path):
        for index in range(5):
            account = Accounts.open(tmp_path, mode="off")
            verdict = account.promote(
                f"c{index}", str(index), online_fdr.Evidence(p=0.01)
            )
            assert verdict.status == "rejected"
            assert verdict.step.level == ALPHA

    def test_decisions_tests_each_e_value_alone(self, tmp_path):
        for index in range(5):
            account = Accounts.open(tmp_path, mode="decisions")
            verdict = account.decide("drift", online_fdr.Evidence(e=20.0))
            assert verdict.status == "rejected"
            assert verdict.index == index + 1
        assert account.remaining() == {"discovery": ALPHA, "promotion": ALPHA}
