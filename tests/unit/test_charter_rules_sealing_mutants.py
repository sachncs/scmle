"""Pins the run-rule messages, bounds and the layout of a written charter."""

from functools import partial
import json

import pytest

from scmle.assurance.charter import contracts
from scmle.assurance.charter import rules
from scmle.assurance.charter import sealing
from scmle.assurance.ledger import budget
from scmle.assurance.ledger import online_fdr
from tests.unit.test_charter_contracts import CharterContracts


class TestCharterRulesSealingMutants:
    """The charter rules sealing mutants tests."""

    @staticmethod
    def message(call):
        with pytest.raises(ValueError) as caught:
            call()
        return str(caught.value)

    def test_rule_choices_are_named_in_full(self):
        assert self.message(partial(rules.Procedure, ledger="x")) == (
            f"ledger must be one of {online_fdr.RULE_NAMES}"
        )
        allowed = ("bonferroni", "holm", "bh", "by")
        assert self.message(partial(rules.Procedure, confirmation="x")) == (
            f"confirmation must be one of {allowed}"
        )
        assert self.message(partial(rules.Procedure, failure="retry")) == (
            "failure must be one of ('unconfirmed', 'thresholdout')"
        )
        assert self.message(partial(rules.Procedure, stability=1)) == (
            "stability must be a boolean"
        )

    def test_stability_shares_are_in_the_half_open_unit_interval(self):
        assert rules.Procedure(agreement=1.0, exclusion=1.0).agreement == 1.0
        for name in ("agreement", "exclusion"):
            for bad in (0.0, -0.1, 1.01):
                assert self.message(
                    partial(rules.Procedure, **{name: bad})
                ) == (f"{name} must be within (0, 1]")
            assert self.message(
                partial(rules.Procedure, **{name: float("nan")})
            ) == (f"{name} must be a finite number")

    def test_the_band_must_be_positive_and_finite(self):
        assert (
            self.message(partial(rules.Procedure, band=0.0))
            == "band must be positive"
        )
        assert self.message(partial(rules.Procedure, band=float("inf"))) == (
            "band must be a finite number"
        )
        assert rules.Procedure(band=1e-9).band == 1e-9

    def test_a_written_charter_is_sorted_indented_and_in_a_new_folder(
        self, tmp_path
    ):
        path = tmp_path / "a" / "b" / "charter.json"
        written = sealing.File(path=path).inscribe(
            CharterContracts.make_charter(), signing_key="k"
        )
        assert written == path
        text = path.read_text(encoding="utf-8")
        record = json.loads(text)
        assert text == json.dumps(record, indent=2, sort_keys=True) + "\n"
        assert text.startswith('{\n  "')
        assert "signature" in text

    def test_an_amendment_that_loosens_any_one_of_the_three_is_refused(self):
        old = CharterContracts.make_charter()
        same = CharterContracts.make_charter()
        sealing.Amendment(signed=old, amended=same).permit()
        sealing.Amendment(
            signed=old,
            amended=CharterContracts.make_charter(quota=old.quota - 1),
        ).permit()
        for loosened in (
            CharterContracts.make_charter(quota=old.quota + 1),
            CharterContracts.make_charter(question="Another question?"),
            CharterContracts.make_charter(seed=99),
        ):
            with pytest.raises(Exception) as caught:
                sealing.Amendment(signed=old, amended=loosened).permit()
            assert str(caught.value) == (
                "an amendment may only tighten the budget (smaller alpha_confirm,"
                " K_max or exploration wealth); everything else must be unchanged"
            )
        assert sealing.Amendment.tighter(5, 5) is True
        assert sealing.Amendment.tighter(5, 6) is False

    def test_an_amendment_may_tighten_alpha_or_wealth_but_not_loosen_either(
        self,
    ):
        # Enforces docs/WHEN_THINGS_GO_WRONG.md:410.
        # Enforces website/src/learn/when-things-go-wrong.html:183-184.
        old = CharterContracts.make_charter(
            budget=budget.Alpha.create(0.05, 0.1)
        )
        for tighter in (
            budget.Alpha.create(0.04, 0.1),
            budget.Alpha.create(0.05, 0.05),
            budget.Alpha.create(0.04, 0.05),
        ):
            sealing.Amendment(
                signed=old,
                amended=CharterContracts.make_charter(budget=tighter),
            ).permit()
        for looser in (
            budget.Alpha.create(0.06, 0.1),
            budget.Alpha.create(0.05, 0.2),
        ):
            with pytest.raises(Exception, match="may only tighten"):
                sealing.Amendment(
                    signed=old,
                    amended=CharterContracts.make_charter(budget=looser),
                ).permit()

    def test_an_amendment_that_changes_another_budget_field_is_refused(self):
        old = CharterContracts.make_charter(
            budget=budget.Alpha.create(0.05, 0.1)
        )
        other = CharterContracts.make_charter(
            budget=budget.Alpha.create(
                0.05, 0.1, permutations=old.budget.permutations + 100
            )
        )
        with pytest.raises(Exception, match="may only tighten"):
            sealing.Amendment(signed=old, amended=other).permit()

    def test_read_verified_reports_signed_or_not_with_the_recomputed_hash(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.delenv("SCMLE_SIGNING_KEY", raising=False)
        charter = CharterContracts.make_charter()
        bare = tmp_path / "bare.json"
        bare.write_text(json.dumps(charter.encode()))
        plain = sealing.File(path=bare).read()
        assert plain.charter == charter
        assert plain.digest == charter.digest
        assert plain.signed is False
        signed_path = sealing.File(path=tmp_path / "s.json").inscribe(
            charter, "k"
        )
        signed = sealing.File(path=signed_path).read(signing_key="k")
        assert signed.charter == charter and signed.signed is True
        assert signed.digest == charter.digest
        with pytest.raises(Exception) as caught:
            sealing.File(path=bare).read(require_signature=True)
        assert str(caught.value) == f"charter {bare} is unsigned"

    def test_the_format_errors_name_the_file(self, tmp_path):
        charter = CharterContracts.make_charter()
        path = sealing.File(path=tmp_path / "c.json").inscribe(charter, "k")
        record = json.loads(path.read_text())
        record["format"] = 99
        path.write_text(json.dumps(record))
        with pytest.raises(Exception) as caught:
            sealing.File(path=path).read(signing_key="k")
        assert str(caught.value).startswith(f"charter {path} has format 99; ")
        record["format"] = 2
        record["charter"]["rules"] = {}
        path.write_text(json.dumps(record))
        with pytest.raises(Exception) as caught:
            sealing.File(path=path).read(signing_key="k")
        assert str(caught.value) == (
            f"charter {path} declares format 2 but carries 'rules', "
            f"which need format {sealing.RULES_FORMAT}"
        )
        record["format"] = 2
        del record["charter"]["rules"]
        sealing.File(path=path).check({"format": 2})
        sealing.File(path=path).check({"format": 2, "charter": {"x": 1}})

    def test_a_nan_power_is_named(self):
        assert self.message(
            partial(CharterContracts.make_charter, power=float("nan"))
        ) == ("power must be a finite number")

    def test_a_signed_charter_read_without_a_key_is_unsigned_not_an_error(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.delenv("SCMLE_SIGNING_KEY", raising=False)
        charter = CharterContracts.make_charter()
        path = sealing.File(path=tmp_path / "s.json").inscribe(charter, "k")
        seen = sealing.File(path=path).read()
        assert seen.charter == charter and seen.signed is False
        assert seen.digest == charter.digest
        with pytest.raises(Exception) as caught:
            sealing.File(path=path).read(require_signature=True)
        assert str(caught.value) == (
            f"charter {path} is signed but no signing key is configured"
        )
        with pytest.raises(Exception) as caught:
            sealing.File(path=path).read(signing_key="wrong")
        assert (
            str(caught.value) == f"charter signature does not verify for {path}"
        )

    def test_a_wrapper_without_a_signature_reads_as_unsigned(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.delenv("SCMLE_SIGNING_KEY", raising=False)
        charter = CharterContracts.make_charter()
        path = sealing.File(path=tmp_path / "u.json").inscribe(charter)
        assert json.loads(path.read_text())["signature"] is None
        seen = sealing.File(path=path).read()
        assert seen.charter == charter and seen.signed is False
        assert seen.digest == charter.digest

    def test_read_charter_unwraps_a_signed_file_and_reads_a_bare_one(
        self, tmp_path
    ):
        charter = CharterContracts.make_charter()
        wrapped = sealing.File(path=tmp_path / "w.json").inscribe(charter, "k")
        assert sealing.File(path=wrapped).peek() == charter
        bare = tmp_path / "bare.json"
        bare.write_text(json.dumps(charter.encode()))
        assert sealing.File(path=bare).peek() == charter

    def test_unreadable_and_invalid_charters_say_what_went_wrong(
        self, tmp_path
    ):
        missing = tmp_path / "none.json"
        with pytest.raises(Exception) as caught:
            sealing.File(path=missing).deserialize()
        assert str(caught.value).startswith(f"cannot read charter {missing}: ")
        assert "No such file" in str(caught.value)
        listing = tmp_path / "list.json"
        listing.write_text("[]")
        with pytest.raises(Exception) as caught:
            sealing.File(path=listing).deserialize()
        assert str(caught.value) == f"charter {listing} is not a JSON object"
        with pytest.raises(Exception) as caught:
            contracts.Charter.parse({"question": "x"})
        assert str(caught.value).startswith("invalid analysis charter: ")
