"""Pre-registered run rules in the charter, and format versioning."""

import dataclasses
import json

import pytest

from scmle.assurance.charter import contracts
from scmle.assurance.charter import sealing
import scmle.assurance.charter.rules
from scmle.assurance.ledger import confirm
from scmle.contracts import errors
from tests.unit.test_charter_contracts import CharterContracts

KEY = "rules-key"
# Hash and signature of `make_charter()` over the current layout; an
# already signed charter must keep both.
FROZEN_HASH = "9fedfb8e6f63106c9f7d709b59d2d095044b366543377a1ec90493b8153d7270"
FROZEN_SIGNATURE = (
    "c5380d369bfff6017286d4bb4f3b98789d9d4d7233c74f7e73bf687f1fddebfe"
)


class TestCharterRules:
    """The charter rules tests."""

    @staticmethod
    def chartered(**changes):
        return CharterContracts.make_charter(
            rules=scmle.assurance.charter.rules.Procedure(**changes)
        )

    def test_a_charter_without_rules_keeps_its_hash_and_signature(self):
        # Enforces docs/API_STABILITY.md:102 and docs/API_STABILITY.md:174.
        charter = CharterContracts.make_charter()
        assert charter.rules is None
        assert charter.digest == FROZEN_HASH
        assert "rules" not in charter.encode()
        wrapper = sealing.File.envelope(charter, KEY)
        assert wrapper["format"] == 2
        assert (
            sealing.File.envelope(charter, "k")["signature"] == FROZEN_SIGNATURE
        )

    def test_an_old_signed_file_still_loads_and_verifies(self, tmp_path):
        # Enforces docs/API_STABILITY.md:102 and docs/API_STABILITY.md:174.
        path = tmp_path / "old.json"
        wrapper = sealing.File.envelope(CharterContracts.make_charter(), KEY)
        wrapper["format"] = 1
        path.write_text(json.dumps(wrapper))
        loaded = sealing.File(path=path).read(signing_key=KEY)
        assert loaded.signed and loaded.charter.rules is None
        assert loaded.digest == FROZEN_HASH

    def test_a_file_without_a_format_is_refused(self, tmp_path):
        path = tmp_path / "unversioned.json"
        wrapper = sealing.File.envelope(CharterContracts.make_charter(), KEY)
        del wrapper["format"]
        path.write_text(json.dumps(wrapper))
        with pytest.raises(errors.ConfigError, match="has format None"):
            sealing.File(path=path).read(signing_key=KEY)

    @pytest.mark.parametrize(
        "changes",
        [
            {"ledger": "lord++"},
            {"confirmation": "bh"},
            {"stability": True},
            {"agreement": 0.9},
            {"band": 0.4},
            {"exclusion": 0.7},
        ],
    )
    def test_changing_any_rule_changes_the_charter_hash(self, changes):
        base = self.chartered()
        changed = self.chartered(**changes)
        assert changed.digest != base.digest
        assert base.digest != FROZEN_HASH

    def test_rules_round_trip_through_a_signed_file(self, tmp_path):
        charter = self.chartered(stability=True, agreement=0.9)
        path = sealing.File(path=tmp_path / "c.json").inscribe(charter, KEY)
        assert json.loads(path.read_text())["format"] == 3
        loaded = sealing.File(path=path).read(signing_key=KEY)
        assert loaded.signed and loaded.charter == charter
        assert loaded.charter.rules.stability is True

    def test_editing_a_rule_in_a_signed_file_is_detected(self, tmp_path):
        path = sealing.File(path=tmp_path / "c.json").inscribe(
            self.chartered(), KEY
        )
        document = json.loads(path.read_text())
        document["charter"]["rules"]["stability"] = True
        path.write_text(json.dumps(document))
        with pytest.raises(errors.ArtifactError):
            sealing.File(path=path).read(signing_key=KEY)

    def test_a_wrapper_from_a_newer_format_is_refused(self, tmp_path):
        path = sealing.File(path=tmp_path / "c.json").inscribe(
            self.chartered(), KEY
        )
        document = json.loads(path.read_text())
        document["format"] = contracts.FORMAT_VERSION + 1
        path.write_text(json.dumps(document))
        with pytest.raises(errors.ConfigError, match="format"):
            sealing.File(path=path).read(signing_key=KEY)

    def test_rules_in_an_older_format_are_refused(self, tmp_path):
        path = sealing.File(path=tmp_path / "c.json").inscribe(
            self.chartered(), KEY
        )
        document = json.loads(path.read_text())
        document["format"] = 2
        path.write_text(json.dumps(document))
        with pytest.raises(errors.ConfigError, match="need format 3"):
            sealing.File(path=path).read(signing_key=KEY)

    @pytest.mark.parametrize(
        "changes",
        [
            {"ledger": "alpha-investing"},
            {"confirmation": "fisher"},
            {"failure": "retry"},
            {"stability": "yes"},
            {"agreement": 0.0},
            {"exclusion": 1.5},
            {"band": 0.0},
            {"band": float("nan")},
        ],
    )
    def test_invalid_rules_are_rejected(self, changes):
        with pytest.raises(ValueError):
            scmle.assurance.charter.rules.Procedure(**changes)

    def test_the_thresholdout_failure_policy_is_accepted_and_round_trips(self):
        rules = scmle.assurance.charter.rules.Procedure(failure="thresholdout")
        assert rules.failure == confirm.THRESHOLDOUT
        again = scmle.assurance.charter.rules.Procedure.decode(rules.encode())
        assert again == rules
        assert again != scmle.assurance.charter.rules.Procedure()

    def test_rules_reject_unknown_and_missing_fields(self):
        record = scmle.assurance.charter.rules.Procedure().encode()
        with pytest.raises(ValueError, match="unexpected"):
            scmle.assurance.charter.rules.Procedure.decode(
                {**record, "extra": 1}
            )
        del record["band"]
        with pytest.raises(ValueError, match="missing"):
            scmle.assurance.charter.rules.Procedure.decode(record)

    def test_defaults_match_the_shipped_stability_rule(self):
        from scmle.assurance.robustness import stability

        defaults = scmle.assurance.charter.rules.Procedure()
        assert dataclasses.asdict(stability.DEFAULT_RULE) == {
            "agreement": defaults.agreement,
            "band": defaults.band,
            "exclusion": defaults.exclusion,
        }
