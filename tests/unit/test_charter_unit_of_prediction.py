"""The charter's unit of prediction: format 6 and hash compatibility."""

import json

import pytest

from scmle.assurance.charter import contracts
from scmle.assurance.charter import sealing
from scmle.contracts import errors
from tests.unit.test_charter_contracts import CharterContracts


class TestCharterUnitOfPrediction:
    """The charter unit of prediction tests."""

    def test_a_charter_without_the_field_serialises_and_hashes_as_before(self):
        charter = CharterContracts.make_charter()
        assert charter.purpose is None
        assert "purpose" not in charter.encode()
        assert charter.edition == 2
        record = json.loads(json.dumps(charter.encode()))
        again = contracts.Charter.decode(record)
        assert again.digest == charter.digest

    def test_the_field_changes_the_hash_round_trips_and_needs_format_six(self):
        base = CharterContracts.make_charter()
        charter = CharterContracts.make_charter(purpose=contracts.NEW_ENTITY)
        assert charter.digest != base.digest
        assert charter.edition == 6
        record = json.loads(json.dumps(charter.encode()))
        assert contracts.Charter.decode(record) == charter
        other = CharterContracts.make_charter(
            purpose=contracts.KNOWN_ENTITY_FUTURE
        )
        assert other.digest != charter.digest

    def test_an_unknown_unit_is_refused(self):
        with pytest.raises(ValueError, match="purpose"):
            CharterContracts.make_charter(purpose="row")

    def test_the_field_in_an_older_format_is_refused(self, tmp_path):
        charter = CharterContracts.make_charter(purpose=contracts.NEW_ENTITY)
        wrapper = sealing.File.envelope(charter, "k")
        assert wrapper["format"] == 6
        wrapper["format"] = 5
        path = tmp_path / "charter.json"
        path.write_text(json.dumps(wrapper))
        with pytest.raises(errors.ConfigError, match="purpose"):
            sealing.File(path=path).read(signing_key="k")

    def test_a_format_six_charter_is_read_back(self, tmp_path):
        charter = CharterContracts.make_charter(
            purpose=contracts.KNOWN_ENTITY_FUTURE
        )
        path = sealing.File(path=tmp_path / "charter.json").inscribe(
            charter, "k"
        )
        assert sealing.File(path=path).read(signing_key="k").charter == charter
