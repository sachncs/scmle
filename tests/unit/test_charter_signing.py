"""Signing, storing and verifying the charter; the `scmle charter` CLI."""

import json

import pytest

from scmle import cli
from scmle.assurance.charter import contracts
from scmle.assurance.charter import sealing
from scmle.contracts import errors
from tests.unit.test_charter_contracts import CharterContracts

KEY = "unit-test-key"


class TestCharterSigning:
    """The charter signing tests."""

    def test_signed_charter_verifies(self, tmp_path):
        path = tmp_path / "analysis_charter.json"
        sealing.File(path=path).inscribe(
            CharterContracts.make_charter(), signing_key=KEY
        )
        loaded = sealing.File(path=path).read(signing_key=KEY)
        assert loaded.charter == CharterContracts.make_charter()
        assert loaded.signed is True

    def test_unsigned_charter_is_allowed_but_reported_unsigned(self, tmp_path):
        path = tmp_path / "analysis_charter.json"
        sealing.File(path=path).inscribe(CharterContracts.make_charter())
        loaded = sealing.File(path=path).read()
        assert loaded.signed is False
        assert loaded.digest == CharterContracts.make_charter().digest

    def test_wrong_key_fails_verification(self, tmp_path):
        path = tmp_path / "analysis_charter.json"
        sealing.File(path=path).inscribe(
            CharterContracts.make_charter(), signing_key=KEY
        )
        with pytest.raises(errors.ArtifactError, match="signature"):
            sealing.File(path=path).read(signing_key="another-key")

    def test_a_signed_charter_needs_a_key_to_be_trusted(self, tmp_path):
        path = tmp_path / "analysis_charter.json"
        sealing.File(path=path).inscribe(
            CharterContracts.make_charter(), signing_key=KEY
        )
        with pytest.raises(errors.ArtifactError, match="key"):
            sealing.File(path=path).read(require_signature=True)

    @pytest.mark.parametrize("offset", [0, 40, 120, 300])
    def test_tampering_with_any_byte_fails_verification(self, tmp_path, offset):
        path = tmp_path / "analysis_charter.json"
        sealing.File(path=path).inscribe(
            CharterContracts.make_charter(), signing_key=KEY
        )
        raw = bytearray(path.read_bytes())
        index = min(offset, len(raw) - 1)
        # Flip one character to a different printable one.
        raw[index] = ord("x") if raw[index] != ord("x") else ord("y")
        path.write_bytes(bytes(raw))
        with pytest.raises((errors.ArtifactError, errors.ConfigError)):
            sealing.File(path=path).read(signing_key=KEY)

    def test_editing_a_field_without_resigning_fails(self, tmp_path):
        # Enforces docs/READING_RESULTS.md:302.
        # Enforces docs/WHEN_THINGS_GO_WRONG.md:400.
        # Enforces website/src/learn/reading-results.html:160.
        # Enforces website/src/learn/when-things-go-wrong.html:179.
        path = tmp_path / "analysis_charter.json"
        sealing.File(path=path).inscribe(
            CharterContracts.make_charter(), signing_key=KEY
        )
        record = json.loads(path.read_text())
        record["charter"]["question"] = "A different question?"
        path.write_text(json.dumps(record))
        with pytest.raises(errors.ArtifactError, match="hash"):
            sealing.File(path=path).read(signing_key=KEY)

    def test_an_amendment_may_only_tighten_the_budget(self):
        # Enforces docs/WHEN_THINGS_GO_WRONG.md:410.
        # Enforces website/src/learn/when-things-go-wrong.html:183-184.
        base = CharterContracts.make_charter()
        tighter = CharterContracts.make_charter(quota=5)
        looser = CharterContracts.make_charter(quota=20)
        sealing.Amendment(signed=base, amended=tighter).permit()
        with pytest.raises(errors.ConfigError, match="tighten"):
            sealing.Amendment(signed=base, amended=looser).permit()
        other_question = CharterContracts.make_charter(
            question="Something else entirely?"
        )
        with pytest.raises(errors.ConfigError, match="tighten"):
            sealing.Amendment(signed=base, amended=other_question).permit()

    def test_cli_init_writes_a_template_that_fails_check(self, tmp_path):
        path = tmp_path / "charter.json"
        assert cli.Registry.main(["charter", "init", str(path)]) == cli.EXIT_OK
        assert path.exists()
        assert (
            cli.Registry.main(["charter", "check", str(path)])
            == cli.EXIT_FAILED
        )

    def test_cli_check_and_sign_a_valid_charter(self, tmp_path, monkeypatch):
        path = tmp_path / "charter.json"
        path.write_text(json.dumps(CharterContracts.make_charter().encode()))
        monkeypatch.setenv("SCMLE_SIGNING_KEY", KEY)
        assert cli.Registry.main(["charter", "check", str(path)]) == cli.EXIT_OK
        signed = tmp_path / "signed.json"
        assert (
            cli.Registry.main(
                ["charter", "sign", str(path), "--output", str(signed)]
            )
            == cli.EXIT_OK
        )
        assert sealing.File(path=signed).read(signing_key=KEY).signed is True
        assert (
            cli.Registry.main(
                ["charter", "check", str(signed), "--rows", "400"]
            )
            == cli.EXIT_OK
        )

    def test_cli_sign_without_a_key_fails(self, tmp_path, monkeypatch):
        monkeypatch.delenv("SCMLE_SIGNING_KEY", raising=False)
        path = tmp_path / "charter.json"
        path.write_text(json.dumps(CharterContracts.make_charter().encode()))
        assert (
            cli.Registry.main(["charter", "sign", str(path)]) == cli.EXIT_FAILED
        )

    def test_charter_is_a_plain_dict_when_unsigned(self, tmp_path):
        path = tmp_path / "analysis_charter.json"
        sealing.File(path=path).inscribe(CharterContracts.make_charter())
        record = json.loads(path.read_text())
        assert record["charter_hash"] == CharterContracts.make_charter().digest
        assert "signature" not in record or record["signature"] is None
        assert (
            contracts.Charter.decode(record["charter"])
            == CharterContracts.make_charter()
        )

    def test_run_and_plan_accept_a_charter_option(self):
        for command in ("run", "plan"):
            args = cli.Registry.build().parse_args(
                [command, "data.csv", "--target", "y", "--charter", "c.json"]
            )
            assert args.charter == "c.json"
        default = cli.Registry.build().parse_args(
            ["run", "data.csv", "--target", "y"]
        )
        assert default.charter is None
