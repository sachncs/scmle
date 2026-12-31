"""Targeted tests for attestation behaviours the main suite left unpinned."""

import hashlib

import pytest

from scmle.contracts import signing
from scmle.governance import attestation
from tests.unit.test_attestation import Attestation

DIGESTS = {"manifest": "m", "provenance": "p", "sbom": "s"}


class TestAttestationMutants:
    """The attestation mutants tests."""

    def test_canonical_digest_is_compact_sorted_ascii_sha256(self):
        expected = hashlib.sha256(b'{"a":[1,2],"b":"caf\\u00e9"}').hexdigest()

        assert attestation.Attestation.checksum({"b": "café", "a": [1, 2]}) == (
            expected
        )

    def test_required_text_rejects_a_blank_value_and_a_non_mapping_step(self):
        with pytest.raises(ValueError, match="non-empty text: a"):
            attestation.Attestation.mandatory({"a": "  "}, "a")
        with pytest.raises(ValueError, match="non-empty text: a"):
            attestation.Attestation.mandatory({"a": 5}, "a")
        with pytest.raises(ValueError, match=r"missing attestation field: a.b"):
            attestation.Attestation.mandatory({"a": "text"}, "a.b")
        with pytest.raises(ValueError, match="missing attestation field: x"):
            attestation.Attestation.mandatory({"y": "v"}, "x")
        assert (
            attestation.Attestation.mandatory({"a": {"b": "ok"}}, "a.b") == "ok"
        )

    @staticmethod
    def build_record(**changes):
        fields = {"run": "r", "digests": DIGESTS, "signed": True}
        fields.update(changes)
        return attestation.Attestation(**fields)

    def test_identity_fields_must_be_non_blank_text(self):
        for bad in ("   ", 7):
            with pytest.raises(ValueError, match="run must not be empty"):
                self.build_record(run=bad)
            for name in DIGESTS:
                with pytest.raises(
                    ValueError, match=f"digests.{name} must not be empty"
                ):
                    self.build_record(digests={**DIGESTS, name: bad})

    def test_the_signature_must_be_non_blank_text_when_given(self):
        with pytest.raises(ValueError, match="signature"):
            self.build_record(signature="  ")
        with pytest.raises(ValueError, match="signature"):
            self.build_record(signature=5)
        assert self.build_record(signature="sig").signature == "sig"
        assert self.build_record().signature is None

    def test_a_non_bool_signature_claim_is_a_type_error(self):
        with pytest.raises(TypeError, match="signed must be bool"):
            self.build_record(signed=1)

    def test_from_records_message_and_signature_cover_the_unsigned_record(self):
        provenance, sbom = Attestation.records()
        provenance["signature"] = {"present": "yes"}
        with pytest.raises(
            ValueError, match=r"^provenance\.signature\.present must be bool$"
        ):
            attestation.Attestation.assemble(provenance, sbom)

        provenance, sbom = Attestation.records()
        record = attestation.Attestation.assemble(
            provenance, sbom, signing_key="k"
        )
        assert record.signature == signing.Signer(key=b"k").mac(
            record.preimage()
        )

    def test_a_missing_signed_flag_reads_as_false_and_true_is_kept(self):
        base = self.build_record(signed=False).encode()
        del base["signed"]
        loaded = attestation.Attestation.decode(base)
        assert loaded.signed is False
        assert loaded.signature is None
        base["signed"] = True
        assert attestation.Attestation.decode(base).signed is True

    def test_from_dict_rejects_blank_or_missing_signature_values(self):
        provenance, sbom = Attestation.records()
        persisted = attestation.Attestation.assemble(
            provenance, sbom, signing_key="k"
        ).encode()
        for bad in ("  ", 5, None):
            persisted["signature"] = {
                "algorithm": signing.SIGNATURE_ALGORITHM,
                "value": bad,
            }
            with pytest.raises(ValueError, match="value must be non-empty"):
                attestation.Attestation.decode(persisted)
        persisted["signature"] = "text"
        with pytest.raises(ValueError, match="signature must be an object"):
            attestation.Attestation.decode(persisted)
        persisted["signature"] = {"algorithm": "nope", "value": "v"}
        with pytest.raises(
            ValueError, match=r"^unsupported attestation signature algorithm$"
        ):
            attestation.Attestation.decode(persisted)

    def test_unsigned_dict_is_exactly_the_schema_two_record(self):
        assert self.build_record().preimage() == {
            "schema_version": 2,
            "run": "r",
            "digests": DIGESTS,
            "signed": True,
        }

    def test_a_version_one_record_is_refused(self):
        with pytest.raises(ValueError, match="schema version 1; this build"):
            self.build_record(version=1)
