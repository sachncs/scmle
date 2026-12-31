"""Tests for content-linked release attestation."""

import dataclasses

import pytest

from scmle.contracts import errors
from scmle.contracts import signing
from scmle.governance import attestation


class Attestation:
    """Fixtures and helpers the attestation tests share."""

    @staticmethod
    def records() -> tuple[dict[str, object], dict[str, object]]:
        """Return representative provenance and SBOM records."""
        return (
            {
                "run_id": "run-1",
                "model": {"manifest_sha256": "model-digest"},
                "signature": {"present": True},
            },
            {
                "bomFormat": "CycloneDX",
                "components": [{"name": "scikit-learn", "version": "1.6.0"}],
            },
        )


class TestAttestation:
    """The attestation tests."""

    def test_attestation_binds_model_provenance_and_sbom_digests(self):
        # Enforces website/src/pages/docs/operations.astro:60.
        provenance, sbom = Attestation.records()

        record = attestation.Attestation.assemble(provenance, sbom)

        assert record.verify(provenance, sbom)
        assert record.encode()["digests"] == {
            "manifest": "model-digest",
            "provenance": attestation.Attestation.checksum(provenance),
            "sbom": attestation.Attestation.checksum(sbom),
        }

    def test_attestation_fails_after_a_source_record_changes(self):
        provenance, sbom = Attestation.records()
        record = attestation.Attestation.assemble(provenance, sbom)
        changed = dataclasses.replace(record, signed=False)

        assert not changed.verify(provenance, sbom)
        sbom["components"] = []
        assert not record.verify(provenance, sbom)

    def test_attestation_rejects_missing_or_ambiguous_signature_claim(self):
        provenance, sbom = Attestation.records()
        del provenance["signature"]

        with pytest.raises(ValueError, match=r"signature\.present"):
            attestation.Attestation.assemble(provenance, sbom)

    def test_attestation_signature_binds_all_release_subjects(self):
        provenance, sbom = Attestation.records()

        record = attestation.Attestation.assemble(
            provenance, sbom, signing_key="release-key"
        )

        assert record.signature
        assert record.verify(provenance, sbom, signing_key="release-key")
        assert not record.verify(provenance, sbom, signing_key="wrong-key")
        assert attestation.Attestation.decode(record.encode()) == record

    def test_attestation_signature_rejects_tampered_persisted_record(self):
        # Enforces website/src/pages/docs/operations.astro:60.
        provenance, sbom = Attestation.records()
        record = attestation.Attestation.assemble(
            provenance, sbom, signing_key="release-key"
        )
        persisted = record.encode()
        persisted["digests"]["sbom"] = "tampered"

        loaded = attestation.Attestation.decode(persisted)

        assert not loaded.verify(provenance, sbom, signing_key="release-key")

    def test_an_empty_bytes_signing_key_is_rejected(self):
        with pytest.raises(ValueError, match="empty"):
            signing.Signer.keying(b"")
        with pytest.raises(ValueError, match="empty"):
            signing.Signer(key=b"").mac({"a": 1})
        # ERR-3: an empty string used to mean "no key" and left records unsigned.
        with pytest.raises(ValueError, match="empty"):
            signing.Signer.keying("")
        assert signing.Signer.keying(b"k") == b"k"

    def test_an_unusable_configured_key_is_refused_and_named(self, tmp_path):
        # Enforces docs/SERVICE_SLO.md:135.
        # Enforces website/src/pages/docs/service.astro:83.
        with pytest.raises(errors.ConfigError, match="set but empty"):
            signing.Signer.lookup({signing.SIGNING_KEY_ENV: ""})
        with pytest.raises(errors.ConfigError, match="set but empty"):
            signing.Signer.lookup({signing.SIGNING_KEY_FILE_ENV: ""})
        missing = tmp_path / "absent.key"
        with pytest.raises(errors.ConfigError, match="cannot read"):
            signing.Signer.lookup({signing.SIGNING_KEY_FILE_ENV: str(missing)})
        empty = tmp_path / "empty.key"
        empty.write_text("  \n", encoding="utf-8")
        with pytest.raises(errors.ConfigError, match="is empty"):
            signing.Signer.lookup({signing.SIGNING_KEY_FILE_ENV: str(empty)})
        good = tmp_path / "good.key"
        good.write_text("secret\n", encoding="utf-8")
        assert (
            signing.Signer.lookup({signing.SIGNING_KEY_FILE_ENV: str(good)})
            == "secret"
        )
        assert signing.Signer.lookup({}) is None
