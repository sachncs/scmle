"""Tests for signing-key lifecycle policy and metadata persistence."""

import datetime

import pytest

from scmle.governance import keyring

CREATED = "2026-10-20T00:00:00+00:00"
ROTATED = "2026-10-21T00:00:00+00:00"
OBSERVED = "2026-10-21T01:00:00+00:00"


class TestKeyring:
    """The keyring tests."""

    @staticmethod
    def record(
        key_id: str = "release-2026-10",
        state: keyring.State = keyring.State.ACTIVE,
        created: str = CREATED,
        **kwargs: str,
    ) -> keyring.Credential:
        """Build representative key metadata."""
        return keyring.Credential(
            key_id=key_id,
            owner="release-engineering",
            created=created,
            state=state,
            **kwargs,
        )

    def test_active_key_signs_and_verifies_without_persisting_secret(self):
        """The registry binds identity while secret custody stays external."""
        registry = keyring.Keyring((self.record(),))
        payload = {"release": "candidate-1", "digest": "abc"}
        envelope = registry.sign(payload, "release-2026-10", "secret", OBSERVED)

        assert registry.verify(
            payload,
            envelope,
            {"release-2026-10": "secret"},
            OBSERVED,
        )
        assert "secret" not in registry.canonize()
        assert envelope.encode()["key_id"] == "release-2026-10"

    def test_retirement_stops_signing_but_allows_explicit_historical_verification(
        self,
    ):
        """Rotation preserves old evidence without permitting new signatures.

        Also enforces website/src/pages/docs/threat-model.astro:71.
        """
        # Enforces docs/SECURITY.md:94.
        registry = keyring.Keyring(
            (self.record(), self.record("release-2026-11"))
        )
        payload = {"release": "candidate-1"}
        envelope = registry.sign(
            payload,
            "release-2026-10",
            "old",
            "2026-10-20T12:00:00+00:00",
        )
        registry.retire(
            "release-2026-10",
            ROTATED,
            "scheduled rotation",
            replacement_key_id="release-2026-11",
        )

        assert not registry.verify(
            payload,
            envelope,
            {"release-2026-10": "old"},
            OBSERVED,
        )
        assert registry.verify(
            payload,
            envelope,
            {"release-2026-10": "old"},
            OBSERVED,
            historical=True,
        )
        with pytest.raises(ValueError, match="cannot sign"):
            registry.sign(payload, "release-2026-10", "old", OBSERVED)

    def test_revocation_invalidates_even_historical_signatures(self):
        """Compromise response is immediate and cannot be bypassed."""
        registry = keyring.Keyring((self.record(),))
        payload = {"release": "candidate-1"}
        envelope = registry.sign(payload, "release-2026-10", "secret", OBSERVED)
        registry.revoke("release-2026-10", ROTATED, "credential compromise")

        assert not registry.verify(
            payload,
            envelope,
            {"release-2026-10": "secret"},
            OBSERVED,
            historical=True,
        )

    def test_expired_key_can_only_verify_pre_expiry_historical_evidence(self):
        """Expiry blocks current acceptance while preserving explicit history."""
        expires = "2026-10-21T00:30:00+00:00"
        registry = keyring.Keyring((self.record(expires=expires),))
        payload = {"release": "candidate-1"}
        envelope = registry.sign(
            payload,
            "release-2026-10",
            "secret",
            "2026-10-20T12:00:00+00:00",
        )

        assert not registry.verify(
            payload,
            envelope,
            {"release-2026-10": "secret"},
            OBSERVED,
        )
        assert registry.verify(
            payload,
            envelope,
            {"release-2026-10": "secret"},
            OBSERVED,
            historical=True,
        )
        with pytest.raises(ValueError, match="cannot sign"):
            registry.sign(payload, "release-2026-10", "secret", OBSERVED)

    def test_registry_round_trip_is_deterministic_and_atomic(self, tmp_path):
        """The persisted registry contains only reviewable public metadata."""
        registry = keyring.Keyring((self.record(),))
        path = tmp_path / "signing-keys.json"
        registry.write(path)
        restored = keyring.Keyring.read(path)

        assert restored.canonize() == registry.canonize()
        assert restored.get("release-2026-10") == self.record()
        assert not list(tmp_path.glob(".signing-keys.json.*.tmp"))

    def test_key_metadata_rejects_naive_or_invalid_transitions(self):
        """Key state is not a free-form label that can weaken verification."""
        with pytest.raises(ValueError, match="timezone"):
            self.record(created="2026-10-20T00:00:00")
        with pytest.raises(ValueError, match="changed"):
            self.record(state=keyring.State.REVOKED)
        with pytest.raises(ValueError, match="after created"):
            self.record(expires=CREATED)

    def test_signature_envelope_rejects_tampering_and_wrong_algorithm(self):
        """Envelope parsing fails before cryptographic verification."""
        with pytest.raises(ValueError, match="unsupported signature algorithm"):
            keyring.Wrapper(
                key_id="release-2026-10",
                issued=OBSERVED,
                value="signature",
                algorithm="none",
            )
        with pytest.raises(ValueError, match="key_id"):
            keyring.Wrapper(
                key_id="",
                issued=OBSERVED,
                value="signature",
            )

    def test_timestamp_parser_accepts_zulu_and_offset_forms(self):
        """Both common UTC spellings normalize to offset-aware timestamps."""
        assert keyring.Credential.parse(
            "2026-10-21T00:00:00Z", "timestamp"
        ).tzinfo
        assert isinstance(
            keyring.Credential.parse(OBSERVED, "timestamp"), datetime.datetime
        )

    def test_a_retired_key_found_compromised_can_still_be_revoked(self):
        """Retirement keeps historical proof alive, so revocation must stay open."""
        registry = keyring.Keyring((self.record(),))
        payload = {"release": "candidate-1"}
        envelope = registry.sign(
            payload, "release-2026-10", "secret", "2026-10-20T12:00:00+00:00"
        )
        registry.retire("release-2026-10", ROTATED, "rotation")
        assert registry.verify(
            payload,
            envelope,
            {"release-2026-10": "secret"},
            OBSERVED,
            historical=True,
        )
        registry.revoke("release-2026-10", OBSERVED, "credential compromise")

        assert not registry.verify(
            payload,
            envelope,
            {"release-2026-10": "secret"},
            OBSERVED,
            historical=True,
        )
        with pytest.raises(ValueError, match="already revoked"):
            registry.revoke("release-2026-10", OBSERVED, "again")
