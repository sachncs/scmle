"""Token verification against the mock identity provider."""

import json

import pytest

from scmle.contracts import errors
from scmle.security import jwt
from scmle.security import tokens
from tests import support_identity


class TestSecurityTokens:
    """The security tokens tests."""

    @staticmethod
    def verifier(clock, *keys, revocations=None, **options):
        return jwt.Verifier(
            tokens.Keystore([tokens.Key.jwk(k) for k in keys]),
            support_identity.ISSUER,
            support_identity.AUDIENCE,
            revocations=revocations,
            clock=clock,
            **options,
        )

    @staticmethod
    def hs_token(clock, kid="hs-1", header=None, **claims):
        return tokens.Symmetric(
            kid=kid, secret=support_identity.HS_SECRET
        ).sign(support_identity.SupportIdentity.claims_at(clock.now, **claims))

    @staticmethod
    def refused(check, token):
        with pytest.raises(tokens.TokenError) as raised:
            check.verify(token)
        return raised.value.reason

    def test_a_valid_hs256_token_gives_a_principal(self):
        clock = support_identity.Clock()
        check = self.verifier(
            clock, support_identity.SupportIdentity.hs_jwk("hs-1")
        )
        principal = check.verify(self.hs_token(clock))
        assert principal.subject == "alice" and principal.tenant == "acme"
        assert principal.scopes == {"model:read", "model:predict"}
        assert principal.key_id == "hs-1" and principal.token == "tok-1"

    def test_a_valid_rs256_token_gives_a_principal(self):
        clock = support_identity.Clock()
        check = self.verifier(
            clock, support_identity.SupportIdentity.rsa_jwk("k1", "rs-1")
        )
        token = support_identity.SupportIdentity.rs256_token(
            "k1", "rs-1", support_identity.SupportIdentity.claims_at(clock.now)
        )
        assert check.verify(token).key_id == "rs-1"

    def test_scopes_may_arrive_as_a_list(self):
        clock = support_identity.Clock()
        check = self.verifier(
            clock, support_identity.SupportIdentity.hs_jwk("hs-1")
        )
        token = tokens.Symmetric(
            kid="hs-1", secret=support_identity.HS_SECRET
        ).sign(
            support_identity.SupportIdentity.claims_at(
                clock.now, scope=None, scp=["model:read"]
            )
        )
        assert check.verify(token).scopes == {"model:read"}

    def test_a_signature_from_another_key_is_refused(self):
        clock = support_identity.Clock()
        check = self.verifier(
            clock, support_identity.SupportIdentity.rsa_jwk("k1", "rs-1")
        )
        forged = support_identity.SupportIdentity.rs256_token(
            "k2", "rs-1", support_identity.SupportIdentity.claims_at(clock.now)
        )
        assert self.refused(check, forged) == tokens.BAD_SIGNATURE

    def test_a_tampered_payload_is_refused(self):
        clock = support_identity.Clock()
        check = self.verifier(
            clock, support_identity.SupportIdentity.hs_jwk("hs-1")
        )
        head, body, signature = self.hs_token(clock).split(".")
        claims = json.loads(tokens.Segment(body).decode())
        claims["scope"] = "model:admin"
        changed = tokens.Segment.pack(json.dumps(claims).encode())
        assert self.refused(check, f"{head}.{changed}.{signature}") == (
            tokens.BAD_SIGNATURE
        )

    def test_the_none_algorithm_and_confusion_attacks_are_refused(self):
        # Enforces website/src/pages/docs/threat-model.astro:20.
        clock = support_identity.Clock()
        check = self.verifier(
            clock,
            support_identity.SupportIdentity.rsa_jwk("k1", "rs-1"),
            support_identity.SupportIdentity.hs_jwk("hs-1"),
        )
        claims = support_identity.SupportIdentity.claims_at(clock.now)
        unsigned = support_identity.SupportIdentity.compact(
            {"alg": "none", "kid": "rs-1"}, claims, lambda data: b"x"
        )
        assert self.refused(check, unsigned) == tokens.BAD_ALGORITHM
        # An HS256 token naming the RSA key's kid: the key's algorithm must win.
        confused = tokens.Symmetric(
            kid="rs-1", secret=support_identity.HS_SECRET
        ).sign(claims)
        assert self.refused(check, confused) == tokens.BAD_ALGORITHM
        # A token without a kid cannot choose a key.
        anonymous = support_identity.SupportIdentity.compact(
            {"alg": "HS256"}, claims, lambda data: b"x"
        )
        assert self.refused(check, anonymous) == tokens.UNKNOWN_KEY

    @pytest.mark.parametrize(
        "token",
        ["", "a.b", "a.b.c.d", "...", "not a token", "x" * 9000],
    )
    def test_malformed_tokens_are_refused(self, token):
        check = self.verifier(
            support_identity.Clock(),
            support_identity.SupportIdentity.hs_jwk("hs-1"),
        )
        assert self.refused(check, token) in (
            tokens.MALFORMED,
            tokens.BAD_ALGORITHM,
        )

    def test_expired_and_future_tokens_are_refused(self):
        # Enforces website/src/pages/docs/threat-model.astro:20.
        clock = support_identity.Clock()
        check = self.verifier(
            clock, support_identity.SupportIdentity.hs_jwk("hs-1"), leeway=0
        )
        old = self.hs_token(clock, exp=int(clock.now) - 1)
        assert self.refused(check, old) == tokens.EXPIRED
        later = self.hs_token(clock, nbf=int(clock.now) + 60)
        assert self.refused(check, later) == tokens.NOT_YET_VALID
        clock.now += 10_000
        assert (
            self.refused(check, self.hs_token(support_identity.Clock()))
            == tokens.EXPIRED
        )

    def test_the_leeway_is_bounded(self):
        clock = support_identity.Clock()
        check = self.verifier(
            clock, support_identity.SupportIdentity.hs_jwk("hs-1"), leeway=30
        )
        assert check.verify(self.hs_token(clock, exp=int(clock.now) - 10))
        assert self.refused(
            check, self.hs_token(clock, exp=int(clock.now) - 31)
        ) == (tokens.EXPIRED)

    def test_wrong_issuer_audience_and_missing_claims_are_refused(self):
        # Enforces website/src/pages/docs/threat-model.astro:20.
        clock = support_identity.Clock()
        check = self.verifier(
            clock, support_identity.SupportIdentity.hs_jwk("hs-1")
        )
        assert self.refused(
            check, self.hs_token(clock, iss="https://evil")
        ) == (tokens.BAD_ISSUER)
        assert (
            self.refused(check, self.hs_token(clock, aud="other"))
            == tokens.BAD_AUDIENCE
        )
        assert check.verify(
            self.hs_token(clock, aud=["other", support_identity.AUDIENCE])
        )
        assert (
            self.refused(check, self.hs_token(clock, sub=None))
            == tokens.MISSING_CLAIM
        )
        assert (
            self.refused(check, self.hs_token(clock, exp=None))
            == tokens.MISSING_CLAIM
        )
        assert (
            self.refused(check, self.hs_token(clock, exp="soon"))
            == tokens.MALFORMED
        )

    def test_revoked_tokens_subjects_and_keys_are_refused(self):
        # Enforces website/src/pages/docs/threat-model.astro:20.
        clock = support_identity.Clock()
        revocations = tokens.Revocations(
            tokens=["tok-bad"], subjects=["mallory"], keys=["hs-old"]
        )
        check = self.verifier(
            clock,
            support_identity.SupportIdentity.hs_jwk("hs-1"),
            support_identity.SupportIdentity.hs_jwk("hs-old"),
            revocations=revocations,
        )
        assert check.verify(self.hs_token(clock))
        assert (
            self.refused(check, self.hs_token(clock, jti="tok-bad"))
            == tokens.REVOKED
        )
        assert (
            self.refused(check, self.hs_token(clock, sub="mallory"))
            == tokens.REVOKED
        )
        assert (
            self.refused(check, self.hs_token(clock, kid="hs-old"))
            == tokens.REVOKED
        )
        revocations.tokens.add("tok-1")
        assert self.refused(check, self.hs_token(clock)) == tokens.REVOKED

    def test_the_revocation_file_is_read_on_every_check_and_fails_closed(
        self, tmp_path
    ):
        # Enforces docs/TENANT_ISOLATION.md:81 and docs/TENANT_ISOLATION.md:105.
        # Enforces website/src/pages/docs/tenant-isolation.astro:10.
        # Enforces website/src/pages/docs/tenant-isolation.astro:44.
        clock = support_identity.Clock()
        path = tmp_path / "revoked.json"
        path.write_text(json.dumps({"tokens": []}))
        check = self.verifier(
            clock,
            support_identity.SupportIdentity.hs_jwk("hs-1"),
            revocations=lambda: tokens.Revocations.read(path),
        )
        assert check.verify(self.hs_token(clock))
        path.write_text(json.dumps({"tokens": ["tok-1"]}))
        assert self.refused(check, self.hs_token(clock)) == tokens.REVOKED
        path.write_text("{ not json")
        assert (
            self.refused(check, self.hs_token(clock))
            == tokens.REVOCATION_UNAVAILABLE
        )

    def test_an_expired_key_stops_verifying_and_a_future_key_is_not_yet_valid(
        self,
    ):
        clock = support_identity.Clock()
        window = support_identity.SupportIdentity.hs_jwk(
            "hs-1", nbf=clock.now - 100, exp=clock.now + 100
        )
        check = self.verifier(clock, window)
        token = self.hs_token(clock)
        assert check.verify(token)
        clock.now += 200
        fresh = self.hs_token(clock)
        assert self.refused(check, fresh) == tokens.KEY_EXPIRED
        early = self.verifier(
            clock,
            support_identity.SupportIdentity.hs_jwk("hs-1", nbf=clock.now + 50),
        )
        assert self.refused(early, fresh) == tokens.KEY_NOT_YET_VALID

    def test_rotation_keeps_old_tokens_until_the_old_key_expires(self):
        clock = support_identity.Clock()
        check = self.verifier(
            clock, support_identity.SupportIdentity.rsa_jwk("k1", "rs-old")
        )
        old = support_identity.SupportIdentity.rs256_token(
            "k1",
            "rs-old",
            support_identity.SupportIdentity.claims_at(clock.now),
        )
        assert check.verify(old)
        both = tokens.Keystore(
            [
                tokens.Key.jwk(
                    support_identity.SupportIdentity.rsa_jwk("k1", "rs-old")
                ),
                tokens.Key.jwk(
                    support_identity.SupportIdentity.rsa_jwk("k2", "rs-new")
                ),
            ]
        )
        check.keys = both
        new = support_identity.SupportIdentity.rs256_token(
            "k2",
            "rs-new",
            support_identity.SupportIdentity.claims_at(clock.now),
        )
        assert check.verify(old) and check.verify(new)
        check.keys = tokens.Keystore(
            [
                tokens.Key.jwk(
                    support_identity.SupportIdentity.rsa_jwk("k2", "rs-new")
                )
            ]
        )
        assert self.refused(check, old) == tokens.UNKNOWN_KEY
        assert check.verify(new)

    def test_weak_or_malformed_keys_are_refused(self):
        with pytest.raises(errors.ConfigError, match="32 bytes"):
            tokens.Symmetric(kid="k", secret=b"short")
        with pytest.raises(errors.ConfigError, match="2048"):
            tokens.Rsa(kid="k", modulus=2**1024 + 1, exponent=3)
        with pytest.raises(errors.ConfigError):
            tokens.Key.kind("ES256")
        with pytest.raises(errors.ConfigError):
            tokens.Key.jwk({"kty": "EC", "kid": "k"})
        with pytest.raises(errors.ConfigError):
            tokens.Keystore([])
        twin = tokens.Symmetric(kid="k", secret=support_identity.HS_SECRET)
        with pytest.raises(errors.ConfigError, match="unique"):
            tokens.Keystore([twin, twin])

    def test_a_key_set_loads_from_a_jwks_file(self, tmp_path):
        path = tmp_path / "jwks.json"
        path.write_text(
            json.dumps(
                {
                    "keys": [
                        support_identity.SupportIdentity.rsa_jwk("k1", "rs-1"),
                        support_identity.SupportIdentity.hs_jwk("hs-1"),
                    ]
                }
            )
        )
        assert set(tokens.Keystore.read(path).keys) == {"rs-1", "hs-1"}
        with pytest.raises(errors.ConfigError):
            tokens.Keystore.read(tmp_path / "missing.json")

    def test_a_short_hs256_secret_cannot_mint(self):
        with pytest.raises(errors.ConfigError):
            tokens.Symmetric(kid="k", secret=b"short").sign({})

    def test_a_non_numeric_validity_bound_is_a_config_error(self):
        with pytest.raises(errors.ConfigError):
            tokens.Key.jwk(
                {
                    **support_identity.SupportIdentity.hs_jwk("hs-1"),
                    "exp": "soon",
                }
            )

    @pytest.mark.parametrize("document", ["[]", '"keys"', "5", "null"])
    def test_a_key_set_file_that_is_not_an_object_is_a_config_error(
        self, tmp_path, document
    ):
        path = tmp_path / "jwks.json"
        path.write_text(document)
        with pytest.raises(errors.ConfigError):
            tokens.Keystore.read(path)
