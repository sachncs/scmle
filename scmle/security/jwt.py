"""Bearer-token verification: a compact JWT checked against a key set.

`Verifier.verify` refuses a token unless every one of these holds:

* the header names an allowed algorithm (never `none`) and a `kid`;
* the `kid` names a key in the key set, the key's algorithm equals the
  header's (no algorithm confusion) and the key is inside its validity window
  (`not_before` to `expires`); a retired key is rotated out by setting its
  `expires`, so tokens signed with it stop verifying then;
* the signature is correct;
* `iss` and `aud` match, `sub` is present, `exp` is in the future and `nbf` /
  `iat` are not in the future (a small leeway is allowed);
* the token, its `jti` or its subject is not revoked;
* a key bound to a tenant (the JWK field `tenant`) verifies only tokens
  whose tenant claim names that tenant, so a token cannot be carried from
  one tenant to another even where a key was wrongly shared.

The failure reason is a short code (`scmle.security.tokens`) for the audit
log; the caller is never told which check failed (see
`scmle.security.access`).
"""

from collections.abc import Callable
from collections.abc import Mapping
import dataclasses
import json
import logging
import time
from typing import Any

from scmle.contracts import errors
from scmle.security import tokens

logger = logging.getLogger(__name__)

LIMIT = 8192  # the longest token accepted, in characters
PARTS = 3  # header, payload and signature
LEEWAY = 30.0  # clock skew tolerated on `exp`, `nbf` and `iat`, in seconds


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Claims:
    """The claims of a token whose signature is valid.

    Attributes:
        mapping: The decoded claims object.
    """

    mapping: Mapping[str, Any]

    def number(self, name: str) -> float | None:
        """Reads an optional numeric claim.

        Args:
            name: The claim name.

        Returns:
            The claim as a float, or None if absent.

        Raises:
            TokenError: `malformed` if the claim is not a number.
        """
        if name not in self.mapping:
            return None
        value = self.mapping[name]
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise tokens.TokenError(tokens.MALFORMED, name)
        return float(value)

    def scopes(self) -> frozenset[str]:
        """Collects scopes from `scope` (space separated) or `scp` (list).

        Returns:
            The union of both; empty if neither is present.
        """
        found: set[str] = set()
        text = self.mapping.get("scope")
        if isinstance(text, str):
            found.update(text.split())
        listed = self.mapping.get("scp")
        if isinstance(listed, list):
            found.update(item for item in listed if isinstance(item, str))
        return frozenset(found)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Principal:
    """A verified caller.

    Attributes:
        subject: The token's `sub`.
        tenant: The token's tenant claim if it is a non-empty string, else
            None.
        scopes: Granted scopes.
        token: The token's `jti`, or None.
        key_id: The key that verified it.
        expires: Token expiry, epoch seconds.
    """

    subject: str
    tenant: str | None
    scopes: frozenset[str]
    token: str | None
    key_id: str
    expires: float


class Verifier:
    """Verifies bearer tokens against a key set and a revocation list.

    Attributes:
        keys: Trusted keys; replace to rotate.
        issuer: Required `iss`.
        audience: Required member of `aud`.
        revocations: A list, a callable returning the current list, or None.
        claim: Name of the tenant claim.
        leeway: Clock skew tolerated, in seconds.
        clock: Source of epoch seconds.
    """

    def __init__(
        self,
        keys: tokens.Keystore,
        issuer: str,
        audience: str,
        *,
        revocations: (
            tokens.Revocations | Callable[[], tokens.Revocations] | None
        ) = None,
        claim: str = "tenant",
        leeway: float = LEEWAY,
        clock: Callable[[], float] = time.time,
    ) -> None:
        """Initializes the verifier.

        Args:
            keys: Trusted keys. Replace `keys` to rotate.
            issuer: Required `iss`.
            audience: Required member of `aud`.
            revocations: A list, or a callable returning the current list
                (so a file can be re-read).
            claim: Name of the tenant claim.
            leeway: Clock skew tolerated on `exp`, `nbf`, `iat`.
            clock: Source of epoch seconds (injectable for tests).

        Raises:
            ConfigError: If issuer or audience is empty or leeway negative.
        """
        if not issuer or not audience or leeway < 0:
            raise errors.ConfigError(
                "issuer and audience are required; leeway cannot be negative"
            )
        self.keys = keys
        self.issuer = issuer
        self.audience = audience
        self.revocations = revocations
        self.claim = claim
        self.leeway = leeway
        self.clock = clock

    def denylist(self) -> tokens.Revocations | None:
        """Returns the revocation list now in force.

        Returns:
            The list, or None if no revocations are configured.

        Raises:
            TokenError: `revocation_unavailable` if the callable raises
                `ConfigError`.
        """
        if callable(self.revocations):
            try:
                return self.revocations()
            except errors.ConfigError as error:
                raise tokens.TokenError(
                    tokens.REVOCATION_UNAVAILABLE
                ) from error
        return self.revocations

    def verify(self, token: str) -> Principal:
        """Verifies a token.

        Args:
            token: The compact JWT, without the `Bearer ` prefix.

        Returns:
            The verified caller.

        Raises:
            TokenError: If any check fails; `reason` names it.
        """
        if not token or len(token) > LIMIT:
            raise tokens.TokenError(tokens.MALFORMED)
        parts = token.split(".")
        if len(parts) != PARTS or not all(parts):
            raise tokens.TokenError(tokens.MALFORMED)
        header = self.parse(parts[0])
        kid = header.get("kid")
        try:
            kind = tokens.Key.kind(header.get("alg"))
        except errors.ConfigError as error:
            raise tokens.TokenError(tokens.BAD_ALGORITHM) from error
        if not isinstance(kid, str) or not kid:
            raise tokens.TokenError(tokens.UNKNOWN_KEY)
        key = self.keys.get(kid)
        if key.algorithm != kind.algorithm:
            raise tokens.TokenError(tokens.BAD_ALGORITHM)
        now = self.clock()
        key.validate(now)
        signing = f"{parts[0]}.{parts[1]}".encode("ascii", "replace")
        if not key.verify(signing, tokens.Segment(parts[2]).decode()):
            raise tokens.TokenError(tokens.BAD_SIGNATURE)
        claims = self.parse(parts[1])
        return self.admit(header, claims, key, now)

    def parse(self, segment: str) -> dict[str, Any]:
        """Parses a JSON object from a base64url segment.

        Args:
            segment: A token segment.

        Returns:
            The JSON object.

        Raises:
            TokenError: `malformed` if the segment is not a JSON object.
        """
        try:
            value = json.loads(tokens.Segment(segment).decode())
        except (ValueError, UnicodeError) as error:
            raise tokens.TokenError(tokens.MALFORMED) from error
        if not isinstance(value, dict):
            raise tokens.TokenError(tokens.MALFORMED)
        return value

    def admit(
        self,
        header: Mapping[str, Any],
        claims: Mapping[str, Any],
        key: tokens.Key,
        now: float,
    ) -> Principal:
        """Checks the claims of a token whose signature is valid.

        The checks run in order: issuer, audience, subject, expiry, `nbf` and
        `iat`, then revocation.

        Args:
            header: The token's header.
            claims: The token's claims.
            key: The key that verified the signature.
            now: Epoch seconds.

        Returns:
            The verified caller.

        Raises:
            TokenError: If the issuer or audience differs, `sub` or `exp` is
                missing, `exp`, `nbf` or `iat` is not a number, the token is
                expired or not yet valid, it is revoked, the revocation list
                is unavailable, or the key is bound to a tenant the token
                does not name.
        """
        if claims.get("iss") != self.issuer:
            raise tokens.TokenError(tokens.BAD_ISSUER)
        audience = claims.get("aud")
        audiences = [audience] if isinstance(audience, str) else audience
        if not isinstance(audiences, list) or self.audience not in audiences:
            raise tokens.TokenError(tokens.BAD_AUDIENCE)
        subject = claims.get("sub")
        if not isinstance(subject, str) or not subject:
            raise tokens.TokenError(tokens.MISSING_CLAIM, "sub")
        facts = Claims(mapping=claims)
        expiry = facts.number("exp")
        if expiry is None:
            raise tokens.TokenError(tokens.MISSING_CLAIM, "exp")
        if now >= expiry + self.leeway:
            raise tokens.TokenError(tokens.EXPIRED)
        for name in ("nbf", "iat"):
            value = facts.number(name)
            if value is not None and value > now + self.leeway:
                raise tokens.TokenError(tokens.NOT_YET_VALID, name)
        revocations = self.denylist()
        if revocations is not None and revocations.revokes(header, claims):
            raise tokens.TokenError(tokens.REVOKED)
        claimed = claims.get(self.claim)
        tenant = claimed if isinstance(claimed, str) and claimed else None
        if key.tenant is not None and tenant != key.tenant:
            raise tokens.TokenError(tokens.WRONG_TENANT)
        return Principal(
            subject=subject,
            tenant=tenant,
            scopes=facts.scopes(),
            token=str(claims["jti"]) if "jti" in claims else None,
            key_id=key.kid,
            expires=float(expiry),
        )
