"""Bearer-token keys: JWK keys for HS256 or RS256, key sets and revocations.

Only the standard library is used. HS256 is an HMAC (`Symmetric`); RS256 is
verified with the RSASSA-PKCS1-v1_5 check of RFC 8017 (`Rsa`: public
exponentiation and an exact comparison with the encoded digest), so only
public keys are ever needed to verify. A key is valid from `activation` to
`expires`; a retired key is rotated out by setting its `expires`. A key set
(`Keystore`) is replaced as a whole on rotation, and `Revocations` lists the
tokens, subjects and keys no longer accepted. `scmle.security.jwt`
checks a token against both.

The failure codes below name the check a token failed, for the audit log
only; the caller is never told which check failed (see
`scmle.security.access`).
"""

import abc
import base64
import binascii
from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
import hashlib
import hmac
import json
import logging
import pathlib
from typing import Any
from typing import ClassVar
from typing import Self

from scmle.contracts import errors

logger = logging.getLogger(__name__)

HS256 = "HS256"
RS256 = "RS256"
ALGORITHMS = (HS256, RS256)
MIN_RSA_BITS = 2048
MIN_HMAC_BYTES = 32
MAX_KID_LENGTH = 128
MIN_RSA_EXPONENT = 3
SHA256_DIGEST_INFO = bytes.fromhex("3031300d060960864801650304020105000420")

# Failure codes (audit reasons).
MALFORMED = "malformed"
BAD_ALGORITHM = "bad_algorithm"
UNKNOWN_KEY = "unknown_key"
KEY_NOT_YET_VALID = "key_not_yet_valid"
KEY_EXPIRED = "key_expired"
BAD_SIGNATURE = "bad_signature"
BAD_ISSUER = "bad_issuer"
BAD_AUDIENCE = "bad_audience"
EXPIRED = "expired"
NOT_YET_VALID = "not_yet_valid"
MISSING_CLAIM = "missing_claim"
REVOKED = "revoked"
REVOCATION_UNAVAILABLE = "revocation_unavailable"
WRONG_TENANT = "wrong_tenant"


class TokenError(errors.ScmleError):
    """A bearer token was refused.

    Attributes:
        reason: Short code naming the failed check (for logs and audit only).
    """

    category = "auth"

    def __init__(self, reason: str, message: str = "") -> None:
        """Initializes the error.

        Args:
            reason: One of the failure codes in this module.
            message: Optional detail, such as a claim name; it never contains
                the token. Defaults to `reason`.
        """
        super().__init__(message or reason)
        self.reason = reason


class Segment(str):
    """One base64url segment of a compact token; padding is optional."""

    __slots__ = ()

    def __new__(cls, text: object) -> Self:
        """Wraps the text of a segment.

        Args:
            text: The segment's text.

        Returns:
            The segment.

        Raises:
            TokenError: `malformed` if `text` is not a string.
        """
        if not isinstance(text, str):
            raise TokenError(MALFORMED)
        return super().__new__(cls, text)

    @classmethod
    def pack(cls, raw: bytes) -> Self:
        """Encodes bytes as an unpadded base64url segment.

        Args:
            raw: The bytes.

        Returns:
            The segment.
        """
        return cls(base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii"))

    def decode(self) -> bytes:  # type: ignore[override]
        """Decodes the segment.

        Returns:
            The decoded bytes.

        Raises:
            TokenError: If the segment is not base64url.
        """
        try:
            padded = self + "=" * (-len(self) % 4)
            return base64.urlsafe_b64decode(padded.encode("ascii"))
        except (binascii.Error, UnicodeError, ValueError) as error:
            raise TokenError(MALFORMED) from error

    def number(self) -> int:
        """Decodes the segment as a big-endian unsigned integer.

        Returns:
            The integer.

        Raises:
            TokenError: If the segment is not base64url.
        """
        return int.from_bytes(self.decode(), "big")


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Key(abc.ABC):
    """One key that may verify tokens; a subclass per algorithm.

    Each subclass registers itself under its `algorithm`, and names the JWK
    key type (`kty`) it is read from.

    Attributes:
        kinds: Each key class by the algorithm it verifies.
        algorithm: The algorithm a subclass verifies.
        kty: The JWK key type a subclass is read from.
        kid: Key id named by token headers.
        activation: Epoch seconds before which the key is not yet valid.
        expires: Epoch seconds from which the key no longer verifies.
        tenant: The one tenant whose tokens the key may verify, or None for
            a key not bound to a tenant.
    """

    kinds: ClassVar[dict[str, type["Key"]]] = {}
    algorithm: ClassVar[str]
    kty: ClassVar[str]

    kid: str
    activation: float | None = None
    expires: float | None = None
    tenant: str | None = None

    def __init_subclass__(cls, **options: Any) -> None:
        """Registers a key class under its algorithm.

        Args:
            **options: Passed on to `object.__init_subclass__`.
        """
        super().__init_subclass__(**options)
        Key.kinds[cls.algorithm] = cls

    def __post_init__(self) -> None:
        """Validates the key id, tenant and key material.

        Raises:
            ConfigError: If the `kid` is empty or over 128 characters, the
                tenant is given but is not a non-empty string, or the key
                material is too weak (`check`).
        """
        if not self.kid or len(self.kid) > MAX_KID_LENGTH:
            raise errors.ConfigError("a key needs a kid of 1-128 characters")
        bound: object = self.tenant
        if bound is not None and (not isinstance(bound, str) or not bound):
            raise errors.ConfigError(
                "a key's tenant must be a non-empty string"
            )
        self.check()

    @classmethod
    def kind(cls, algorithm: object) -> type["Key"]:
        """Looks up the key class of an algorithm.

        Args:
            algorithm: The algorithm's name, such as a token header's `alg`.

        Returns:
            The key class verifying it.

        Raises:
            ConfigError: If no key class verifies `algorithm`.
        """
        found = cls.kinds.get(algorithm) if isinstance(algorithm, str) else None
        if found is None:
            raise errors.ConfigError(
                f"algorithm must be one of {ALGORITHMS}, not {algorithm!r}"
            )
        return found

    @staticmethod
    def instant(value: Any) -> float | None:
        """Converts a validity bound to a float unless it is absent.

        Args:
            value: A number or None.

        Returns:
            The float, or None when `value` is None.

        Raises:
            ValueError: If `value` is not a number.
            TypeError: If `value` cannot be converted to a float.
        """
        return None if value is None else float(value)

    @classmethod
    def jwk(cls, entry: Mapping[str, Any]) -> "Key":
        """Builds a key from a JWK object.

        `kty` `oct` (field `k`) gives HS256, `RSA` (fields `n`, `e`) gives
        RS256. The extension fields `nbf` and `exp` (epoch seconds) bound the
        key's validity, and `tenant` binds it to one tenant.

        Args:
            entry: The JWK object.

        Returns:
            The key.

        Raises:
            ConfigError: If the entry lacks `kid` or `kty`, a key field is
                missing or not base64url, the type is neither `oct` nor `RSA`,
                a non-numeric `nbf` or `exp`, a `tenant` that is not a
                non-empty string, or the key is too weak.
        """
        try:
            kid = str(entry["kid"])
            kind = entry["kty"]
            window: dict[str, Any] = {
                "activation": cls.instant(entry.get("nbf")),
                "expires": cls.instant(entry.get("exp")),
                "tenant": entry.get("tenant"),
            }
            for member in cls.kinds.values():
                if member.kty == kind:
                    return member(kid=kid, **member.material(entry), **window)
        except (KeyError, TypeError, ValueError, TokenError) as error:
            raise errors.ConfigError("malformed JWK entry") from error
        raise errors.ConfigError(f"unsupported JWK type {kind!r}")

    @classmethod
    @abc.abstractmethod
    def material(cls, entry: Mapping[str, Any]) -> dict[str, Any]:
        """Reads the key material of a JWK object.

        Args:
            entry: The JWK object.

        Returns:
            The key material fields of this key class.

        Raises:
            KeyError: If a key field is missing.
            TokenError: If a key field is not base64url.
        """

    @abc.abstractmethod
    def check(self) -> None:
        """Refuses key material too weak to verify tokens.

        Raises:
            ConfigError: If the key material is too weak.
        """

    @abc.abstractmethod
    def verify(self, signing: bytes, signature: bytes) -> bool:
        """Checks a signature.

        Args:
            signing: The signed bytes (`header.payload`).
            signature: The signature bytes.

        Returns:
            True if `signature` is valid for `signing` under this key.
        """

    def validate(self, now: float) -> None:
        """Raises if the key is outside its validity window.

        Args:
            now: Epoch seconds.

        Raises:
            TokenError: `key_not_yet_valid` before `activation`, `key_expired`
                from `expires` on.
        """
        if self.activation is not None and now < self.activation:
            raise TokenError(KEY_NOT_YET_VALID)
        if self.expires is not None and now >= self.expires:
            raise TokenError(KEY_EXPIRED)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Symmetric(Key):
    """An HS256 key: an HMAC-SHA256 secret, read from a JWK of type `oct`.

    Attributes:
        secret: The HMAC secret.
    """

    algorithm: ClassVar[str] = HS256
    kty: ClassVar[str] = "oct"

    secret: bytes

    @classmethod
    def material(cls, entry: Mapping[str, Any]) -> dict[str, Any]:
        """Reads the secret (field `k`) of a JWK object.

        Args:
            entry: The JWK object.

        Returns:
            The `secret` field.

        Raises:
            KeyError: If `k` is missing.
            TokenError: If `k` is not base64url.
        """
        return {"secret": Segment(entry["k"]).decode()}

    def check(self) -> None:
        """Refuses a secret shorter than `MIN_HMAC_BYTES`.

        Raises:
            ConfigError: If the secret is under 32 bytes.
        """
        if len(self.secret) < MIN_HMAC_BYTES:
            raise errors.ConfigError(
                f"an HS256 secret needs at least {MIN_HMAC_BYTES} bytes"
            )

    def verify(self, signing: bytes, signature: bytes) -> bool:
        """Checks an HMAC-SHA256 signature in constant time.

        Args:
            signing: The signed bytes (`header.payload`).
            signature: The signature bytes.

        Returns:
            True if `signature` is valid for `signing` under this key.
        """
        expected = hmac.new(self.secret, signing, "sha256").digest()
        return hmac.compare_digest(expected, signature)

    def sign(self, claims: Mapping[str, Any]) -> str:
        """Mints an HS256 token (for the local demo and for tests).

        Args:
            claims: The claims.

        Returns:
            The compact JWT, its header naming this key's `kid`.
        """
        header = {"alg": HS256, "typ": "JWT", "kid": self.kid}
        body = ".".join(
            Segment.pack(json.dumps(part, sort_keys=True).encode())
            for part in (header, dict(claims))
        )
        signature = hmac.new(self.secret, body.encode("ascii"), "sha256")
        return f"{body}.{Segment.pack(signature.digest())}"


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Rsa(Key):
    """An RS256 public key, read from a JWK of type `RSA`.

    Attributes:
        modulus: The RSA modulus.
        exponent: The RSA public exponent.
    """

    algorithm: ClassVar[str] = RS256
    kty: ClassVar[str] = "RSA"

    modulus: int
    exponent: int

    @classmethod
    def material(cls, entry: Mapping[str, Any]) -> dict[str, Any]:
        """Reads the modulus (field `n`) and exponent (`e`) of a JWK object.

        Args:
            entry: The JWK object.

        Returns:
            The `modulus` and `exponent` fields.

        Raises:
            KeyError: If `n` or `e` is missing.
            TokenError: If `n` or `e` is not base64url.
        """
        return {
            "modulus": Segment(entry["n"]).number(),
            "exponent": Segment(entry["e"]).number(),
        }

    def check(self) -> None:
        """Refuses a short modulus or a weak exponent.

        Raises:
            ConfigError: If the modulus is under 2048 bits, or the exponent
                is even or below 3.
        """
        if self.modulus.bit_length() < MIN_RSA_BITS:
            raise errors.ConfigError(
                f"an RS256 modulus needs at least {MIN_RSA_BITS} bits"
            )
        if self.exponent < MIN_RSA_EXPONENT or self.exponent % 2 == 0:
            raise errors.ConfigError("the RSA exponent must be odd, >= 3")

    def verify(self, signing: bytes, signature: bytes) -> bool:
        """Checks an RSASSA-PKCS1-v1_5 SHA-256 signature (RFC 8017).

        Args:
            signing: The signed bytes (`header.payload`).
            signature: The signature bytes.

        Returns:
            True if `signature` is valid for `signing` under this key.
        """
        width = (self.modulus.bit_length() + 7) // 8
        if len(signature) != width:
            return False
        value = int.from_bytes(signature, "big")
        if value >= self.modulus:
            return False
        recovered = pow(value, self.exponent, self.modulus).to_bytes(
            width, "big"
        )
        digest = hashlib.sha256(signing).digest()
        padding = b"\xff" * (width - len(SHA256_DIGEST_INFO) - 32 - 3)
        expected = b"\x00\x01" + padding + b"\x00" + SHA256_DIGEST_INFO + digest
        return hmac.compare_digest(recovered, expected)


class Keystore:
    """The keys currently trusted, by `kid`; replaced as a whole on rotation.

    Attributes:
        keys: The trusted keys by `kid`.
    """

    def __init__(self, keys: Sequence[Key]) -> None:
        """Initializes the set.

        Args:
            keys: The keys; `kid` values must be unique.

        Raises:
            ConfigError: If a `kid` repeats or there is no key.
        """
        if not keys:
            raise errors.ConfigError("a key set needs at least one key")
        by_kid = {key.kid: key for key in keys}
        if len(by_kid) != len(keys):
            raise errors.ConfigError("kid values must be unique")
        self.keys = by_kid

    @classmethod
    def jwks(cls, document: Mapping[str, Any]) -> Self:
        """Builds a set from a JWKS document (`{"keys": [...]}`).

        Args:
            document: The parsed JWKS document.

        Returns:
            The key set.

        Raises:
            ConfigError: If the document is not an object with a `keys`
                list. A malformed entry is refused with the same error.
        """
        parsed: object = document  # may be any parsed JSON value
        entries = parsed.get("keys") if isinstance(parsed, Mapping) else None
        if not isinstance(entries, list):
            raise errors.ConfigError("a JWKS document needs a keys list")
        return cls([Key.jwk(entry) for entry in entries])

    @classmethod
    def read(cls, path: str | pathlib.Path) -> Self:
        """Reads a JWKS file.

        Args:
            path: The file.

        Returns:
            The key set.

        Raises:
            ConfigError: If the file is unreadable, is not JSON, or holds no
                valid `keys` list (a JSON document that is not an object
                has none).
        """
        try:
            text = pathlib.Path(path).read_text(encoding="utf-8")
            return cls.jwks(json.loads(text))
        except (OSError, ValueError) as error:
            raise errors.ConfigError(f"cannot read key set {path}") from error

    def get(self, kid: str) -> Key:
        """Looks up the key with this id.

        Args:
            kid: The key id.

        Returns:
            The key.

        Raises:
            TokenError: If no such key is trusted.
        """
        key = self.keys.get(kid)
        if key is None:
            raise TokenError(UNKNOWN_KEY)
        return key


class Revocations:
    """Tokens (`jti`), subjects and keys (`kid`) that are no longer accepted.

    Attributes:
        tokens: Revoked `jti` values.
        subjects: Revoked `sub` values.
        keys: Revoked `kid` values.
    """

    def __init__(
        self,
        tokens: Sequence[str] = (),
        subjects: Sequence[str] = (),
        keys: Sequence[str] = (),
    ) -> None:
        """Initializes the list.

        Args:
            tokens: Revoked `jti` values.
            subjects: Revoked `sub` values (every token of the subject).
            keys: Revoked `kid` values (every token the key signed).
        """
        self.tokens = set(tokens)
        self.subjects = set(subjects)
        self.keys = set(keys)

    @classmethod
    def read(cls, path: str | pathlib.Path) -> Self:
        """Reads `{"tokens": [], "subjects": [], "key_ids": []}`.

        Args:
            path: The file.

        Returns:
            The list.

        Raises:
            ConfigError: If the file is unreadable or malformed.
        """
        try:
            document = json.loads(pathlib.Path(path).read_text("utf-8"))
            return cls.decode(document)
        except (OSError, ValueError, errors.ConfigError) as error:
            raise errors.ConfigError(
                f"cannot read revocations {path}"
            ) from error

    @classmethod
    def decode(cls, document: Any) -> Self:
        """Builds a list from a parsed revocation document.

        Args:
            document: The parsed JSON; an object with optional `tokens`,
                `subjects` and `key_ids`.

        Returns:
            The list.

        Raises:
            ConfigError: If the document is not an object.
        """
        if not isinstance(document, dict):
            raise errors.ConfigError("the revocation list is not an object")
        return cls(
            document.get("tokens", ()),
            document.get("subjects", ()),
            document.get("key_ids", ()),
        )

    def revokes(
        self, header: Mapping[str, Any], claims: Mapping[str, Any]
    ) -> bool:
        """Reports whether the token is revoked.

        Args:
            header: The token's header.
            claims: The token's claims.

        Returns:
            True if its `kid` or `sub` is revoked, or its `jti` is.
        """
        return (
            header.get("kid") in self.keys
            or claims.get("sub") in self.subjects
            or (claims.get("jti") is not None and claims["jti"] in self.tokens)
        )
