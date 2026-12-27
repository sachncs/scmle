"""Authenticated envelopes for pickled model payloads (SEC-1, SEC-2).

Unpickling executes code, so a payload is unpickled only after it is
authenticated. An envelope is a magic line, one JSON header line and the raw
payload bytes. The header holds the caller's metadata, the payload's SHA-256
and an HMAC over both, made with the signing key (`signing.Signer.keying`).
`Envelope.read` parses the header without executing anything, checks the
digest and the HMAC, and returns the payload bytes for the caller to
unpickle. An envelope without an HMAC, or one read with no key, is refused
unless the caller vouches for its source with `trusted=True`, the same rule
bundles follow. Vouching covers a missing signature only: a signature that
cannot be checked, because no key is set, may be an invalid one, so it is
refused like one, trusted or not (`Trust.admit`). Vouching is refused
outright in production (`Trust.vouch`), and every envelope and package read
goes through `Envelope.read` or `Manifest.check`, so that rule lives here
once. A package payload is read once (`Manifest.fetch`): the bytes whose
digest is checked are the bytes the caller unpickles, so a file swapped
between the check and the load is never run (SEC-13).
"""

from collections.abc import Iterator
from collections.abc import Mapping
import dataclasses
import hashlib
import hmac
import json
import logging
import os
import pathlib
from typing import Any

from scmle import durability
from scmle.contracts import errors
from scmle.contracts import signing

logger = logging.getLogger(__name__)

MAGIC = b"SCMLE-ENVELOPE 1\n"
LIMIT = 1 << 20
ENVIRONMENT = "SCMLE_ENV"
PRODUCTION = "production"


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Trust:
    """The HMAC key a file is signed or checked with, and the caller's vouching.

    Attributes:
        key: The HMAC key, or None when none is given or configured.
        trusted: Whether the caller vouches for an unsigned file.
    """

    key: bytes | None = None
    trusted: bool = False

    @classmethod
    def configure(
        cls, signing_key: str | bytes | None = None, trusted: bool = False
    ) -> "Trust":
        """Resolves the key, refusing `trusted=True` in production first.

        Args:
            signing_key: HMAC key; the configured key is used when None.
            trusted: Whether the caller vouches for an unsigned file.

        Returns:
            The trust.

        Raises:
            ArtifactError: If `trusted` is true and `$SCMLE_ENV` is
                `production`.
        """
        cls(trusted=trusted).vouch()
        return cls(key=signing.Signer.keying(signing_key), trusted=trusted)

    def vouch(self) -> None:
        """Refuses `trusted=True` in production, as `Bundle.load` does (SEC-1).

        Vouching skips authentication, and unpickling executes code, so
        production accepts only signed checkpoints and packages.

        Raises:
            ArtifactError: If `trusted` is true and `$SCMLE_ENV` is
                `production`.
        """
        if self.trusted and os.environ.get(ENVIRONMENT, "").strip().lower() == (
            PRODUCTION
        ):
            logger.error("refused trusted loading in production")
            raise errors.ArtifactError(
                f"trusted loading is refused when {ENVIRONMENT}={PRODUCTION}: "
                "sign the file and verify it with the signing key"
            )

    def mac(self, body: Mapping[str, Any]) -> str | None:
        """HMAC-SHA256 of the canonical JSON of a header or manifest body.

        An envelope header's own `mac` field is never covered.

        Args:
            body: The signed fields.

        Returns:
            The hex HMAC, or None when there is no key.
        """
        if self.key is None:
            return None
        covered = {k: v for k, v in body.items() if k != "mac"}
        return hmac.new(
            self.key, signing.Signer.canonicalise(covered), hashlib.sha256
        ).hexdigest()

    def verify(
        self,
        where: str | pathlib.Path,
        signature: object,
        body: Mapping[str, Any],
    ) -> None:
        """Refuses a file unless its signature verifies or it is admitted.

        Args:
            where: The file or package, for messages.
            signature: The signature the file carries, if any.
            body: The signed fields.

        Raises:
            ArtifactError: If the signature does not verify, or `admit`
                refuses the file.
        """
        expected = self.mac(body)
        signed = isinstance(signature, str)
        if signed and expected is not None:
            if not hmac.compare_digest(str(signature), expected):
                logger.error(
                    "%s carries a signature that does not verify", where
                )
                raise errors.ArtifactError(
                    f"{where} is not authentic: its signature does not verify"
                )
            return
        self.admit(where, signed)

    def admit(self, where: str | pathlib.Path, signed: bool) -> None:
        """Decides on a file whose signature was not checked (SEC-1).

        `trusted` vouches for a missing signature only. A signature that
        cannot be checked, because no key is set, may be an invalid one, so
        it is refused like one, trusted or not, as `Bundle.load` refuses it.

        Args:
            where: The file or package, for messages.
            signed: Whether it carries a signature.

        Raises:
            ArtifactError: If it is signed (no key is set to check it), or
                unsigned and `trusted` is false.
        """
        if signed:
            logger.error("%s is signed but no key is set to verify it", where)
            raise errors.ArtifactError(
                f"refusing to load {where}: it is signed but no key is set to "
                "verify it, and trusted=True vouches for a missing signature, "
                "never for one that may be invalid. Set "
                f"${signing.SIGNING_KEY_ENV} or pass signing_key."
            )
        if not self.trusted:
            logger.error("%s is unsigned and not vouched for", where)
            raise errors.ArtifactError(
                f"refusing to load {where}: it is pickle-based and loading "
                f"executes code, and it is not signed. Set "
                f"${signing.SIGNING_KEY_ENV}, or pass trusted=True if you "
                "trust its source."
            )
        logger.info("admitting the unsigned %s the caller vouches for", where)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Envelope:
    """A pickled payload and its metadata, as one envelope file holds them.

    It unpacks as `meta, payload`, the positions the static deserialisation
    check (`scmle.security.deserialisation.READERS`) reads the bytes from.

    Attributes:
        meta: JSON-ready metadata stored in the header.
        payload: The pickled bytes.
    """

    meta: Mapping[str, Any]
    payload: bytes

    def __iter__(self) -> Iterator[Any]:
        """Yields the metadata, then the payload bytes.

        Yields:
            The metadata mapping, then the payload bytes.
        """
        yield self.meta
        yield self.payload

    def seal(
        self, path: str | pathlib.Path, signing_key: str | bytes | None = None
    ) -> pathlib.Path:
        """Writes the envelope atomically, signed when a key is available.

        Args:
            path: Destination file; missing parent folders are created.
            signing_key: HMAC key; the configured key is used when None. With
                no key at all the envelope is unsigned and can be read only
                with `trusted=True`.

        Returns:
            The path written.
        """
        trust = Trust.configure(signing_key)
        header: dict[str, Mapping[str, Any] | str | None] = {
            "meta": dict(self.meta),
            "sha256": hashlib.sha256(self.payload).hexdigest(),
        }
        header["mac"] = trust.mac(header)
        line = json.dumps(header, sort_keys=True).encode("utf-8") + b"\n"
        destination = pathlib.Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        durability.disk.write(destination, MAGIC + line + self.payload)
        logger.debug(
            "sealed %s, signed: %s", destination, header["mac"] is not None
        )
        return destination

    @classmethod
    def read(
        cls,
        path: str | pathlib.Path,
        signing_key: str | bytes | None = None,
        trusted: bool = False,
    ) -> "Envelope":
        """Reads and authenticates an envelope; nothing is unpickled here.

        Args:
            path: The envelope file.
            signing_key: HMAC key; the configured key is used when None.
            trusted: Whether the caller vouches for an unsigned envelope.

        Returns:
            The metadata and the payload bytes, safe for the caller to
            unpickle.

        Raises:
            InputError: If the file is not an envelope, its header is
                malformed or the payload does not match its digest.
            ArtifactError: If the envelope is unsigned and `trusted` is
                false, or it is signed and no key is available (trusted or
                not), or its HMAC does not verify, or `trusted` is true in
                production.
        """
        Trust(trusted=trusted).vouch()
        data = pathlib.Path(path).read_bytes()
        if not data.startswith(MAGIC):
            logger.debug("%s is not an envelope", path)
            raise errors.InputError(f"{path} is not an scmle envelope")
        end = data.find(b"\n", len(MAGIC), len(MAGIC) + LIMIT)
        if end < 0:
            logger.debug("%s has no envelope header", path)
            raise errors.InputError(f"{path} has no envelope header")
        try:
            header = json.loads(data[len(MAGIC) : end])
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            logger.debug(
                "%s has a malformed envelope header", path, exc_info=True
            )
            raise errors.InputError(
                f"{path} has a malformed envelope header"
            ) from error
        if not isinstance(header, dict) or not isinstance(
            header.get("meta"), dict
        ):
            logger.debug("%s has a malformed envelope header", path)
            raise errors.InputError(f"{path} has a malformed envelope header")
        payload = data[end + 1 :]
        digest = str(header.get("sha256", ""))
        if not hmac.compare_digest(hashlib.sha256(payload).hexdigest(), digest):
            logger.debug("%s does not match its digest", path)
            raise errors.InputError(f"{path} does not match its digest")
        trust = Trust.configure(signing_key, trusted)
        trust.verify(path, header.get("mac"), header)
        return cls(meta=dict(header["meta"]), payload=payload)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Manifest:
    """A package manifest, which records its payload's digest.

    Attributes:
        content: The JSON-ready manifest, with its `signature` if it has one.
    """

    content: Mapping[str, Any]

    def body(self) -> dict[str, Any]:
        """The signed fields: the manifest without its `signature`.

        Returns:
            A copy of the manifest without `signature`.
        """
        return {k: v for k, v in self.content.items() if k != "signature"}

    def sign(self, signing_key: str | bytes | None = None) -> dict[str, Any]:
        """Signs the manifest; any `signature` it has is replaced.

        Args:
            signing_key: HMAC key; the configured key is used when None.

        Returns:
            The manifest with `signature` set to the HMAC of the rest, or
            None when no key is available (the package then loads only when
            trusted).
        """
        body = self.body()
        return {**body, "signature": Trust.configure(signing_key).mac(body)}

    def check(
        self,
        where: str | pathlib.Path,
        signing_key: str | bytes | None = None,
        trusted: bool = False,
    ) -> None:
        """Refuses to go on to unpickle unless the manifest is authentic.

        Call before loading the payload, then read the payload with `fetch`
        against the digest the authenticated manifest records.

        Args:
            where: The package, for messages.
            signing_key: HMAC key; the configured key is used when None.
            trusted: Whether the caller vouches for an unsigned package.

        Raises:
            ArtifactError: If the manifest's signature does not verify, or it
                is signed and no key is set (trusted or not), or it is
                unsigned and `trusted` is false, or `trusted` is true in
                production.
        """
        trust = Trust.configure(signing_key, trusted)
        trust.verify(where, self.content.get("signature"), self.body())

    @staticmethod
    def fetch(path: str | pathlib.Path, digest: object) -> bytes:
        """Reads a package payload once and checks it against its digest.

        The caller unpickles the returned bytes (`io.BytesIO`), never the
        file, so what is checked is what is loaded.

        Args:
            path: The payload file.
            digest: The SHA-256 hex digest the (authenticated) manifest
                records.

        Returns:
            The payload bytes.

        Raises:
            InputError: If the bytes do not match `digest`.
        """
        data = pathlib.Path(path).read_bytes()
        if not isinstance(digest, str) or not hmac.compare_digest(
            hashlib.sha256(data).hexdigest(), digest
        ):
            logger.debug("%s does not match its digest", path)
            raise errors.InputError(f"{path} does not match its digest")
        return data
