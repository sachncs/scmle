"""Deterministic signing primitives shared by serializable contracts."""

from collections.abc import Mapping
import dataclasses
import hashlib
import hmac
import json
import logging
import os
import pathlib
from typing import Any

from scmle.contracts import errors

logger = logging.getLogger(__name__)

SIGNING_KEY_ENV = "SCMLE_SIGNING_KEY"
SIGNING_KEY_FILE_ENV = "SCMLE_SIGNING_KEY_FILE"
SIGNATURE_ALGORITHM = "hmac-sha256"


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Signer:
    """Signs canonical contract payloads with one HMAC key.

    Attributes:
        key: The signing key, as text (UTF-8 encoded before use) or bytes.
    """

    key: str | bytes

    @staticmethod
    def lookup(environ: Mapping[str, str]) -> str | None:
        """Returns the configured key: `SCMLE_SIGNING_KEY`, else its file.

        The file form lets a secret manager mount the key (a Kubernetes
        secret, a Secrets Manager or Secret Manager volume) so it never sits
        in an environment variable or an image.

        Args:
            environ: The environment variables.

        Returns:
            The key from the variable, else the stripped content of the file
            named by the file variable, or None when neither variable is set.

        Raises:
            ConfigError: If a variable is set but empty, the file cannot be
                read, or the file is empty. Each of these used to mean "no
                key" and left records unsigned without a word (ERR-3).
        """
        direct = environ.get(SIGNING_KEY_ENV)
        if direct is not None:
            if not direct:
                logger.debug("%s is set but empty", SIGNING_KEY_ENV)
                raise errors.ConfigError(f"{SIGNING_KEY_ENV} is set but empty")
            logger.debug("signing key read from %s", SIGNING_KEY_ENV)
            return direct
        path = environ.get(SIGNING_KEY_FILE_ENV)
        if path is None:
            logger.debug("no signing key is configured")
            return None
        if not path:
            logger.debug("%s is set but empty", SIGNING_KEY_FILE_ENV)
            raise errors.ConfigError(f"{SIGNING_KEY_FILE_ENV} is set but empty")
        try:
            text = pathlib.Path(path).read_text(encoding="utf-8").strip()
        except OSError as error:
            logger.debug(
                "cannot read the signing key file named by %s",
                SIGNING_KEY_FILE_ENV,
                exc_info=True,
            )
            raise errors.ConfigError(
                f"cannot read the signing key file named by "
                f"{SIGNING_KEY_FILE_ENV}: {error}"
            ) from error
        if not text:
            logger.debug("the signing key file %s is empty", path)
            raise errors.ConfigError(f"the signing key file {path} is empty")
        logger.debug("signing key read from the file %s", path)
        return text

    @classmethod
    def keying(cls, key: str | bytes | None) -> bytes | None:
        """Returns the explicit signing key or the configured environment key.

        Args:
            key: The explicit key, or None to use the configured one.

        Returns:
            The key as bytes (a string is UTF-8 encoded), or None if no key
            is given or configured.

        Raises:
            ValueError: If the key is empty; an empty HMAC key would sign
                with a publicly known secret, and treating it as "no key"
                left records unsigned silently (ERR-3).
            ConfigError: If the configured key is unusable (see `lookup`).
        """
        chosen = key if key is not None else cls.lookup(os.environ)
        if chosen is None:
            return None
        resolved = chosen.encode() if isinstance(chosen, str) else chosen
        if not resolved:
            logger.debug("refused an empty signing key")
            raise errors.InputError("signing key must not be empty")
        return resolved

    @staticmethod
    def canonicalise(payload: Mapping[str, Any]) -> bytes:
        """Returns the canonical JSON bytes covered by a signature.

        Args:
            payload: The payload to sign.

        Returns:
            The compact, key-sorted ASCII JSON of the payload as bytes.
        """
        return json.dumps(
            payload,
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")

    @classmethod
    def digest(cls, payload: Mapping[str, Any]) -> str:
        """Returns the SHA-256 hash of a payload's canonical JSON form.

        Args:
            payload: The JSON-ready payload (a record body, a claim, a
                question).

        Returns:
            The hex SHA-256 digest of `canonicalise(payload)`.
        """
        return hashlib.sha256(cls.canonicalise(payload)).hexdigest()

    def mac(self, payload: Mapping[str, Any]) -> str:
        """Returns an HMAC signature for a canonical contract payload.

        Args:
            payload: The payload to sign.

        Returns:
            The hex HMAC-SHA256 of the canonical payload.

        Raises:
            ValueError: If the key is empty, as text or as bytes.
        """
        resolved = self.keying(self.key)
        if resolved is None:
            logger.debug("refused an empty signing key")
            raise errors.InputError("signing key must not be empty")
        return hmac.new(
            resolved,
            self.canonicalise(payload),
            hashlib.sha256,
        ).hexdigest()
