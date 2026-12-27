"""The HMAC signature of a bundle's manifest."""

import dataclasses
import hashlib
import hmac
import json
import logging
import pathlib

from scmle.artifacts.bundle import layout
from scmle.contracts import errors
from scmle.contracts import signing

SIGNATURE_FILE = "signature.json"
SIGNATURE_ALGORITHM = "hmac-sha256"

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Signature:
    """The HMAC-SHA256 signature of a manifest under one key.

    Attributes:
        key: The HMAC key.
    """

    key: bytes

    def sign(self, text: bytes) -> str:
        """Computes the HMAC-SHA256 of the manifest.

        The manifest carries the checksum of every stored file.

        Args:
            text: The manifest text as bytes.

        Returns:
            The hex digest.
        """
        return hmac.new(self.key, text, hashlib.sha256).hexdigest()

    def encode(self, text: bytes) -> dict[str, str]:
        """Returns the `signature.json` record of a manifest.

        Args:
            text: The manifest text as bytes.

        Returns:
            The algorithm and the hex digest.
        """
        return {"algorithm": SIGNATURE_ALGORITHM, "signature": self.sign(text)}

    @classmethod
    def verify(
        cls,
        root: pathlib.Path,
        secret: str | bytes | None,
        text: bytes | None = None,
    ) -> bool:
        """Checks the manifest signature of a bundle directory.

        A missing manifest surfaces as the `OSError` of reading it, not as an
        `ArtifactError`. A caller that goes on to trust the manifest passes
        the bytes it parsed as `text`, so the signature covers exactly those
        bytes and not a file that may have been replaced since.

        Args:
            root: Bundle directory.
            secret: HMAC key (defaults to the environment).
            text: The manifest bytes to check; None reads the manifest file.

        Returns:
            True when a signature exists and verifies; False when the bundle
            is unsigned or no key is available.

        Raises:
            ArtifactError: If a signature exists but is unreadable, uses an
                unsupported algorithm or does not verify.
        """
        path = root / SIGNATURE_FILE
        key = signing.Signer.keying(secret)
        if not path.exists() or key is None:
            return False
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
            algorithm = record.get("algorithm")
            recorded = record.get("signature", "")
        except (
            OSError,
            UnicodeError,
            json.JSONDecodeError,
            AttributeError,
        ) as error:
            raise errors.ArtifactError(
                "invalid bundle signature metadata"
            ) from error
        if algorithm != SIGNATURE_ALGORITHM:
            raise errors.ArtifactError(
                f"unsupported bundle signature algorithm {algorithm!r}"
            )
        if text is None:
            text = (root / layout.MANIFEST_FILE).read_bytes()
        expected = cls(key=key).sign(text)
        if not hmac.compare_digest(recorded, expected):
            logger.debug("bundle signature did not verify")
            raise errors.ArtifactError(
                "bundle signature is invalid: the bundle was modified or "
                "signed with a different key"
            )
        return True
