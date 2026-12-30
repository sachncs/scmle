"""Digests that identify an exact model bundle, the same way everywhere.

The bundle digest is the SHA-256 of the canonical JSON of the bundle manifest.
The manifest lists the checksum of every stored file, so the digest names the
whole bundle. A running service, a deployment spec and an attestation all quote
this one value.
"""

from collections.abc import Mapping
import hashlib
import json
import logging
import pathlib
from typing import Any
from typing import Self

from scmle.contracts import errors

logger = logging.getLogger(__name__)

MANIFEST_FILE = "model_manifest.json"


class Digest(str):
    """A `sha256:<hex>` content digest; it is the text it prints as.

    Being a `str`, a digest compares, hashes and serialises as its text, so
    every caller that quotes one keeps working with plain strings.
    """

    __slots__ = ()

    @classmethod
    def of(cls, data: bytes) -> Self:
        """Digests bytes.

        Args:
            data: The bytes to digest.

        Returns:
            `sha256:` followed by the hex SHA-256 of `data`.
        """
        return cls("sha256:" + hashlib.sha256(data).hexdigest())

    @classmethod
    def manifest(cls, manifest: Mapping[str, Any]) -> Self:
        """Digests a parsed bundle manifest.

        Args:
            manifest: The manifest as parsed from JSON.

        Returns:
            The bundle digest, the SHA-256 digest of its canonical JSON.
        """
        return cls.of(
            json.dumps(
                manifest,
                ensure_ascii=True,
                separators=(",", ":"),
                sort_keys=True,
            ).encode("utf-8")
        )

    @classmethod
    def directory(cls, directory: str | pathlib.Path) -> Self:
        """Digests a bundle directory by its manifest.

        Args:
            directory: Bundle directory containing `model_manifest.json`.

        Returns:
            The bundle digest of the manifest.

        Raises:
            ArtifactError: If the directory has no readable manifest.
        """
        path = pathlib.Path(directory) / MANIFEST_FILE
        try:
            manifest = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as error:
            logger.debug("refusing a bundle with no readable manifest")
            raise errors.ArtifactError(
                f"cannot read the bundle manifest at {path}"
            ) from error
        if not isinstance(manifest, dict):
            logger.debug("refusing a bundle manifest that is not an object")
            raise errors.ArtifactError("the bundle manifest is not an object")
        return cls.manifest(manifest)

    @classmethod
    def file(cls, path: str | pathlib.Path) -> Self:
        """Digests a file, reading it in 1 MiB chunks.

        Args:
            path: File to digest.

        Returns:
            `sha256:` followed by the hex SHA-256 of the file's bytes.
        """
        state = hashlib.sha256()
        with pathlib.Path(path).open("rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                state.update(chunk)
        return cls("sha256:" + state.hexdigest())
