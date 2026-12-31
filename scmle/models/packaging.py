"""Verified packages of a fitted modality classifier.

The document and image models save and load the same package: a joblib
payload beside a signed manifest that records its digest, written atomically
and authenticated before anything is unpickled.
"""

import hashlib
import io
import json
import logging
import os
import pathlib
import shutil
import tempfile
from typing import Any
from typing import ClassVar
from typing import Self
from typing import TYPE_CHECKING

import joblib

from scmle import durability
from scmle import envelope
from scmle.contracts import errors

if TYPE_CHECKING:
    import abc

logger = logging.getLogger(__name__)


class Archive:
    """Saves and loads a fitted modality estimator as a verified package.

    A modality's archive mixes this class in ahead of its estimator, which
    supplies `preflight`, `digest` and `config`, and names its kind.

    Attributes:
        noun: The modality, as the messages and logs name it.
        layout: The package layout version `save` writes and `load`
            accepts.
        record: The modality's package identity record.
    """

    noun: ClassVar[str]
    layout: ClassVar[int]
    record: ClassVar[type[Any]]
    config: Any
    preflight: Any

    if TYPE_CHECKING:
        # Declared for the type checker only: at run time the estimator
        # mixed in after this class supplies the property.
        @property
        @abc.abstractmethod
        def digest(self) -> str:
            """The digest of the fitted estimator."""

    def save(
        self,
        path: str | pathlib.Path,
        signing_key: str | bytes | None = None,
    ) -> Any:
        """Atomically saves this fitted classifier as a verified package.

        Args:
            path: Directory to create; it must not exist yet.
            signing_key: HMAC key for the manifest, which records the
                payload digest; the configured key is used when None. An
                unsigned package loads only with `trusted=True` (SEC-2).

        Returns:
            The package path and the digest of its model payload.

        Raises:
            FileExistsError: If `path` already exists.
        """
        self.preflight()
        target = pathlib.Path(path).expanduser()
        if target.exists():
            raise FileExistsError(f"model package already exists: {target}")
        target.parent.mkdir(parents=True, exist_ok=True)
        staging: pathlib.Path | None = None
        try:
            staging = pathlib.Path(
                tempfile.mkdtemp(
                    dir=target.parent,
                    prefix=f".{target.name}.",
                )
            )
            model = staging / "model.joblib"
            joblib.dump(self, model, compress=3)
            durability.disk.sync(model)
            manifest = {
                "schema_version": self.layout,
                "model_path": "model.joblib",
                "artifact_digest": self.checksum(model),
                "model_digest": self.digest,
                "config": self.config.encode(),
            }
            manifest = envelope.Manifest(content=manifest).sign(signing_key)
            record = staging / "manifest.json"
            with record.open("w", encoding="utf-8", newline="\n") as stream:
                json.dump(
                    manifest,
                    stream,
                    ensure_ascii=True,
                    sort_keys=True,
                    separators=(",", ":"),
                )
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            durability.disk.flush(staging)
            staging.replace(target)
            durability.disk.flush(target.parent)
        except Exception:
            if staging is not None:
                shutil.rmtree(staging, ignore_errors=True)
            raise
        package = self.record(
            path=str(target), digest=str(manifest["artifact_digest"])
        )
        logger.info("saved the %s model package to %s", self.noun, target)
        return package

    @classmethod
    def load(
        cls,
        path: str | pathlib.Path,
        trusted: bool = False,
        signing_key: str | bytes | None = None,
    ) -> Self:
        """Loads a package, authenticating it before anything is unpickled.

        Args:
            path: Package directory written by `save`.
            trusted: Whether the caller vouches for an unsigned package;
                a signed package that verifies needs no vouching.
            signing_key: HMAC key; the configured key is used when None.

        Returns:
            The fitted classifier stored in the package.

        Raises:
            ArtifactError: If the manifest's signature does not verify, or
                it is unsigned (or no key is set) and `trusted` is false,
                or `trusted` is true and `$SCMLE_ENV` is `production`.
            FileNotFoundError: If `path` is not a directory.
            ValueError: If the manifest or payload is missing, the version
                is unsupported, or a digest does not match.
            TypeError: If the payload is not a `Classifier`.
        """
        target = pathlib.Path(path).expanduser()
        if not target.is_dir():
            raise FileNotFoundError(target)
        record = target / "manifest.json"
        if not record.is_file():
            logger.debug("%s has no manifest", target)
            raise errors.InputError(f"{cls.noun} model package has no manifest")
        with record.open(encoding="utf-8") as stream:
            manifest = json.load(stream)
        if manifest.get("schema_version") != cls.layout:
            logger.debug("%s has an unsupported layout version", target)
            raise errors.InputError(
                f"unsupported {cls.noun} model package version"
            )
        model = target / str(manifest.get("model_path", ""))
        if not model.is_file():
            logger.debug("%s has no model payload", target)
            raise errors.InputError(
                f"{cls.noun} model package has no model payload"
            )
        envelope.Manifest(content=manifest).check(target, signing_key, trusted)
        payload = envelope.Manifest.fetch(
            model, manifest.get("artifact_digest")
        )
        loaded = joblib.load(io.BytesIO(payload))
        if not isinstance(loaded, cls):
            logger.debug("%s does not hold a Classifier", target)
            raise errors.KindError("package does not contain a Classifier")
        loaded.preflight()
        if loaded.digest != manifest.get("model_digest"):
            logger.debug("%s model digest does not match", target)
            raise errors.InputError(
                f"{cls.noun} model digest does not match manifest"
            )
        logger.info("loaded the %s model package from %s", cls.noun, target)
        return loaded

    @staticmethod
    def checksum(path: pathlib.Path) -> str:
        """Computes the SHA-256 digest of a package file.

        Args:
            path: File to hash.

        Returns:
            The hexadecimal digest of the file contents.
        """
        hasher = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                hasher.update(block)
        return hasher.hexdigest()
