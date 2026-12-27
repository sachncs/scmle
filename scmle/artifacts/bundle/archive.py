"""Writing and loading bundles: verified before anything is unpickled."""

import contextlib
import dataclasses
import hashlib
import hmac
import io
import json
import logging
import os
import pathlib
import tempfile
from typing import Any
from typing import Self

import joblib
import pandas

from scmle import durability
from scmle import envelope
from scmle.artifacts.bundle import core
from scmle.artifacts.bundle import layout
from scmle.artifacts.bundle import provenance
from scmle.artifacts.bundle import seal
from scmle.artifacts.bundle import tombstone
from scmle.contracts import artifacts
from scmle.contracts import errors
from scmle.contracts import signing
import scmle.data.reference
import scmle.evaluation.conformal

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Snapshot:
    """A bundle's manifest and schema, each read from disk once.

    The signature is checked over `text` and the schema checksum over
    `layout`, the same bytes `manifest` and `schema` were parsed from, so a
    file replaced between the check and the parse is never trusted.

    Attributes:
        root: The bundle directory.
        manifest: The manifest as a dict.
        schema: The parsed schema.
        text: The manifest bytes.
        layout: The schema bytes.
    """

    root: pathlib.Path
    manifest: dict[str, Any]
    schema: artifacts.Interface
    text: bytes
    layout: bytes

    @classmethod
    def read(cls, root: pathlib.Path) -> Self:
        """Reads the manifest and the schema of a bundle directory, once each.

        Args:
            root: The bundle directory.

        Returns:
            The parsed manifest and schema with the bytes they were parsed
            from.

        Raises:
            ArtifactError: If a file is missing or the metadata is invalid.
        """
        try:
            text = (root / layout.MANIFEST_FILE).read_bytes()
            shape = (root / layout.SCHEMA_FILE).read_bytes()
            manifest = json.loads(text.decode("utf-8"))
            schema = artifacts.Interface.decode(
                json.loads(shape.decode("utf-8"))
            )
        except FileNotFoundError as error:
            raise errors.ArtifactError(
                f"not a model bundle (missing {error.filename})"
            ) from error
        except (
            OSError,
            UnicodeError,
            json.JSONDecodeError,
            KeyError,
            TypeError,
            ValueError,
        ) as error:
            raise errors.ArtifactError(
                "invalid model bundle metadata"
            ) from error
        if not isinstance(manifest, dict):
            raise errors.ArtifactError("invalid model bundle metadata")
        return cls(
            root=root, manifest=manifest, schema=schema, text=text, layout=shape
        )

    def authenticate(
        self,
        info: provenance.Manifest,
        trusted: bool,
        secret: str | bytes | None,
    ) -> None:
        """Authenticates the bundle and checks its model and schema checksums.

        Nothing is unpickled here. `trusted` vouches for a missing signature
        only: a signature that cannot be checked, because no key is set, may
        be an invalid one, so it is refused like one. The signature is
        checked over the manifest bytes `info` was parsed from, and the
        schema checksum over the schema bytes the schema was parsed from.

        Args:
            info: The bundle's manifest.
            trusted: Whether the caller vouches for an unsigned bundle.
            secret: HMAC key; defaults to `$SCMLE_SIGNING_KEY`.

        Raises:
            ArtifactError: If the bundle is unauthenticated, signed but no key
                is set to check it, lacks its model file, or a checksum
                differs.
        """
        root = self.root
        authentic = seal.Signature.verify(root, secret, self.text)
        if not authentic and not trusted:
            logger.debug("refused an unauthenticated bundle")
            raise errors.ArtifactError(
                "refusing to load an unauthenticated bundle: it is pickle-"
                "based and loading executes code. Sign bundles with "
                f"${signing.SIGNING_KEY_ENV}, or pass trusted=True if you "
                "trust its source."
            )
        if not authentic and (root / seal.SIGNATURE_FILE).exists():
            logger.debug("refused a signed bundle with no key to verify it")
            raise errors.ArtifactError(
                "refusing a signed bundle with no signing key set to verify "
                "it: trusted=True vouches for a missing signature, never for "
                f"one that may be invalid. Set ${signing.SIGNING_KEY_ENV} or "
                "pass signing_key."
            )
        path = root / layout.MODEL_FILE
        if not path.exists():
            raise errors.ArtifactError(f"missing {layout.MODEL_FILE}")
        if provenance.Manifest.checksum(path) != info.files.get(
            layout.MODEL_FILE
        ):
            raise errors.ArtifactError(
                "checksum mismatch: model file was modified or corrupted"
            )
        if not hmac.compare_digest(
            hashlib.sha256(self.layout).hexdigest(),
            str(info.files.get(layout.SCHEMA_FILE)),
        ):
            raise errors.ArtifactError(
                "checksum mismatch: schema file was modified or corrupted"
            )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Members:
    """The members of an authenticated bundle, each verified as it is read.

    Attributes:
        root: The bundle directory.
        info: The bundle's manifest, already authenticated.
    """

    root: pathlib.Path
    info: provenance.Manifest

    def resolve(self, name: str, modified: str) -> bytes | None:
        """Reads a listed member once and checks it against the manifest.

        The returned bytes are the bytes whose checksum matched; callers
        parse them, never the file, so a member replaced after the check is
        never loaded (SEC-13).

        Args:
            name: File name of the member.
            modified: Words that finish "checksum mismatch: " in the error.

        Returns:
            The member's bytes, or None if the manifest does not list it.

        Raises:
            ArtifactError: If the member is missing or its checksum differs.
        """
        if name not in self.info.files:
            return None
        try:
            return envelope.Manifest.fetch(
                self.root / name, self.info.files[name]
            )
        except (OSError, errors.InputError) as error:
            raise errors.ArtifactError(
                f"checksum mismatch: {modified}"
            ) from error

    def unpickle(self, name: str, modified: str) -> Any:
        """Loads one listed, pickled member from the bytes that verified.

        The bytes are read and checked here, in the function that unpickles
        them, so the deserialisation scan sees them come from
        `envelope.Manifest.fetch`.

        Args:
            name: File name of the member.
            modified: Words that finish "checksum mismatch: " in the error.

        Returns:
            The stored object, or None if the manifest does not list it.

        Raises:
            ArtifactError: If the member is missing, its checksum differs, or
                it names a module or class this build does not have, as one
                written by another build does.
        """
        if name not in self.info.files:
            return None
        try:
            data = envelope.Manifest.fetch(
                self.root / name, self.info.files[name]
            )
        except (OSError, errors.InputError) as error:
            raise errors.ArtifactError(
                f"checksum mismatch: {modified}"
            ) from error
        try:
            return joblib.load(io.BytesIO(data))
        except (ModuleNotFoundError, AttributeError) as error:
            raise errors.ArtifactError(
                f"{name} names a module or class this build does not have "
                f"({error}); the bundle was written by another build, so "
                "retrain and save it again"
            ) from error

    def pipeline(self) -> Any:
        """Loads the verified model member, read once.

        Returns:
            The fitted pipeline.

        Raises:
            ArtifactError: If the model file is not listed, is missing, or its
                checksum differs.
        """
        if layout.MODEL_FILE not in self.info.files:
            raise errors.ArtifactError(f"missing {layout.MODEL_FILE}")
        return self.unpickle(
            layout.MODEL_FILE, "model file was modified or corrupted"
        )

    def hydrate(self) -> tuple[Any, Any, Any, Any, Any]:
        """Loads the verified reference, history, calibrators and novelty.

        Returns:
            The reference profile, series history, calibrator, conformal
            calibrator and novelty detector, each None when the bundle lacks
            it.

        Raises:
            ArtifactError: If a listed member is missing or its checksum
                differs.
        """
        reference = None
        data = self.resolve(
            layout.REFERENCE_FILE, "reference profile was modified"
        )
        if data is not None:
            reference = scmle.data.reference.Baseline.decode(json.loads(data))
        history = None
        data = self.resolve(layout.HISTORY_FILE, "series history was modified")
        if data is not None:
            history = pandas.read_parquet(io.BytesIO(data))
        calibrator = self.unpickle(
            layout.CALIBRATOR_FILE, "calibrator was modified"
        )
        calibrated = None
        data = self.resolve(
            layout.CONFORMAL_FILE, "conformal scores were modified"
        )
        if data is not None:
            calibrated = scmle.evaluation.conformal.Calibrator.decode(
                json.loads(data)
            )
        detector = self.unpickle(
            layout.NOVELTY_FILE, "novelty detector was modified"
        )
        return reference, history, calibrator, calibrated, detector

    def restore(self) -> tuple[Any, Any, Any, Any]:
        """Loads the verified quantile, CV+, coverage and shift-weight members.

        Returns:
            The quantile models, CV+ fold models, coverage report and shift
            weights, each None when the bundle lacks it.

        Raises:
            ArtifactError: If a listed member is missing or its checksum
                differs.
        """
        intervals = self.unpickle(
            layout.QUANTILE_FILE, "quantile models were modified"
        )
        folds = self.unpickle(
            layout.CV_PLUS_FILE, "CV+ fold models were modified"
        )
        coverage = None
        data = self.resolve(
            layout.COVERAGE_FILE, "coverage report was modified"
        )
        if data is not None:
            coverage = json.loads(data)
        weights = self.unpickle(
            layout.SHIFT_WEIGHTS_FILE, "shift weights were modified"
        )
        return intervals, folds, coverage, weights


class Archive(core.Core):
    """Writing, re-signing and loading a bundle directory."""

    def persist(self, root: pathlib.Path, files: dict[str, str]) -> None:
        """Writes the reference, calibrator, conformal and novelty members.

        A stale calibrator file is deleted when the bundle has no calibrator.

        Args:
            root: The bundle directory.
            files: The checksum table of the written files; extended in place
                in the order the members are written.
        """
        if self.reference is not None:
            reference_path = root / layout.REFERENCE_FILE
            reference_path.write_text(
                json.dumps(self.reference.encode()),
                encoding="utf-8",
                newline="\n",
            )
            files[layout.REFERENCE_FILE] = provenance.Manifest.checksum(
                reference_path
            )
        if self.calibrator is not None:
            calibrator_path = root / layout.CALIBRATOR_FILE
            joblib.dump(self.calibrator, calibrator_path)
            files[layout.CALIBRATOR_FILE] = provenance.Manifest.checksum(
                calibrator_path
            )
        elif (root / layout.CALIBRATOR_FILE).exists():
            (root / layout.CALIBRATOR_FILE).unlink()
        if self.conformal is not None:
            conformal_path = root / layout.CONFORMAL_FILE
            conformal_path.write_text(
                json.dumps(self.conformal.encode()),
                encoding="utf-8",
                newline="\n",
            )
            files[layout.CONFORMAL_FILE] = provenance.Manifest.checksum(
                conformal_path
            )
        if self.novelty is not None:
            novelty_path = root / layout.NOVELTY_FILE
            joblib.dump(self.novelty, novelty_path)
            files[layout.NOVELTY_FILE] = provenance.Manifest.checksum(
                novelty_path
            )

    def annex(self, root: pathlib.Path, files: dict[str, str]) -> None:
        """Writes the quantile, CV+, coverage, shift-weight and history members.

        A stale history file is deleted when the bundle has no history.

        Args:
            root: The bundle directory.
            files: The checksum table of the written files; extended in place
                in the order the members are written.
        """
        if self.quantile is not None:
            quantile_path = root / layout.QUANTILE_FILE
            joblib.dump(self.quantile, quantile_path)
            files[layout.QUANTILE_FILE] = provenance.Manifest.checksum(
                quantile_path
            )
        if self.plus is not None:
            cv_plus_path = root / layout.CV_PLUS_FILE
            joblib.dump(self.plus, cv_plus_path)
            files[layout.CV_PLUS_FILE] = provenance.Manifest.checksum(
                cv_plus_path
            )
        if self.report is not None:
            coverage_path = root / layout.COVERAGE_FILE
            coverage_path.write_text(
                json.dumps(self.report, sort_keys=True),
                encoding="utf-8",
                newline="\n",
            )
            files[layout.COVERAGE_FILE] = provenance.Manifest.checksum(
                coverage_path
            )
        if self.weights is not None:
            shift_path = root / layout.SHIFT_WEIGHTS_FILE
            joblib.dump(self.weights, shift_path)
            files[layout.SHIFT_WEIGHTS_FILE] = provenance.Manifest.checksum(
                shift_path
            )
        if self.history is not None:
            history_path = root / layout.HISTORY_FILE
            self.history.to_parquet(history_path, index=False)
            files[layout.HISTORY_FILE] = provenance.Manifest.checksum(
                history_path
            )
        elif (root / layout.HISTORY_FILE).exists():
            (root / layout.HISTORY_FILE).unlink()

    def save(
        self,
        directory: str | pathlib.Path,
        signing_key: str | bytes | None = None,
    ) -> pathlib.Path:
        """Writes the bundle, signing it when a key is available.

        Args:
            directory: Destination directory (created if needed).
            signing_key: HMAC key; defaults to `$SCMLE_SIGNING_KEY`. An
                unsigned bundle can only be loaded with `trusted=True`.
                Without a key, an existing `signature.json` is deleted.

        Returns:
            The directory path.
        """
        root = pathlib.Path(directory)
        root.mkdir(parents=True, exist_ok=True)
        model_path = root / layout.MODEL_FILE
        joblib.dump(self.pipeline, model_path)
        (root / layout.SCHEMA_FILE).write_text(
            json.dumps(self.schema.encode(), indent=2),
            encoding="utf-8",
            newline="\n",
        )
        schema_path = root / layout.SCHEMA_FILE
        files = {
            layout.MODEL_FILE: provenance.Manifest.checksum(model_path),
            layout.SCHEMA_FILE: provenance.Manifest.checksum(schema_path),
        }
        self.persist(root, files)
        self.annex(root, files)
        info = dataclasses.replace(
            self.info, format=layout.BUNDLE_FORMAT, files=files
        )
        manifest_text = json.dumps(info.encode(), indent=2)
        (root / layout.MANIFEST_FILE).write_text(
            manifest_text, encoding="utf-8", newline="\n"
        )
        signature_path = root / seal.SIGNATURE_FILE
        key = signing.Signer.keying(signing_key)
        if key is not None:
            signature_path.write_text(
                json.dumps(
                    seal.Signature(key=key).encode(manifest_text.encode())
                ),
                encoding="utf-8",
                newline="\n",
            )
        elif signature_path.exists():
            signature_path.unlink()
        logger.info(
            "saved a %s bundle (%s)",
            "signed" if key is not None else "unsigned",
            info.version,
        )
        return root

    @classmethod
    def rotate(
        cls,
        directory: str | pathlib.Path,
        current_key: str | bytes,
        new_key: str | bytes,
    ) -> pathlib.Path:
        """Re-signs an existing bundle without reserializing its model.

        The current signature must verify before the new signature is written.
        Rotation changes only ``signature.json`` and uses an atomic replace, so
        a failed rotation leaves the previously valid signature in place.

        Args:
            directory: Bundle directory.
            current_key: The key the bundle is currently signed with.
            new_key: The key to sign with from now on.

        Returns:
            The bundle directory.

        Raises:
            ArtifactError: If either key is empty, the manifest cannot be read,
                or the bundle's current signature is absent. A signature that
                exists but does not verify raises the same error from
                `seal.Signature.verify`.
        """
        root = pathlib.Path(directory)
        try:
            old = signing.Signer.keying(current_key)
            replacement = signing.Signer.keying(new_key)
        except ValueError:
            # handled: invalid key becomes None, then ArtifactError raised just
            # below
            old = replacement = None
        if old is None or replacement is None:
            raise errors.ArtifactError(
                "signing-key rotation requires non-empty current and new keys"
            )
        manifest_path = root / layout.MANIFEST_FILE
        try:
            manifest_text = manifest_path.read_bytes()
        except OSError as error:
            raise errors.ArtifactError(
                "cannot rotate an incomplete model bundle"
            ) from error
        if not seal.Signature.verify(root, old, manifest_text):
            raise errors.ArtifactError(
                "cannot rotate an unauthenticated model bundle"
            )
        signature_path = root / seal.SIGNATURE_FILE
        descriptor, temporary = tempfile.mkstemp(
            dir=root, prefix=f".{seal.SIGNATURE_FILE}.", text=True
        )
        try:
            with os.fdopen(
                descriptor, "w", encoding="utf-8", newline="\n"
            ) as handle:
                json.dump(
                    seal.Signature(key=replacement).encode(manifest_text),
                    handle,
                )
                handle.flush()
                os.fsync(handle.fileno())
            pathlib.Path(temporary).replace(signature_path)
            durability.disk.flush(signature_path.parent)
        except Exception:
            with contextlib.suppress(FileNotFoundError):
                pathlib.Path(temporary).unlink()
            raise
        logger.info("re-signed a bundle with a new key")
        return root

    @classmethod
    def load(
        cls,
        directory: str | pathlib.Path,
        trusted: bool = False,
        signing_key: str | bytes | None = None,
        allow_version_mismatch: bool = False,
    ) -> Self:
        """Loads and verifies a bundle.

        Bundles are pickle-based, and unpickling executes code, so loading is
        refused unless the bundle is authentic: either its HMAC signature
        verifies against `signing_key` / `$SCMLE_SIGNING_KEY`, or the caller
        vouches for its source with `trusted=True`. Checksums and signatures
        are verified *before* anything is unpickled. An invalid signature is
        always an error, even with `trusted=True`, and `trusted=True` is
        refused outright when `$SCMLE_ENV` is `production`.

        Args:
            directory: Bundle directory.
            trusted: Load an unsigned bundle you vouch for.
            signing_key: HMAC key used to verify the signature; defaults to
                `$SCMLE_SIGNING_KEY`.
            allow_version_mismatch: Load despite differing dependency
                versions.

        Returns:
            The verified bundle.

        Raises:
            ArtifactError: If the bundle is unauthenticated, tampered with,
                incomplete, or incompatible.
            RetiredError: If the bundle carries a retirement mark; it is
                refused before anything is read.
        """
        envelope.Trust(trusted=trusted).vouch()
        root = pathlib.Path(directory)
        tombstone.Tombstone(directory=root).enforce()
        snapshot = Snapshot.read(root)
        info = provenance.Manifest.admit(snapshot.manifest)
        snapshot.authenticate(info, trusted, signing_key)
        problems = info.incompatibilities()
        if problems and not allow_version_mismatch:
            raise errors.ArtifactError(
                "bundle was built with different dependencies: "
                + "; ".join(problems),
                {
                    "mismatches": problems,
                    "environment_lock": info.lock(),
                },
            )
        members = Members(root=root, info=info)
        reference, history, calibrator, calibrated, detector = members.hydrate()
        intervals, folds, coverage, weights = members.restore()
        loaded = cls(
            members.pipeline(),
            snapshot.schema,
            info,
            reference,
            history,
            calibrator,
            calibrated,
            detector,
            intervals,
        )
        loaded.plus = folds
        loaded.weights = weights
        loaded.report = coverage
        logger.info("loaded a bundle (%s)", info.version)
        return loaded
