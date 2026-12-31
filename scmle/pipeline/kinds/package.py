"""A signed modality package on the kinds path, and prediction from it.

A run trained from an in-memory preparer (`project.Modality.train`) packages
a bundle that reads feature rows. `Package.seal` writes that bundle signed,
next to a signed record (`Package`) binding it to the preparer's modality,
dataset identity and feature names, so a served model is the one trained on
that modality's representation. `Model.load` checks the record's signature, its
modality and features against the preparer it is given, and the bundle's
manifest digest against the record before the bundle (which verifies its own
signature) is unpickled; `Model.predict` then turns new samples into rows
through the preparer and scores them with the bundle.
"""

from __future__ import annotations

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
from typing import Protocol
from typing import Self
from typing import TYPE_CHECKING

import numpy
import pandas

from scmle.artifacts import bundle
from scmle.artifacts.bundle import layout
from scmle.contracts import errors
from scmle.contracts import modalities
from scmle.contracts import records
from scmle.contracts import signing
from scmle.pipeline.kinds import dossier

if TYPE_CHECKING:
    from scmle.artifacts import results
    from scmle.explainability import quality

logger = logging.getLogger(__name__)

SCHEMA = 1
"""The layout version a package record is written and signed in."""

RECORD = "modality_package.json"
"""The file of the package record, in the package directory."""

BUNDLE = "bundle"
"""The subdirectory the signed bundle is written to."""


class Origin(Protocol):
    """What a package reads of the preparer it binds and predicts through.

    It is `prepared.Source` with the modality and dataset identity a
    `prepared.Preparer` also declares.
    """

    modality: ClassVar[modalities.ModalityIdentity]
    """The declared dataset family, a class attribute of each preparer."""

    @property
    def digest(self) -> str:
        """The immutable dataset identity."""
        ...

    @property
    def samples(self) -> tuple[Any, ...]:
        """The samples in canonical source order."""
        ...

    def features(self, samples: Sequence[Any]) -> Any:
        """Builds the feature matrix of samples, one row each, in order."""
        ...

    def corroborate(
        self, sample: Any, feature_names: Sequence[str]
    ) -> quality.Truth | None:
        """Gives a sample's independently authored expected top features."""
        ...


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Package:
    """The signed record binding a bundle to a modality and its features.

    Attributes:
        modality: The serialized modality the bundle was trained on.
        digests: The dataset identity (`dataset`) and the SHA-256 digest of
            the bundle's manifest (`bundle`), which lists its files' digests.
        names: The feature names the bundle reads, in order.
        signature: HMAC-SHA256 of the unsigned record (`preimage`).
    """

    modality: str
    digests: Mapping[str, str]
    names: tuple[str, ...]
    signature: str

    def __post_init__(self) -> None:
        """Checks the record's identity before it is trusted.

        Raises:
            InputError: If the modality is blank, the digests are not the
                dataset's and the bundle's, the bundle digest or signature is
                not a SHA-256 digest, or a feature name is blank or repeats.
        """
        modality: object = self.modality
        if not isinstance(modality, str) or not modality.strip():
            raise errors.InputError("package modality must be non-empty")
        if set(self.digests) != {"dataset", "bundle"}:
            raise errors.InputError(
                "package digests must hold the dataset and the bundle"
            )
        if not dossier.Signature.hashlike(str(self.digests["bundle"])):
            raise errors.InputError("package bundle digest must be a SHA-256")
        if not dossier.Signature.hashlike(str(self.signature)):
            raise errors.InputError("package signature must be a SHA-256")
        names: tuple[object, ...] = tuple(self.names)
        if not names or len(set(names)) != len(names):
            raise errors.InputError("package features must be unique")
        if any(not isinstance(name, str) or not name.strip() for name in names):
            raise errors.InputError("package features must be non-empty")
        object.__setattr__(self, "digests", dict(self.digests))
        object.__setattr__(self, "names", names)

    def preimage(self) -> records.Layout:
        """The unsigned record the signature covers.

        Returns:
            The schema version, record type, modality, digests and features.
        """
        return {
            "schema_version": SCHEMA,
            "record_type": "modality_package",
            "modality": self.modality,
            "digests": dict(self.digests),
            "features": list(self.names),
        }

    def verify(self, key: str | bytes) -> bool:
        """Checks the signature with a key.

        Args:
            key: The key the record should have been signed with.

        Returns:
            True if the signature matches the unsigned record.
        """
        expected = signing.Signer(key=key).mac(self.preimage())
        return hmac.compare_digest(self.signature, expected)

    def encode(self) -> records.Layout:
        """The record as written: the preimage and its signature.

        Returns:
            The unsigned record plus a `signature` entry holding the
            algorithm and value.
        """
        return {
            **self.preimage(),
            "signature": dossier.Signature(value=self.signature).encode(),
        }

    @classmethod
    def decode(cls, record: Mapping[str, object]) -> Self:
        """Restores a record without trusting its signature.

        Args:
            record: Mapping produced by `encode`.

        Returns:
            The record (its signature not yet verified).

        Raises:
            InputError: If the version, type, digests, features or signature
                are unsupported or malformed.
        """
        if record.get("schema_version") != SCHEMA:
            raise errors.InputError("unsupported modality package version")
        if record.get("record_type") != "modality_package":
            raise errors.InputError("invalid modality package record type")
        digests = record.get("digests")
        features = record.get("features")
        if not isinstance(digests, Mapping) or not isinstance(features, list):
            raise errors.InputError("modality package record is malformed")
        return cls(
            modality=str(record.get("modality", "")),
            digests={str(k): str(v) for k, v in digests.items()},
            names=tuple(str(name) for name in features),
            signature=dossier.Signature.decode(record.get("signature")).value,
        )

    @classmethod
    def load(cls, directory: str | pathlib.Path, key: str | bytes) -> Self:
        """Reads a package record and requires its signature to verify.

        Args:
            directory: The package directory.
            key: The key it should have been signed with.

        Returns:
            The verified record.

        Raises:
            InputError: If the record is missing, not an object, malformed
                or its signature does not verify.
        """
        path = pathlib.Path(directory) / RECORD
        if not path.is_file():
            raise errors.InputError(f"no modality package record at {path}")
        record = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(record, Mapping):
            raise errors.InputError("modality package record must be an object")
        package = cls.decode(record)
        if not package.verify(key):
            raise errors.InputError(
                "modality package signature does not verify"
            )
        return package

    @staticmethod
    def fingerprint(directory: pathlib.Path) -> str:
        """The SHA-256 digest of a bundle's manifest.

        Args:
            directory: The bundle directory.

        Returns:
            The hex digest of its manifest file's bytes.

        Raises:
            InputError: If the bundle has no manifest.
        """
        manifest = directory / layout.MANIFEST_FILE
        if not manifest.is_file():
            raise errors.InputError(f"no bundle manifest at {manifest}")
        return hashlib.sha256(manifest.read_bytes()).hexdigest()

    @classmethod
    def seal(
        cls,
        run: results.Run,
        origin: Origin,
        directory: str | pathlib.Path,
        key: str | bytes,
    ) -> Self:
        """Writes a run's bundle signed, with the record binding it.

        Args:
            run: A run trained from the preparer's rows.
            origin: The preparer the run was trained from.
            directory: The package directory; it must not exist.
            key: Non-empty key that signs the bundle and the record.

        Returns:
            The signed record, also written to `RECORD` in `directory`.

        Raises:
            InputError: If the key is empty, the directory exists, or the
                bundle does not read exactly the preparer's features.
        """
        if not key:
            raise errors.InputError("signing key must not be empty")
        root = pathlib.Path(directory)
        if root.exists():
            raise errors.InputError(f"package directory already exists: {root}")
        names = tuple(origin.features(origin.samples[:1]).feature_names)
        if tuple(run.bundle.features) != names:
            raise errors.InputError(
                "the run's bundle does not read the preparer's features",
                {"bundle": list(run.bundle.features), "features": list(names)},
            )
        written = run.bundle.save(root / BUNDLE, key)
        digests = {"dataset": origin.digest, "bundle": cls.fingerprint(written)}
        unsigned = cls(
            modality=origin.modality.value,
            digests=digests,
            names=names,
            signature="0" * dossier.SHA256,
        )
        package = dataclasses.replace(
            unsigned, signature=signing.Signer(key=key).mac(unsigned.preimage())
        )
        (root / RECORD).write_text(
            json.dumps(package.encode(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        logger.info(
            "sealed a %s package of %d features", package.modality, len(names)
        )
        return package


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Model:
    """A verified modality package that predicts from raw samples.

    Attributes:
        adapter: The preparer that turns new samples into feature rows.
        model: The verified bundle.
        package: The verified record binding the bundle.
        report: Digest of a verified report of the run, or None.
    """

    adapter: Origin
    model: bundle.Bundle = dataclasses.field(repr=False)
    package: Package
    report: str | None = None

    @classmethod
    def load(
        cls,
        origin: Origin,
        directory: str | pathlib.Path,
        key: str | bytes,
    ) -> Self:
        """Loads a package for a preparer after checking every binding.

        Args:
            origin: The preparer for new samples; its modality and features
                must be the package's.
            directory: The package directory `Package.seal` wrote.
            key: The key the record and the bundle were signed with.

        Returns:
            The verified model.

        Raises:
            InputError: If the record does not verify, names another
                modality or features, or the bundle's manifest digest
                differs from the record's.
            ArtifactError: If the bundle's own signature or checksums fail.
        """
        root = pathlib.Path(directory)
        package = Package.load(root, key)
        if package.modality != origin.modality.value:
            raise errors.InputError("package modality does not match adapter")
        names = tuple(origin.features(origin.samples[:1]).feature_names)
        if names != package.names:
            raise errors.InputError(
                "adapter features do not match the package's"
            )
        if Package.fingerprint(root / BUNDLE) != package.digests["bundle"]:
            raise errors.InputError("bundle manifest does not match package")
        loaded = bundle.Bundle.load(root / BUNDLE, signing_key=key)
        if tuple(loaded.features) != package.names:
            raise errors.InputError("bundle features do not match package")
        return cls(adapter=origin, model=loaded, package=package)

    @property
    def names(self) -> tuple[str, ...]:
        """The feature names the package reads."""
        return self.package.names

    @property
    def modality(self) -> str:
        """The serialized modality of the package."""
        return self.package.modality

    @property
    def digest(self) -> str:
        """The SHA-256 digest of the bundle's manifest."""
        return self.package.digests["bundle"]

    def tabulate(self, samples: Sequence[Any]) -> pandas.DataFrame:
        """The feature rows of new samples, checked against the package.

        Args:
            samples: New samples, at least one.

        Returns:
            One row per sample, in the package's feature order.

        Raises:
            InputError: If there is no sample, the matrix does not have one
                row per sample, or the preparer's features differ from the
                package's.
        """
        values = tuple(samples)
        if not values:
            raise errors.InputError("samples must not be empty")
        matrix = self.adapter.features(values)
        if numpy.shape(matrix.values)[0] != len(values):
            raise errors.InputError(
                "the feature matrix needs one row per sample"
            )
        frame = pandas.DataFrame(
            numpy.asarray(matrix.values, dtype=numpy.float64),
            columns=list(matrix.feature_names),
        )
        if tuple(frame.columns) != self.names:
            raise errors.InputError(
                "new sample feature schema does not match package"
            )
        return frame

    def predict(self, samples: Sequence[Any]) -> numpy.ndarray:
        """Predicts a label per sample.

        Args:
            samples: New samples.

        Returns:
            One prediction per sample.
        """
        return numpy.asarray(self.model.predict(self.tabulate(samples)))

    def predict_proba(self, samples: Sequence[Any]) -> numpy.ndarray:
        """Predicts class probabilities per sample.

        Args:
            samples: New samples.

        Returns:
            One row per sample, one column per class in the bundle's order.
        """
        return numpy.asarray(self.model.predict_proba(self.tabulate(samples)))

    def health(self) -> records.Layout:
        """Machine-readable evidence that the package is verified.

        Returns:
            The verification flag, modality, dataset and bundle digests and
            feature names, plus the report digest when one was checked.
        """
        health: records.Layout = {
            "package_verified": True,
            "modality": self.modality,
            "training_dataset_hash": self.package.digests["dataset"],
            "feature_names": list(self.names),
            "model_sha256": self.digest,
        }
        if self.report is not None:
            health.update(
                {
                    "lifecycle_report_verified": True,
                    "lifecycle_report_digest": self.report,
                }
            )
        return health


__all__ = [
    "BUNDLE",
    "RECORD",
    "SCHEMA",
    "Model",
    "Origin",
    "Package",
]
