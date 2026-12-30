"""Content-linked release attestation for model, provenance, and SBOM."""

from collections.abc import Mapping
import dataclasses
import hashlib
import hmac
import json
import logging
from typing import Any
from typing import ClassVar
from typing import Self

from scmle.contracts import errors
from scmle.contracts import records
from scmle.contracts.signing import SIGNATURE_ALGORITHM
from scmle.contracts.signing import Signer

logger = logging.getLogger(__name__)

SUBJECTS = ("manifest", "provenance", "sbom")
"""The names of the attested digests under `digests`."""


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Attestation:
    """Immutable digest binding for one packaged release candidate.

    Its signed content is that of the stored layout.

    Attributes:
        run: The run that packaged the candidate.
        digests: SHA-256 of the model `manifest`, the `provenance` record and
            the `sbom`.
        signed: Whether the provenance says the bundle is signed.
        signature: The HMAC over `preimage`, or None if unsigned.
        version: The layout the attestation is stored (and signed)
            in.
        current: The one schema version the kind reads and writes.
    """

    current: ClassVar[int] = 2

    run: str
    digests: Mapping[str, str]
    signed: bool
    signature: str | None = None
    version: int = current

    @staticmethod
    def checksum(record: Mapping[str, Any]) -> str:
        """Returns the SHA-256 digest of a JSON-native governance record.

        Args:
            record: The record; keys are sorted and the JSON is compact.

        Returns:
            The hex digest of the canonical JSON.
        """
        serialized = json.dumps(
            record,
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        )
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()

    @staticmethod
    def mandatory(record: Mapping[str, Any], path: str) -> str:
        """Returns a required string from a nested governance record.

        Args:
            record: The record to read.
            path: Dot-separated path of the field.

        Returns:
            The non-empty string at that path.

        Raises:
            ValueError: If the path is absent or its value is not non-empty
                text.
        """
        value: Any = record
        for component in path.split("."):
            if not isinstance(value, Mapping) or component not in value:
                raise errors.InputError(f"missing attestation field: {path}")
            value = value[component]
        if not isinstance(value, str) or not value.strip():
            raise errors.InputError(
                f"attestation field must be non-empty text: {path}"
            )
        return value

    def __post_init__(self) -> None:
        """Rejects incomplete identity or signature claims.

        Raises:
            TypeError: If `signed` is not a bool.
            ValueError: If the run or a digest is not non-blank text, a digest
                is missing, the signature, when given, is not non-blank
                text, or `version` is not the current version.
        """
        records.Version(self.current, "attestation").check(self.version)
        values = {"run": self.run} | {
            f"digests.{name}": self.digests.get(name) for name in SUBJECTS
        }
        for name, value in values.items():
            if not isinstance(value, str) or not value.strip():
                raise errors.InputError(f"{name} must not be empty")
        if not isinstance(self.signed, bool):
            raise errors.KindError("signed must be bool")
        signature: object = self.signature
        if signature is not None and (
            not isinstance(signature, str) or not signature.strip()
        ):
            raise errors.InputError("signature must be non-empty text")

    @classmethod
    def assemble(
        cls,
        provenance: Mapping[str, Any],
        sbom: Mapping[str, Any],
        signing_key: str | bytes | None = None,
    ) -> Self:
        """Builds an attestation from the records emitted by a package run.

        Args:
            provenance: The provenance record of the run.
            sbom: The software bill of materials of the run.
            signing_key: The key to sign with, or None for the configured
                default; the attestation is unsigned if no key exists.

        Returns:
            The attestation binding the run, its model manifest, provenance
            and SBOM digests, signed when a key is available.

        Raises:
            ValueError: If the provenance has no boolean signature presence or
                lacks a non-blank `run_id` or `model.manifest_sha256`.
        """
        signature = provenance.get("signature")
        if not isinstance(signature, Mapping) or not isinstance(
            signature.get("present"), bool
        ):
            raise errors.InputError("provenance.signature.present must be bool")
        record = cls(
            run=cls.mandatory(provenance, "run_id"),
            digests={
                "manifest": cls.mandatory(provenance, "model.manifest_sha256"),
                "provenance": cls.checksum(provenance),
                "sbom": cls.checksum(sbom),
            },
            signed=signature["present"],
        )
        return record.sign(signing_key)

    def sign(self, signing_key: str | bytes | None = None) -> Self:
        """Returns this attestation signed over its stored layout.

        Args:
            signing_key: The key to sign with, or None for the configured
                default.

        Returns:
            A signed copy, or this attestation unchanged if no key exists.
        """
        key = Signer.keying(signing_key)
        if key is None:
            return self
        return dataclasses.replace(
            self, signature=Signer(key=key).mac(self.preimage())
        )

    @classmethod
    def decode(cls, record: Mapping[str, Any]) -> Self:
        """Parses a persisted release attestation without verifying it.

        The signature is carried over as stored; `verify` checks it. A
        `signed` flag that is not a bool raises `TypeError` from the
        constructor, and a missing one reads as False.

        Args:
            record: The persisted attestation.

        Returns:
            The attestation.

        Raises:
            ValueError: If the version is unknown, the digests or signature
                are not objects, the signature algorithm is unsupported or its
                value is blank, or a required field is missing.
        """
        values = records.Version(cls.current, "attestation").load(record)
        digests = values.get("digests")
        if not isinstance(digests, Mapping):
            raise errors.InputError("attestation.digests must be an object")
        signature = values.get("signature")
        signature_value: str | None = None
        if signature is not None:
            if not isinstance(signature, Mapping):
                raise errors.InputError(
                    "attestation.signature must be an object"
                )
            if signature.get("algorithm") != SIGNATURE_ALGORITHM:
                raise errors.InputError(
                    "unsupported attestation signature algorithm"
                )
            value = signature.get("value")
            if not isinstance(value, str) or not value.strip():
                raise errors.InputError(
                    "attestation signature value must be non-empty"
                )
            signature_value = value
        return cls(
            run=cls.mandatory(values, "run"),
            digests={name: cls.mandatory(digests, name) for name in SUBJECTS},
            signed=values.get("signed", False),
            signature=signature_value,
            version=values[records.KEY],
        )

    def preimage(self) -> dict[str, Any]:
        """Returns the canonical content the attestation signature covers.

        Returns:
            The content in the layout the attestation is stored in.
        """
        record: records.Layout = {
            "run": self.run,
            "digests": {name: self.digests[name] for name in SUBJECTS},
            "signed": self.signed,
        }
        return {records.KEY: self.version, **record}

    def encode(self) -> dict[str, Any]:
        """Returns a JSON-compatible attestation record."""
        record = self.preimage()
        if self.signature is not None:
            record["signature"] = {
                "algorithm": SIGNATURE_ALGORITHM,
                "value": self.signature,
            }
        return record

    def verify(
        self,
        provenance: Mapping[str, Any],
        sbom: Mapping[str, Any],
        signing_key: str | bytes | None = None,
    ) -> bool:
        """Verifies that the attestation still matches its source records.

        Args:
            provenance: The provenance record of the run.
            sbom: The software bill of materials of the run.
            signing_key: The key to verify with, or None for the configured
                default.

        Returns:
            True if the attestation matches records rebuilt from the inputs and
            its signature matches (or both are unsigned); False otherwise,
            including when the records are malformed.
        """
        try:
            fresh = type(self).assemble(provenance, sbom, signing_key)
        except (TypeError, ValueError):
            # handled: malformed records give False, documented
            logger.debug("attestation source records are malformed")
            return False
        expected = dataclasses.replace(
            fresh, signature=None, version=self.version
        )
        if fresh.signature is not None:
            expected = expected.sign(signing_key)
        if self.preimage() != expected.preimage():
            logger.debug("attestation of run %s no longer matches", self.run)
            return False
        if self.signature is None:
            return expected.signature is None
        if expected.signature is None:
            return False
        return hmac.compare_digest(self.signature, expected.signature)
