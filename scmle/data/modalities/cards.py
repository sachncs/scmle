"""The checks and readers of a dataset card (`curation.Datasheet`)."""

from collections.abc import Iterable
from collections.abc import Mapping
import json
import logging
from typing import Any

from scmle.contracts import data
from scmle.contracts import errors

logger = logging.getLogger(__name__)


class Card:
    """Field checks, stored-layout readers and disclosures of a card.

    `curation.Datasheet` runs the checks at construction; the readers
    take a stored curation report or card at either version.
    """

    __slots__ = ()

    @staticmethod
    def identify(report: Mapping[str, Any]) -> tuple[object, object]:
        """Reads the dataset digest and sample count of a report or card.

        Both stored layouts are read: version 2 (`digests.dataset`,
        `samples`) and version 1 (`dataset_hash`, `sample_count`), the
        stored-record migration of `Curation.migrations`.

        Args:
            report: A curation report or dataset card, as stored.

        Returns:
            The dataset digest and the sample count, each None when absent.
        """
        digests = report.get("digests")
        if isinstance(digests, Mapping) and "dataset" in digests:
            digest = digests["dataset"]
        else:
            digest = report.get("dataset_hash")
        return digest, report.get("samples", report.get("sample_count"))

    @staticmethod
    def findings(report: Mapping[str, Any]) -> tuple[Any, ...]:
        """Reads the quality then risk findings of a stored report.

        Args:
            report: A curation report, as stored at version 1 or 2.

        Returns:
            The stored quality findings followed by the risk findings.
        """
        grouped = report.get("findings")
        if isinstance(grouped, Mapping):
            return (*grouped.get("quality", ()), *grouped.get("risk", ()))
        return (
            *report.get("quality_findings", ()),
            *report.get("risk_findings", ()),
        )

    @staticmethod
    def proofread(
        modality: str,
        dataset_hash: str,
        sample_count: int,
        use: str,
        limitations: tuple[str, ...],
    ) -> None:
        """Checks the text and count fields of a dataset card.

        Args:
            modality: Name of the modality.
            dataset_hash: Hash of the dataset content.
            sample_count: Number of samples.
            use: Statement of the intended use.
            limitations: Known limitations of the dataset.

        Raises:
            InputError: If `modality`, `dataset_hash` or `use` is blank,
                `sample_count` is negative or a bool, or `limitations` is
                empty or holds a blank item.
        """
        if not modality.strip():
            logger.debug("a dataset card has a blank modality")
            raise errors.InputError("modality must not be empty")
        if not dataset_hash.strip():
            logger.debug("a dataset card has a blank dataset hash")
            raise errors.InputError("dataset_hash must not be empty")
        if isinstance(sample_count, bool) or sample_count < 0:
            logger.debug("a dataset card has an invalid sample count")
            raise errors.InputError("sample_count must not be negative")
        if not use.strip():
            logger.debug("a dataset card has a blank intended use")
            raise errors.InputError("intended_use must not be empty")
        if not limitations or any(not item.strip() for item in limitations):
            logger.debug("a dataset card has no or blank limitations")
            raise errors.InputError("limitations must contain non-empty values")

    @staticmethod
    def roundtrip(curation: Mapping[str, Any]) -> dict[str, Any]:
        """Round-trips a curation report through strict JSON.

        Args:
            curation: The curation report.

        Returns:
            The report as plain JSON-native objects with sorted keys.

        Raises:
            InputError: If the report is not JSON-native or does not
                serialise to an object.
        """
        try:
            normalized = json.loads(
                json.dumps(dict(curation), allow_nan=False, sort_keys=True)
            )
        except (TypeError, ValueError) as error:
            logger.debug("a curation report is not JSON-native", exc_info=True)
            raise errors.InputError("curation must be JSON-native") from error
        if not isinstance(normalized, dict):
            logger.debug("a curation report does not serialise to an object")
            raise errors.InputError("curation must serialize to an object")
        return normalized

    @staticmethod
    def govern(name: str, values: Mapping[str, str]) -> None:
        """Checks that a governance mapping holds only non-empty text.

        Args:
            name: Field name, for the message.
            values: The mapping to check.

        Raises:
            InputError: If the mapping is empty or holds a blank or
                non-string key or value.
        """
        entries: Iterable[tuple[object, object]] = values.items()
        if not values or any(
            not isinstance(key, str)
            or not isinstance(value, str)
            or not key.strip()
            or not value.strip()
            for key, value in entries
        ):
            logger.debug("dataset card field %s holds a blank value", name)
            raise errors.InputError(f"{name} must contain non-empty values")

    @staticmethod
    def audit(
        manifest: data.Passport,
        dataset_hash: str,
        sample_count: int,
        modality: str,
    ) -> None:
        """Checks that a manifest agrees with its card.

        Args:
            manifest: The manifest.
            dataset_hash: The card's dataset hash.
            sample_count: The card's sample count.
            modality: The card's modality.

        Raises:
            KindError: If `manifest` is not a Passport.
            InputError: If the manifest disagrees with the card on content
                hash, sample count or modality.
        """
        if not isinstance(manifest, data.Passport):
            logger.debug("a dataset card manifest is not a Passport")
            raise errors.KindError("manifest must be Passport")
        if manifest.digests["content"] != dataset_hash:
            logger.debug("the manifest digest differs from the card")
            raise errors.InputError("manifest does not match dataset_hash")
        if manifest.samples != sample_count:
            logger.debug("the manifest sample count differs from the card")
            raise errors.InputError("manifest does not match sample_count")
        if manifest.modality != modality:
            logger.debug("the manifest modality differs from the card")
            raise errors.InputError("manifest does not match modality")

    @staticmethod
    def disclose(
        manifest: data.Passport,
    ) -> tuple[dict[str, str], dict[str, str]]:
        """States a card's provenance and privacy without inventing either.

        Args:
            manifest: The manifest the card carries.

        Returns:
            The provenance and privacy status fields: declared when the
            manifest names a source owner, an acquisition method or a
            privacy classification, and otherwise marked as not declared
            with the action required before promotion.
        """
        if (
            not manifest.source.owner
            and not manifest.source.acquisition
            and manifest.privacy.classification == "unclassified"
        ):
            return (
                {
                    "status": "adapter_source_metadata_not_declared",
                    "required_action": (
                        "record source ownership and lineage before promotion"
                    ),
                },
                {
                    "status": "not_assessed",
                    "required_action": (
                        "record consent, PII classification, retention, and "
                        "access policy before promotion"
                    ),
                },
            )
        return (
            {
                "status": "declared",
                "manifest": "source, lineage, and ownership are in manifest",
            },
            {
                "status": "declared",
                "manifest": "privacy, consent, and retention are in manifest",
            },
        )


__all__ = [
    "Card",
]
