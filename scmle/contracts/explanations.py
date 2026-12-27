"""Portable, reviewable evidence contracts for model explanations."""

import datetime
import json
import logging
from typing import Any
from typing import ClassVar
from typing import Literal
from urllib.parse import urlparse

import pydantic

from scmle.contracts import errors
from scmle.contracts import qualification
from scmle.contracts import records

logger = logging.getLogger(__name__)

Privacy = Literal["allowed", "redacted", "denied"]


class Contract(records.Schema):
    """Immutable base model shared by explanation evidence records."""

    model_config = pydantic.ConfigDict(
        str_strip_whitespace=True,
        validate_assignment=True,
    )


class Snapshot(Contract):
    """Identity of the dataset state used to produce an explanation."""

    identifier: str
    version: str
    digest: str

    @pydantic.field_validator("identifier", "version", "digest")
    @classmethod
    def identify(cls, value: str, info: Any) -> str:
        """Rejects blank snapshot identity components.

        Args:
            value: The component text.
            info: The validation context, naming the field.

        Returns:
            The text with surrounding whitespace removed; blank text is
            rejected.
        """
        return qualification.Field(
            name=f"dataset_snapshot.{info.field_name}"
        ).require(value)


class Lineage(Contract):
    """Version and fingerprint of the feature transformation graph."""

    version: int = pydantic.Field(ge=1)
    fingerprint: str

    @pydantic.field_validator("fingerprint")
    @classmethod
    def require(cls, value: str) -> str:
        """Rejects a missing feature-graph fingerprint.

        Args:
            value: The fingerprint.

        Returns:
            The fingerprint with surrounding whitespace removed.
        """
        return qualification.Field(name="feature_graph.fingerprint").require(
            value
        )


class Method(Contract):
    """Algorithm identity and resolved parameters for an explanation."""

    name: str
    parameters: dict[str, Any]

    @pydantic.field_validator("name")
    @classmethod
    def require(cls, value: str) -> str:
        """Rejects an unnamed explanation method.

        Args:
            value: The method name.

        Returns:
            The name with surrounding whitespace removed.
        """
        return qualification.Field(name="method.name").require(value)

    @pydantic.field_validator("parameters", mode="before")
    @classmethod
    def normalise(cls, value: Any) -> dict[str, object]:
        """Validates method parameters without lossy coercion.

        Args:
            value: The parameters as supplied.

        Returns:
            The parameters as a JSON-native mapping.

        Raises:
            ValueError: If the parameters are not JSON-native or not an object.
        """
        try:
            normalized = qualification.Field(name="method.parameters").native(
                value
            )
        except (TypeError, ValueError) as error:
            logger.debug("method.parameters are not JSON-native", exc_info=True)
            raise errors.InputError(str(error)) from error
        if not isinstance(normalized, dict):
            logger.debug("method.parameters must be a JSON object")
            raise errors.InputError("method.parameters must be a JSON object")
        return normalized


class Clearance(Contract, records.Spelled):
    """Decision describing whether explanation content may be disclosed.

    Attributes:
        decision: Whether the content is allowed, redacted or denied.
        reason: The auditable reason for the decision.
        redacted: Names of the redacted fields.
    """

    decision: Privacy
    reason: str
    redacted: tuple[str, ...] = ()

    @pydantic.field_validator("reason")
    @classmethod
    def require(cls, value: str) -> str:
        """Requires an auditable reason for the privacy decision.

        Args:
            value: The reason.

        Returns:
            The reason with surrounding whitespace removed.
        """
        return qualification.Field(name="privacy_decision.reason").require(
            value
        )

    @pydantic.field_validator("redacted")
    @classmethod
    def trim(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        """Rejects blank names in the redaction record.

        Args:
            value: The names of the redacted fields.

        Returns:
            The names with surrounding whitespace removed.
        """
        return tuple(
            qualification.Field(
                name="privacy_decision.redacted_fields"
            ).require(field)
            for field in value
        )


class Link(Contract):
    """Reference to supporting evidence for an explanation record."""

    relation: str
    uri: str
    digest: str | None = None

    @pydantic.field_validator("relation", "uri")
    @classmethod
    def sanitize(cls, value: str, info: Any) -> str:
        """Requires a non-empty relation and URI.

        A blank value is rejected with a `ValueError`.

        Args:
            value: The relation or URI text.
            info: The validation context, naming the field.

        Returns:
            The text with surrounding whitespace removed.
        """
        return qualification.Field(
            name=f"evidence_link.{info.field_name}"
        ).require(value)

    @pydantic.field_validator("uri")
    @classmethod
    def screen(cls, value: str) -> str:
        """Rejects URI schemes that cannot be safely rendered as links.

        Args:
            value: The URI.

        Returns:
            `value`, unchanged.

        Raises:
            ValueError: If the scheme is data, javascript or vbscript.
        """
        scheme = urlparse(value).scheme.casefold()
        if scheme in {"data", "javascript", "vbscript"}:
            logger.debug("unsupported evidence link scheme: %s", scheme)
            raise errors.InputError(
                f"unsupported evidence link scheme: {scheme}"
            )
        return value

    @pydantic.field_validator("digest")
    @classmethod
    def assay(cls, value: str | None) -> str | None:
        """Normalizes an optional evidence digest.

        Args:
            value: The digest, or None.

        Returns:
            The digest with surrounding whitespace removed, or None.
        """
        return (
            None
            if value is None
            else qualification.Field(name="link.digest").require(value)
        )


DIGESTS = {
    "digests": {
        "model_fingerprint": "model",
        "bundle_digest": "bundle",
        "input_fingerprint": "payload",
    }
}
"""The evidence hashes, stored together under `digests`."""


class Evidence(Contract, records.Spelled, records.Record):
    """Portable evidence record for one global or local explanation.

    The record deliberately stores references and JSON-native outputs rather
    than Python objects. This makes the evidence portable across processes,
    safe to persist, and suitable for rendering by a trusted HTML viewer.
    ``canonize`` escapes HTML-sensitive characters while preserving a
    deterministic key and separator order.

    Attributes:
        model_fingerprint: Content identity of the model being explained.
        bundle_digest: Digest of the packaged model bundle.
        input_fingerprint: Content identity of the explained input.
        snapshot: Dataset identity and version used for context.
        lineage: Feature graph version and fingerprint.
        method: Explanation method and resolved parameters.
        output: JSON-native explanation result.
        timestamp: Time the explanation was generated; normalized to UTC.
        software: Version of the software that generated the record.
        uncertainty: JSON-native uncertainty evidence.
        stability: JSON-native stability evidence.
        limitations: Known limitations that must travel with the result.
        caveat: Explicit causal-versus-associational warning.
        clearance: Disclosure and redaction decision.
        links: Supporting artifact or report references.
        schema_version: Version of the evidence record layout: single-word
            keys and the three hashes under `digests` (`model`, `bundle`,
            `payload`).
        spelling: Field names to stored keys at the top level.
        current: The one schema version the kind reads and writes.
    """

    spelling: ClassVar[records.Spelling] = records.Spelling(groups=DIGESTS)
    current: ClassVar[int] = 2

    model_fingerprint: str
    bundle_digest: str
    input_fingerprint: str
    snapshot: Snapshot
    lineage: Lineage
    method: Method
    output: Any
    timestamp: datetime.datetime
    software: str
    uncertainty: dict[str, Any]
    stability: dict[str, Any]
    limitations: tuple[str, ...]
    caveat: str
    clearance: Clearance
    links: tuple[Link, ...]

    @pydantic.field_validator(
        "model_fingerprint",
        "bundle_digest",
        "input_fingerprint",
        "software",
    )
    @classmethod
    def identify(cls, value: str, info: Any) -> str:
        """Rejects blank top-level identity fields.

        Args:
            value: The field text.
            info: The validation context, naming the field.

        Returns:
            The text with surrounding whitespace removed.
        """
        return qualification.Field(name=info.field_name).require(value)

    @pydantic.field_validator(
        "output", "uncertainty", "stability", mode="before"
    )
    @classmethod
    def normalise(cls, value: Any, info: Any) -> object:
        """Rejects values that cannot be safely serialized as JSON.

        Args:
            value: The output, uncertainty or stability value.
            info: The validation context, naming the field.

        Returns:
            The value as JSON-native data.

        Raises:
            ValueError: If the value is not JSON-native; this wraps the
                `TypeError` or `ValueError` of the JSON validation.
        """
        try:
            return qualification.Field(name=info.field_name).native(value)
        except (TypeError, ValueError) as error:
            logger.debug(
                "%s is not JSON-native", info.field_name, exc_info=True
            )
            raise errors.InputError(str(error)) from error

    @pydantic.field_validator("uncertainty", "stability")
    @classmethod
    def require(cls, value: dict[str, object], info: Any) -> dict[str, object]:
        """Requires an explicit uncertainty and stability object.

        Args:
            value: The uncertainty or stability mapping.
            info: The validation context, naming the field.

        Returns:
            `value`, unchanged.

        Raises:
            ValueError: If the mapping is empty.
        """
        if not value:
            logger.debug("%s must not be empty", info.field_name)
            raise errors.InputError(f"{info.field_name} must not be empty")
        return value

    @pydantic.field_validator("limitations")
    @classmethod
    def qualify(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        """Requires at least one limitation to prevent silent overclaiming.

        Args:
            value: The limitations.

        Returns:
            The limitations with surrounding whitespace removed.

        Raises:
            ValueError: If there is none, or an item is blank.
        """
        if not value:
            logger.debug("limitations must contain at least one item")
            raise errors.InputError(
                "limitations must contain at least one item"
            )
        return tuple(
            qualification.Field(name="limitations").require(item)
            for item in value
        )

    @pydantic.field_validator("caveat")
    @classmethod
    def caution(cls, value: str) -> str:
        """Requires an explicit causal interpretation warning.

        Args:
            value: The warning text.

        Returns:
            The warning with surrounding whitespace removed.
        """
        return qualification.Field(name="causal_warning").require(value)

    @pydantic.field_validator("links")
    @classmethod
    def linked(cls, value: tuple[Link, ...]) -> tuple[Link, ...]:
        """Requires at least one independently addressable evidence link.

        Args:
            value: The evidence links.

        Returns:
            `value`, unchanged.

        Raises:
            ValueError: If there is no link.
        """
        if not value:
            logger.debug("evidence_links must contain at least one item")
            raise errors.InputError(
                "evidence_links must contain at least one item"
            )
        return value

    @pydantic.field_validator("timestamp")
    @classmethod
    def instant(cls, value: datetime.datetime) -> datetime.datetime:
        """Requires an aware timestamp and stores it in UTC.

        Args:
            value: The timestamp.

        Returns:
            The same instant in UTC.

        Raises:
            ValueError: If the timestamp has no timezone.
        """
        if value.tzinfo is None or value.utcoffset() is None:
            logger.debug("timestamp must include timezone information")
            raise errors.InputError(
                "timestamp must include timezone information"
            )
        return value.astimezone(datetime.UTC)

    def canonize(self) -> str:
        """Returns deterministic JSON safe to embed in an HTML document.

        The JSON is the evidence's stored layout.
        """
        payload = json.dumps(
            self.model_dump(mode="json"),
            allow_nan=False,
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        )
        return (
            payload.replace("&", "\\u0026")
            .replace("<", "\\u003c")
            .replace(">", "\\u003e")
        )
