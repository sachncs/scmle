"""Feature identity: digests, source identifiers and observation times.

`Stamp` holds the checks a validated feature (`geometry.Placemark`) and the
records built from features share: a SHA-256 digest's form, a stable
identifier of a source, and an observation time normalised to UTC. The
geospatial errors live here too, so the geometry module and these checks
raise the same classes.
"""

from datetime import datetime
from datetime import UTC
import logging
import pathlib

from scmle.contracts import errors

logger = logging.getLogger(__name__)

SHA256_HEX_LENGTH = 64


class GeometryError(errors.DataError):
    """A vector or raster sample violates a geospatial invariant."""

    category = "geospatial_validation"


class TemporalError(GeometryError):
    """Temporal geospatial evidence is incomplete or invalid."""


class Stamp:
    """The identity checks a feature and the records built from it share.

    A base without fields or slots of its own, so a slotted dataclass that
    extends it keeps its slots.
    """

    __slots__ = ()

    @staticmethod
    def verify(name: str, value: str) -> None:
        """Checks that a value is a lowercase SHA-256 hex digest.

        Args:
            name: Field name, for the message.
            value: The text to check.

        Raises:
            ValueError: If the value is not 64 lowercase hexadecimal
                characters.
        """
        if len(value) != SHA256_HEX_LENGTH or any(
            character not in "0123456789abcdef" for character in value
        ):
            raise errors.InputError(f"{name} must be a SHA-256 hex digest")

    @staticmethod
    def identify(source: str | pathlib.Path) -> str:
        """Returns a stable source identifier for a path or URI-like value.

        Args:
            source: A filesystem path or a URI-like string.

        Returns:
            ``"memory://"`` when the stripped value is empty, the stripped
            value unchanged when it contains ``"://"``, and otherwise the
            absolute ``file://`` URI of the user-expanded, resolved path.
        """
        value = str(source).strip()
        if not value:
            return "memory://"
        if "://" in value:
            return value
        return pathlib.Path(value).expanduser().resolve(strict=False).as_uri()

    @staticmethod
    def timestamp(value: datetime | str) -> datetime:
        """Parses and normalizes a timezone-aware observation time to UTC.

        Args:
            value: A timezone-aware datetime or an ISO 8601 string. A
                trailing ``Z`` or ``z`` is read as UTC.

        Returns:
            The observation time converted to UTC.

        Raises:
            TemporalError: If the text is not a valid ISO 8601 timestamp, if
                the value is neither a datetime nor text, or if the parsed
                time has no timezone offset.
        """
        if isinstance(value, str):
            normalized = value.strip()
            if normalized.endswith(("Z", "z")):
                normalized = normalized[:-1] + "+00:00"
            try:
                parsed = datetime.fromisoformat(normalized)
            except ValueError as error:
                raise TemporalError(
                    f"invalid observation time: {value!r}",
                    {"code": "invalid_observation_time"},
                ) from error
        elif isinstance(value, datetime):
            parsed = value
        else:
            raise TemporalError(
                "observation time must be datetime or text",
                {"code": "invalid_observation_time"},
            )
        if parsed.tzinfo is None or parsed.utcoffset() is None:
            raise TemporalError(
                "observation time must be timezone-aware",
                {"code": "timezone_required"},
            )
        return parsed.astimezone(UTC)
