"""Validated image samples and their transformation provenance."""

from collections.abc import Iterable
from collections.abc import Mapping
import dataclasses
import hashlib
import io
import json
import logging
import pathlib
from types import MappingProxyType
from typing import Any
from typing import ClassVar
from typing import Self

from scmle.contracts import errors
from scmle.contracts import records
from scmle.data.modalities import image
from scmle.data.modalities.image.failures import ViolationError
from scmle.data.modalities.image.pixels import Pixels

logger = logging.getLogger(__name__)

SHA256_HEX_LENGTH = 64

DEFAULT_MAX_BYTES = 50 * 1024 * 1024
DEFAULT_MAX_PIXELS = 25_000_000
DEFAULT_PROFILE_SIZE = (16, 16)

SENSITIVE_METADATA_TAGS = {
    271: "camera_make",
    272: "camera_model",
    305: "software",
    315: "artist",
    33432: "copyright",
    34853: "gps_info",
    36867: "date_time_original",
}


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Augmentation:
    """Caller-declared provenance for a transformed image sample.

    Attributes:
        source: Source of the image the sample was derived from,
            normalised with `Sample.identify`.
        operation: Non-empty name of the transformation.
        parameters: JSON-native transformation parameters, read-only.
        tool: Name of the tool that applied the transformation; may be
            empty.
    """

    source: str
    operation: str
    parameters: Mapping[str, Any] = dataclasses.field(default_factory=dict)
    tool: str = ""

    spelling: ClassVar[records.Spelling] = records.Spelling(
        renames={"parent_source": "parent"}
    )
    """Field names to the stored keys; `read` gives the field names back."""

    def __post_init__(self) -> None:
        """Validates and normalizes transformation provenance.

        Raises:
            ValueError: If the operation is blank, a parameter key is not a
                non-empty string, or the parameters are not JSON-native.
        """
        parent = Sample.identify(self.source)
        operation = self.operation.strip()
        tool = self.tool.strip()
        if not operation:
            logger.debug("augmentation operation must not be empty")
            raise errors.InputError("augmentation operation must not be empty")
        keys: Iterable[object] = self.parameters
        if any(not isinstance(key, str) or not key.strip() for key in keys):
            logger.debug("augmentation parameter keys must be non-empty text")
            raise errors.InputError(
                "augmentation parameter keys must be non-empty text"
            )
        try:
            normalized = json.loads(
                json.dumps(
                    dict(self.parameters), allow_nan=False, sort_keys=True
                )
            )
        except (TypeError, ValueError) as error:
            logger.debug(
                "augmentation parameters must be JSON-native", exc_info=True
            )
            raise errors.InputError(
                "augmentation parameters must be JSON-native"
            ) from error
        object.__setattr__(self, "source", parent)
        object.__setattr__(self, "operation", operation)
        object.__setattr__(self, "parameters", MappingProxyType(normalized))
        object.__setattr__(self, "tool", tool)

    @property
    def identity(self) -> str:
        """A deterministic identity string for the transformation record.

        It is the compact, key-sorted JSON of `encode`.
        """
        return json.dumps(
            self.encode(),
            sort_keys=True,
            separators=(",", ":"),
        )

    def encode(self) -> dict[str, Any]:
        """Returns JSON-native transformation provenance.

        Returns:
            A dict with `parent`, `operation`, `parameters` and `tool`.
        """
        return self.spelling.write(
            {
                "parent_source": self.source,
                "operation": self.operation,
                "parameters": dict(self.parameters),
                "tool": self.tool,
            }
        )


class Decoding(Pixels):
    """Decoding checks a sample runs: limits, bounds, identity and content hash.

    A base without fields, so the slotted `Sample` keeps its slots.
    """

    __slots__ = ()

    @staticmethod
    def validate(
        max_bytes: int | None,
        max_pixels: int | None,
    ) -> None:
        """Validates optional resource limits before reading or decoding.

        Args:
            max_bytes: Encoded size limit, or None for no limit.
            max_pixels: Decoded pixel-count limit, or None for no limit.

        Raises:
            ValueError: If a limit is neither None nor a positive integer.
        """
        for name, value in (
            ("max_bytes", max_bytes),
            ("max_pixels", max_pixels),
        ):
            candidate: object = value
            if candidate is not None and (
                not isinstance(candidate, int)
                or isinstance(candidate, bool)
                or candidate <= 0
            ):
                logger.debug("%s must be a positive integer or None", name)
                raise errors.InputError(
                    f"{name} must be a positive integer or None"
                )

    @staticmethod
    def bounds(width: int, height: int, limit: int | None, source: str) -> None:
        """Checks that decoded image dimensions are positive and within limits.

        Args:
            width: Decoded width in pixels.
            height: Decoded height in pixels.
            limit: Maximum decoded pixel count, or ``None`` for no limit.
            source: Stable source label, recorded in the error.

        Raises:
            ViolationError: If a dimension is not positive or the pixel
                count exceeds ``limit``.
        """
        if width <= 0 or height <= 0:
            logger.debug("image %s has a non-positive dimension", source)
            raise ViolationError(
                "image dimensions must be positive",
                code="empty_dimensions",
                source=source,
            )
        count = width * height
        if limit is not None and count > limit:
            logger.debug(
                "image %s has %d pixels over the limit %d", source, count, limit
            )
            raise ViolationError(
                f"image has {count} pixels; limit is {limit}",
                code="pixel_count_limit",
                source=source,
                details={"pixel_count": count, "max_pixels": limit},
            )

    @staticmethod
    def identify(source: str | pathlib.Path) -> str:
        """Returns a stable source identifier for a path or URI-like value.

        Args:
            source: A filesystem path, a value containing ``://``, or empty.

        Returns:
            ``memory://`` for an empty value, the stripped value itself when
            it contains ``://``, otherwise the absolute resolved path as a
            file URI.
        """
        value = str(source).strip()
        if not value:
            return "memory://"
        if "://" in value:
            return value
        return pathlib.Path(value).expanduser().resolve(strict=False).as_uri()

    @staticmethod
    def imprint(picture: Any, width: int, height: int) -> str:
        """Returns a format-independent hash of decoded RGBA content.

        Args:
            picture: A decoded Pillow image.
            width: Width in pixels, included in the hashed payload.
            height: Height in pixels, included in the hashed payload.

        Returns:
            The SHA-256 hex digest of a version tag, the dimensions and the
            RGBA pixel bytes.
        """
        canonical = picture.convert("RGBA")
        payload = b"scmle-image-content-v1\0"
        payload += f"{width}x{height}\0".encode("ascii")
        payload += canonical.tobytes()
        return hashlib.sha256(payload).hexdigest()

    @classmethod
    def examine(
        cls, raw: bytes, limit: int | None, source: str
    ) -> tuple[int, int, str, int, str, str, tuple[str, ...], tuple[str, ...]]:
        """Verifies and decodes an encoded image and reads its metadata.

        Args:
            raw: The encoded image payload.
            limit: Maximum decoded pixel count, or ``None`` for no limit.
            source: Stable source label, recorded in errors.

        Returns:
            Width, height, Pillow mode, channel count, format name
            (``unknown`` when Pillow names none), content hash, sorted EXIF
            tag numbers as text and sorted names of the sensitive EXIF
            fields present.

        Raises:
            ViolationError: If the payload is corrupt, cannot be decoded,
                or exceeds ``limit``.
        """
        try:
            with image.pillow.module.open(io.BytesIO(raw)) as opened:
                opened.verify()
            with image.pillow.module.open(io.BytesIO(raw)) as opened:
                width, height = opened.size
                cls.bounds(width, height, limit, source)
                mode = opened.mode
                channels = len(opened.getbands())
                name = opened.format or "unknown"
                opened.load()
                digest = cls.imprint(opened, width, height)
                tags = tuple(sorted(str(tag) for tag in opened.getexif()))
                sensitive = tuple(
                    sorted(
                        SENSITIVE_METADATA_TAGS[tag]
                        for tag in opened.getexif()
                        if tag in SENSITIVE_METADATA_TAGS
                    )
                )
        except ViolationError:
            raise
        except Exception as error:
            logger.debug(
                "image %s did not decode: %s",
                source,
                type(error).__name__,
                exc_info=True,
            )
            raise ViolationError(
                f"could not decode image: {error}",
                code="corrupt_payload",
                source=source,
                details={"exception": type(error).__name__},
            ) from error
        logger.debug(
            "decoded a %dx%d %s image with %d channels",
            width,
            height,
            name,
            channels,
        )
        return (width, height, mode, channels, name, digest, tags, sensitive)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Sample(Decoding):
    """An immutable, validated image snapshot.

    The encoded bytes are retained so a sample remains tied to the identities
    and metadata that were validated at ingestion time. ``file_hash`` hashes
    the encoded source bytes; ``content_hash`` hashes canonical decoded RGBA
    pixels and therefore supports content-based deduplication across formats.

    Attributes:
        source: Non-empty source label or URI.
        encoded_bytes: The encoded image payload.
        file_hash: SHA-256 hex digest of the encoded bytes.
        content_hash: SHA-256 hex digest of the canonical decoded pixels.
        width: Width in pixels; positive.
        height: Height in pixels; positive.
        channels: Number of colour bands; positive.
        mode: Pillow mode of the stored image.
        format: Encoded format name, or ``unknown``.
        size: Length of ``encoded``.
        label: Optional task label.
        group: Optional identity used to keep related samples in one
            split.
        tags: Sorted EXIF tag numbers present, as text.
        metadata: Sorted names of sensitive EXIF fields present.
        augmentation: Provenance if the sample is a transformed image.
    """

    source: str
    encoded: bytes = dataclasses.field(repr=False)
    file_hash: str
    content_hash: str
    width: int
    height: int
    channels: int
    mode: str
    format: str
    size: int
    label: str | int | float | bool | None = None
    group: str | None = None
    tags: tuple[str, ...] = ()
    metadata: tuple[str, ...] = ()
    augmentation: Augmentation | None = None

    spelling: ClassVar[records.Spelling] = records.Spelling(
        {
            "byte_size": "size",
            "group_id": "group",
            "exif_tags": "exif",
            "sensitive_metadata": "sensitive",
        },
        groups={"digests": {"file_hash": "file", "content_hash": "content"}},
    )
    """Field names to the stored keys; `read` gives the field names back."""

    def __post_init__(self) -> None:
        """Validates immutable identity and geometry metadata.

        Raises:
            ValueError: If source is blank, group_id is blank, byte_size
                differs from the payload length, a dimension or the channel
                count is not positive, or a hash is not 64 characters.
            TypeError: If augmentation is neither None nor an
                Augmentation.
        """
        object.__setattr__(self, "encoded", bytes(self.encoded))
        if not self.source.strip():
            logger.debug("source must not be empty")
            raise errors.InputError("source must not be empty")
        if self.group is not None and not self.group.strip():
            logger.debug("group_id must not be empty when provided")
            raise errors.InputError("group_id must not be empty when provided")
        object.__setattr__(self, "tags", tuple(self.tags))
        object.__setattr__(self, "metadata", tuple(self.metadata))
        if self.augmentation is not None and not isinstance(
            self.augmentation, Augmentation
        ):
            logger.debug("augmentation must be Augmentation or None")
            raise errors.KindError("augmentation must be Augmentation or None")
        if len(self.encoded) != self.size:
            logger.debug("byte_size does not match encoded_bytes")
            raise errors.InputError("byte_size does not match encoded_bytes")
        if self.width <= 0 or self.height <= 0:
            logger.debug("image dimensions must be positive")
            raise errors.InputError("image dimensions must be positive")
        if self.channels <= 0:
            logger.debug("channels must be positive")
            raise errors.InputError("channels must be positive")
        if (
            len(self.file_hash) != SHA256_HEX_LENGTH
            or len(self.content_hash) != SHA256_HEX_LENGTH
        ):
            logger.debug("image hashes must be SHA-256 hex digests")
            raise errors.InputError("image hashes must be SHA-256 hex digests")

    @classmethod
    def parse(
        cls,
        encoded_bytes: bytes,
        source: str = "memory://",
        max_bytes: int | None = DEFAULT_MAX_BYTES,
        max_pixels: int | None = DEFAULT_MAX_PIXELS,
        label: str | float | bool | None = None,
        group_id: str | None = None,
        augmentation: Augmentation | None = None,
    ) -> Self:
        """Builds a validated image sample from encoded bytes.

        Args:
            encoded_bytes: Complete encoded image payload.
            source: Stable source label or URI for lineage.
            max_bytes: Maximum encoded payload size, or ``None`` for no limit.
            max_pixels: Maximum decoded pixel count, or ``None`` for no limit.
            label: Optional task label retained for curation evidence.
            group_id: Optional identity used to prevent split leakage.
            augmentation: Optional caller-declared transformation provenance.

        Returns:
            A validated immutable image snapshot.

        Raises:
            ViolationError: If the payload is empty, corrupt, or too
                large. An DependencyError (Pillow missing) or a
                ValueError (invalid limit) from the helpers it calls
                propagates unchanged.
        """
        image.pillow.require("image ingestion")
        raw = bytes(encoded_bytes)
        stable = cls.identify(source)
        cls.validate(max_bytes, max_pixels)
        if not raw:
            logger.debug("image payload from %s is empty", stable)
            raise ViolationError(
                "image payload is empty",
                code="empty_payload",
                source=stable,
            )
        if max_bytes is not None and len(raw) > max_bytes:
            logger.debug(
                "image payload of %d bytes is over the limit %d",
                len(raw),
                max_bytes,
            )
            raise ViolationError(
                f"image payload is {len(raw)} bytes; limit is {max_bytes}",
                code="encoded_size_limit",
                source=stable,
                details={"byte_size": len(raw), "max_bytes": max_bytes},
            )
        (
            width,
            height,
            mode,
            channels,
            name,
            digest,
            tags,
            sensitive,
        ) = cls.examine(raw, max_pixels, stable)
        return cls(
            source=stable,
            encoded=raw,
            file_hash=hashlib.sha256(raw).hexdigest(),
            content_hash=digest,
            width=width,
            height=height,
            channels=channels,
            mode=mode,
            format=name,
            size=len(raw),
            label=label,
            group=group_id,
            tags=tags,
            metadata=sensitive,
            augmentation=augmentation,
        )

    @classmethod
    def load(
        cls,
        path: str | pathlib.Path,
        max_bytes: int | None = DEFAULT_MAX_BYTES,
        max_pixels: int | None = DEFAULT_MAX_PIXELS,
        label: str | float | bool | None = None,
        group_id: str | None = None,
        augmentation: Augmentation | None = None,
    ) -> Self:
        """Builds a validated image sample from a local file.

        Args:
            path: Path of the image file; ``~`` is expanded.
            max_bytes: Maximum file size, or ``None`` for no limit.
            max_pixels: Maximum decoded pixel count, or ``None`` for no
                limit.
            label: Optional task label retained for curation evidence.
            group_id: Optional identity used to prevent split leakage.
            augmentation: Optional caller-declared transformation provenance.

        Returns:
            A validated immutable image snapshot.

        Raises:
            ViolationError: If the file is missing, not a regular
                file, larger than ``max_bytes``, or unreadable. Failures of
                `parse`, including DependencyError, propagate.
        """
        location = pathlib.Path(path).expanduser()
        source = cls.identify(location)
        if not location.exists():
            logger.debug("image file %s was not found", source)
            raise ViolationError(
                "image file was not found",
                code="missing_file",
                source=source,
            )
        if not location.is_file():
            logger.debug("image source %s is not a regular file", source)
            raise ViolationError(
                "image source is not a regular file",
                code="not_a_file",
                source=source,
            )
        cls.validate(max_bytes, max_pixels)
        size = location.stat().st_size
        if max_bytes is not None and size > max_bytes:
            logger.debug(
                "image file of %d bytes is over the limit %d",
                size,
                max_bytes,
            )
            raise ViolationError(
                f"image file is {size} bytes; limit is {max_bytes}",
                code="encoded_size_limit",
                source=source,
                details={"byte_size": size, "max_bytes": max_bytes},
            )
        try:
            payload = location.read_bytes()
        except OSError as error:
            logger.debug(
                "image file %s could not be read", source, exc_info=True
            )
            raise ViolationError(
                f"could not read image file: {error}",
                code="read_failure",
                source=source,
            ) from error
        return cls.parse(
            payload,
            source,
            max_bytes,
            max_pixels,
            label,
            group_id,
            augmentation,
        )

    def encode(self) -> dict[str, Any]:
        """Returns JSON-compatible metadata without embedding image bytes.

        Returns:
            A dict of every field except ``encoded`` in single-word
            keys, the hashes under `digests.{file, content}`; the tag tuples
            become lists and the augmentation becomes its own dict or None.
        """
        return self.spelling.write(
            {
                "source": self.source,
                "file_hash": self.file_hash,
                "content_hash": self.content_hash,
                "width": self.width,
                "height": self.height,
                "channels": self.channels,
                "mode": self.mode,
                "format": self.format,
                "byte_size": self.size,
                "label": self.label,
                "group_id": self.group,
                "exif_tags": list(self.tags),
                "sensitive_metadata": list(self.metadata),
                "augmentation": (
                    self.augmentation.encode()
                    if self.augmentation is not None
                    else None
                ),
            }
        )
