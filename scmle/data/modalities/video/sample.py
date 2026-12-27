"""Video samples, their probed metadata and source identity."""

from collections.abc import Callable
import dataclasses
from datetime import datetime
from datetime import UTC
import hashlib
import logging
import math
import pathlib
from typing import Self

import numpy

from scmle.contracts import errors

logger = logging.getLogger(__name__)

SHA256_HEX_LENGTH = 64


class VideoError(errors.DataError):
    """A video sample violates an ingestion or metadata invariant."""

    category = "video_validation"


class TemporalError(VideoError):
    """Temporal video evidence is incomplete or invalid."""


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Metadata:
    """Decoded container metadata required for bounded video profiling.

    Attributes:
        format: Non-empty container name.
        width: Frame width in pixels; positive.
        height: Frame height in pixels; positive.
        frames: Number of frames; positive.
        rate: Frame rate; positive.
        codec: Non-empty video codec name.
        tracks: Number of audio tracks; not negative.
        audio_duration_seconds: Measured audio duration, or None. Positive
            and finite when given; needs at least one audio track.
        offset: Measured audio/video offset, or None. Finite
            when given; needs at least one audio track.
        tolerance: Allowed absolute offset, or None. Finite and
            not negative when given; needs at least one audio track.
    """

    format: str
    width: int
    height: int
    frames: int
    rate: float
    codec: str
    tracks: int = 0
    audio_duration_seconds: float | None = None
    offset: float | None = None
    tolerance: float | None = None

    def __post_init__(self) -> None:
        """Validates dimensions, timing, and track counts.

        Raises:
            ValueError: If format or codec is blank, a dimension is below
                one, frame_count or frames_per_second is not positive,
                audio_tracks is negative, synchronization values are given
                without an audio track, or an audio duration, offset or
                tolerance is not finite, non-positive (duration) or
                negative (tolerance).
        """
        if not self.format.strip() or not self.codec.strip():
            logger.debug("format and codec must not be empty")
            raise errors.InputError("format and codec must not be empty")
        if self.width < 1 or self.height < 1:
            logger.debug("video dimensions must be positive")
            raise errors.InputError("video dimensions must be positive")
        if self.frames < 1 or self.rate <= 0:
            logger.debug("video frame timing must be positive")
            raise errors.InputError("video frame timing must be positive")
        if self.tracks < 0:
            logger.debug("audio_tracks must not be negative")
            raise errors.InputError("audio_tracks must not be negative")
        if self.tracks == 0 and any(
            value is not None
            for value in (
                self.audio_duration_seconds,
                self.offset,
                self.tolerance,
            )
        ):
            logger.debug(
                "synchronization metadata requires at least one audio track"
            )
            raise errors.InputError(
                "synchronization metadata requires at least one audio track"
            )
        if self.audio_duration_seconds is not None and (
            not math.isfinite(self.audio_duration_seconds)
            or self.audio_duration_seconds <= 0
        ):
            logger.debug("audio_duration_seconds must be positive")
            raise errors.InputError("audio_duration_seconds must be positive")
        if self.offset is not None and not math.isfinite(self.offset):
            logger.debug("sync_offset_seconds must be finite")
            raise errors.InputError("sync_offset_seconds must be finite")
        if self.tolerance is not None and (
            not math.isfinite(self.tolerance) or self.tolerance < 0
        ):
            logger.debug("sync_tolerance_seconds must not be negative")
            raise errors.InputError(
                "sync_tolerance_seconds must not be negative"
            )

    @property
    def seconds(self) -> float:
        """The duration in seconds implied by frame count and rate."""
        return self.frames / self.rate

    @property
    def synchrony(self) -> str:
        """The measured audio/video synchronization state.

        One of ``not_applicable`` (no audio track), ``unknown`` (audio
        duration, offset or tolerance missing), ``out_of_tolerance`` (the
        absolute offset exceeds the tolerance) or ``within_tolerance``.
        """
        if self.tracks == 0:
            return "not_applicable"
        sync_offset = self.offset
        sync_tolerance = self.tolerance
        if self.audio_duration_seconds is None:
            return "unknown"
        if sync_offset is None or sync_tolerance is None:
            return "unknown"
        if abs(sync_offset) > sync_tolerance:
            return "out_of_tolerance"
        return "within_tolerance"


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Profile:
    """Bounded data-understanding summary for one video sample.

    Attributes:
        source: Source identifier of the sample.
        format: Container name.
        codec: Video codec name.
        width: Frame width in pixels.
        height: Frame height in pixels.
        frames: Number of frames.
        rate: Frame rate.
        duration: Duration in seconds.
        tracks: Number of audio tracks.
        size: Size of the encoded payload in bytes.
        audio_duration_seconds: Measured audio duration, if any.
        offset: Measured audio/video offset, if any.
        tolerance: Allowed absolute offset, if any.
        synchrony: Synchronization state of the metadata.
        time: UTC time the clip was observed, if known.
    """

    source: str
    format: str
    codec: str
    width: int
    height: int
    frames: int
    rate: float
    duration: float
    tracks: int
    size: int
    audio_duration_seconds: float | None = None
    offset: float | None = None
    tolerance: float | None = None
    synchrony: str = "not_applicable"
    time: datetime | None = None


Decoder = Callable[[bytes, int], numpy.ndarray]
"""A caller-owned frame decoder: encoded bytes and an absolute frame index
to the decoded frame."""


class Stamp:
    """The identity checks a video sample runs: source identifier and time.

    A base without fields, so the slotted `Sample` keeps its slots.
    """

    __slots__ = ()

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
    def timestamp(value: datetime | str) -> datetime:
        """Parses and normalizes a timezone-aware observation time to UTC.

        Args:
            value: A datetime, or ISO 8601 text; a trailing ``Z`` means UTC.

        Returns:
            The same instant as a UTC datetime.

        Raises:
            TemporalError: If the text is not ISO 8601, the value is
                neither datetime nor text, or the time has no timezone.
        """
        if isinstance(value, str):
            normalized = value.strip()
            if normalized.endswith(("Z", "z")):
                normalized = normalized[:-1] + "+00:00"
            try:
                parsed = datetime.fromisoformat(normalized)
            except ValueError as error:
                logger.debug("observation time is not ISO 8601", exc_info=True)
                raise TemporalError(
                    f"invalid observation time: {value!r}",
                    {"code": "invalid_observation_time"},
                ) from error
        elif isinstance(value, datetime):
            parsed = value
        else:
            logger.debug(
                "observation time is a %s, not datetime or text",
                type(value).__name__,
            )
            raise TemporalError(
                "observation time must be datetime or text",
                {"code": "invalid_observation_time"},
            )
        if parsed.tzinfo is None or parsed.utcoffset() is None:
            logger.debug("observation time has no timezone")
            raise TemporalError(
                "observation time must be timezone-aware",
                {"code": "timezone_required"},
            )
        return parsed.astimezone(UTC)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Sample(Stamp):
    """Immutable encoded video tied to metadata observed by a probe.

    Attributes:
        source: Non-blank source label or URI.
        encoded: The non-empty encoded payload.
        file_hash: SHA-256 hex digest of the payload.
        metadata: Metadata observed by the probe.
        label: Optional task label.
        group: Optional identity used to keep related clips in one split.
        time: UTC time the clip was observed, if known.
        size: Length of the payload; set on construction.
    """

    source: str
    encoded: bytes = dataclasses.field(repr=False)
    file_hash: str
    metadata: Metadata
    label: str | int | float | bool | None = None
    group: str | None = None
    time: datetime | None = None
    size: int = dataclasses.field(init=False)

    def __post_init__(self) -> None:
        """Validates the payload and its content identity.

        Raises:
            ValueError: If source or group_id is blank, or file_hash is not
                a lowercase SHA-256 hex digest of the payload.
            VideoError: If the payload is empty.
        """
        raw = bytes(self.encoded)
        object.__setattr__(self, "encoded", raw)
        if not self.source.strip():
            logger.debug("source must not be empty")
            raise errors.InputError("source must not be empty")
        if self.group is not None and not self.group.strip():
            logger.debug("group_id must not be empty when provided")
            raise errors.InputError("group_id must not be empty when provided")
        if self.time is not None:
            object.__setattr__(
                self,
                "time",
                self.timestamp(self.time),
            )
        if not raw:
            logger.debug("video payload is empty")
            raise VideoError(
                "video payload is empty", {"code": "empty_payload"}
            )
        if len(self.file_hash) != SHA256_HEX_LENGTH or any(
            character not in "0123456789abcdef" for character in self.file_hash
        ):
            logger.debug("file_hash must be a SHA-256 hex digest")
            raise errors.InputError("file_hash must be a SHA-256 hex digest")
        if hashlib.sha256(raw).hexdigest() != self.file_hash:
            logger.debug("file_hash does not match encoded_bytes")
            raise errors.InputError("file_hash does not match encoded_bytes")
        object.__setattr__(self, "size", len(raw))

    @classmethod
    def decode(
        cls,
        encoded_bytes: bytes,
        metadata: Metadata,
        source: str = "memory://",
        max_bytes: int | None = 2 * 1024 * 1024 * 1024,
        label: str | float | bool | None = None,
        group_id: str | None = None,
        observation_time: datetime | str | None = None,
    ) -> Self:
        """Creates a sample from bytes and explicit probe output.

        Video codecs are intentionally not imported by core. A production
        adapter should record the probe version alongside the sample manifest.

        Args:
            encoded_bytes: The encoded video payload.
            metadata: Metadata produced by the caller's probe.
            source: Source label or URI, normalised with `Sample.identify`.
            max_bytes: Largest payload size in bytes, or None for no limit.
            label: Optional task label.
            group_id: Optional identity used to prevent split leakage.
            observation_time: Optional timezone-aware time, as a datetime or
                ISO 8601 text, stored in UTC.

        Returns:
            The new sample.

        Raises:
            VideoError: If the payload is empty, or exceeds
                ``max_bytes`` (or ``max_bytes`` is below one).
        """
        raw = bytes(encoded_bytes)
        if not raw:
            logger.debug("video payload is empty")
            raise VideoError(
                "video payload is empty", {"code": "empty_payload"}
            )
        if max_bytes is not None and (max_bytes < 1 or len(raw) > max_bytes):
            logger.debug(
                "video payload of %d bytes is over the limit %d",
                len(raw),
                max_bytes,
            )
            raise VideoError(
                "video payload exceeds the configured byte limit",
                {
                    "code": "encoded_size_limit",
                    "byte_size": len(raw),
                    "max_bytes": max_bytes,
                },
            )
        return cls(
            source=cls.identify(source),
            encoded=raw,
            file_hash=hashlib.sha256(raw).hexdigest(),
            metadata=metadata,
            label=label,
            group=group_id,
            time=(
                cls.timestamp(observation_time)
                if observation_time is not None
                else None
            ),
        )

    def stride(self, count: int) -> tuple[int, ...]:
        """Returns deterministic, evenly spaced frame indices.

        Args:
            count: Largest number of indices to return; at least one.

        Returns:
            Ascending frame indices from the first to the last frame,
            numbering ``min(count, frames)``.

        Raises:
            ValueError: If ``count`` is below one.
        """
        if count < 1:
            logger.debug("frame count %d is below one", count)
            raise errors.InputError("max_frames must be positive")
        total = self.metadata.frames
        return tuple(
            int(index)
            for index in numpy.linspace(
                0, total - 1, min(count, total), dtype=int
            )
        )

    def read(self, decoder: Decoder, index: int) -> numpy.ndarray:
        """Decodes one frame as it comes from the caller's decoder.

        Args:
            decoder: Caller-owned frame decoder.
            index: Absolute index of the frame to decode.

        Returns:
            The decoded frame, unchecked.

        Raises:
            VideoError: If the decoder fails.
        """
        try:
            return numpy.asarray(decoder(self.encoded, index))
        except Exception as error:
            logger.debug(
                "frame %d did not decode: %s",
                index,
                type(error).__name__,
                exc_info=True,
            )
            raise VideoError(
                "video frame decoding failed",
                {
                    "code": "frame_decode_failed",
                    "source": self.source,
                    "frame_index": index,
                },
            ) from error

    def measure(
        self, decoder: Decoder, index: int, limit: int
    ) -> numpy.ndarray:
        """Decodes one frame and checks it against the probed metadata.

        Args:
            decoder: Caller-owned frame decoder.
            index: Absolute index of the frame to decode.
            limit: Maximum number of decoded array elements, including
                channels.

        Returns:
            The frame as a finite float64 array.

        Raises:
            VideoError: If decoding fails, or the frame is not 2-D or 3-D,
                is empty or larger than ``limit``, exceeds the probed
                dimensions, or contains non-finite values.
        """
        where = {"source": self.source, "frame_index": index}
        frame = self.read(decoder, index)
        if frame.ndim not in {2, 3}:
            logger.debug("frame %d has %d dimensions", index, frame.ndim)
            raise VideoError(
                "decoded video frames must be grayscale or channel-last",
                {
                    "code": "invalid_frame_shape",
                    **where,
                    "shape": list(frame.shape),
                },
            )
        if frame.size < 1 or frame.size > limit:
            logger.debug(
                "frame %d holds %d elements; limit %d",
                index,
                frame.size,
                limit,
            )
            raise VideoError(
                "decoded video frame exceeds the configured pixel limit",
                {
                    "code": "frame_pixel_limit",
                    **where,
                    "pixel_count": int(frame.size),
                    "max_frame_pixels": limit,
                },
            )
        if (
            frame.shape[0] > self.metadata.height
            or frame.shape[1] > self.metadata.width
        ):
            logger.debug("frame %d exceeds the probed dimensions", index)
            raise VideoError(
                "decoded video frame exceeds probed dimensions",
                {
                    "code": "frame_dimension_mismatch",
                    **where,
                    "shape": list(frame.shape),
                    "declared": [self.metadata.height, self.metadata.width],
                },
            )
        numeric = numpy.asarray(frame, dtype=numpy.float64)
        if not numpy.isfinite(numeric).all():
            logger.debug("frame %d holds non-finite values", index)
            raise VideoError(
                "decoded video frame contains non-finite values",
                {"code": "non_finite_frame", **where},
            )
        return numeric

    def profile(self) -> Profile:
        """Returns bounded metadata suitable for curation and data cards.

        Returns:
            The profile of this sample.
        """
        return Profile(
            source=self.source,
            format=self.metadata.format,
            codec=self.metadata.codec,
            width=self.metadata.width,
            height=self.metadata.height,
            frames=self.metadata.frames,
            rate=self.metadata.rate,
            duration=self.metadata.seconds,
            tracks=self.metadata.tracks,
            size=self.size,
            audio_duration_seconds=self.metadata.audio_duration_seconds,
            offset=self.metadata.offset,
            tolerance=self.metadata.tolerance,
            synchrony=self.metadata.synchrony,
            time=self.time,
        )
