"""Standard-library WAV decoding, statistics and encoding.

`Wav` holds one WAV payload and reads its metadata, window statistics and
PCM values; `Wav.encode` builds a payload from PCM values. Each supported
sample width is a `Width` subclass that decodes and encodes its own bytes,
so no method branches on the width.
"""

import abc
import dataclasses
import io
import logging
from typing import ClassVar
from typing import Self
import wave

import numpy

from scmle.contracts import errors
from scmle.data.modalities.audio.metadata import Metadata
from scmle.data.modalities.audio.metadata import ValidationError

logger = logging.getLogger(__name__)

WIDTH_16_BIT = 2
WIDTH_24_BIT = 3
WIDTH_32_BIT = 4
CLIPPING_LEVEL = 0.999
SILENCE_LEVEL = 0.01
MATRIX_DIMENSIONS = 2

Parameters = tuple[int, int, int, int, str, str]
"""WAV writer parameters: channels, sample width in bytes, frame rate,
frame count, compression type and compression name."""


class Width(abc.ABC):
    """One PCM sample width: how its bytes decode to and encode from [-1, 1].

    A subclass per supported width sets `size`; `Width.of` finds it through
    the class hierarchy.

    Attributes:
        size: Bytes per sample.
        scale: PCM scale reported with decoded samples.
    """

    size: ClassVar[int]
    scale: ClassVar[float]

    @classmethod
    def of(cls, size: int) -> "Width":
        """Returns the width of a sample size.

        Args:
            size: Bytes per sample.

        Returns:
            An instance of the subclass whose `size` matches.

        Raises:
            ValidationError: If no subclass handles the size (not 1, 2, 3
                or 4 bytes).
        """
        for kind in cls.__subclasses__():
            if kind.size == size:
                return kind()
        logger.debug("WAV sample width %d is unsupported", size)
        raise ValidationError(
            "WAV sample width is unsupported",
            {"code": "unsupported_sample_width", "sample_width": size},
        )

    @abc.abstractmethod
    def decode(self, raw: bytes) -> tuple[numpy.ndarray, float]:
        """Decodes little-endian PCM bytes to samples scaled to [-1, 1].

        Args:
            raw: Whole frames of PCM bytes.

        Returns:
            The samples as a float64 array and the PCM scale they were
            divided by (1.0 for 8-bit samples, which are offset by 128 and
            divided by 128).
        """

    @abc.abstractmethod
    def encode(self, clipped: numpy.ndarray) -> numpy.ndarray:
        """Rounds values in [-1, 1] to this width's integers.

        Args:
            clipped: Frame-by-channel values, already clipped to [-1, 1].

        Returns:
            The integer array whose bytes are the PCM frames.
        """


class Byte(Width):
    """Unsigned 8-bit samples, offset by 128."""

    size = 1
    scale = 1.0

    def decode(self, raw: bytes) -> tuple[numpy.ndarray, float]:
        """Decodes 8-bit PCM bytes to samples scaled to [-1, 1].

        Args:
            raw: Whole frames of PCM bytes.

        Returns:
            The samples, offset by 128 and divided by 128, and 1.0.
        """
        samples = numpy.frombuffer(raw, dtype=numpy.uint8).astype(numpy.float64)
        return (samples - 128.0) / 128.0, self.scale

    def encode(self, clipped: numpy.ndarray) -> numpy.ndarray:
        """Rounds values in [-1, 1] to unsigned 8-bit integers.

        Args:
            clipped: Frame-by-channel values, already clipped to [-1, 1].

        Returns:
            The rounded values times 127 plus 128, as uint8.
        """
        return numpy.rint(clipped * 127.0 + 128.0).astype(numpy.uint8)


class Short(Width):
    """Signed little-endian 16-bit samples."""

    size = WIDTH_16_BIT
    scale = float(2**15)

    def decode(self, raw: bytes) -> tuple[numpy.ndarray, float]:
        """Decodes 16-bit PCM bytes to samples scaled to [-1, 1].

        Args:
            raw: Whole frames of PCM bytes.

        Returns:
            The samples divided by 2**15, and 2**15.
        """
        samples = numpy.frombuffer(raw, dtype="<i2").astype(numpy.float64)
        samples /= self.scale
        return samples, self.scale

    def encode(self, clipped: numpy.ndarray) -> numpy.ndarray:
        """Rounds values in [-1, 1] to signed 16-bit integers.

        Args:
            clipped: Frame-by-channel values, already clipped to [-1, 1].

        Returns:
            The rounded values times 32767, as little-endian int16.
        """
        return numpy.rint(clipped * 32767.0).astype("<i2")


class Packed(Width):
    """Signed little-endian 24-bit samples, three bytes each."""

    size = WIDTH_24_BIT
    scale = float(2**23)

    def decode(self, raw: bytes) -> tuple[numpy.ndarray, float]:
        """Decodes 24-bit PCM bytes to samples scaled to [-1, 1].

        Args:
            raw: Whole frames of PCM bytes.

        Returns:
            The sign-extended samples divided by 2**23, and 2**23.
        """
        packed = numpy.frombuffer(raw, dtype=numpy.uint8).reshape(-1, 3)
        unsigned = (
            packed[:, 0].astype(numpy.int64)
            | (packed[:, 1].astype(numpy.int64) << 8)
            | (packed[:, 2].astype(numpy.int64) << 16)
        )
        signed = unsigned - ((unsigned & 0x800000) << 1)
        samples = signed.astype(numpy.float64)
        samples /= self.scale
        return samples, self.scale

    def encode(self, clipped: numpy.ndarray) -> numpy.ndarray:
        """Rounds values in [-1, 1] to packed 24-bit integers.

        Args:
            clipped: Frame-by-channel values, already clipped to [-1, 1].

        Returns:
            A uint8 array with a trailing axis of the three little-endian
            bytes of each rounded value times 2**23 - 1.
        """
        integer = numpy.rint(clipped * (2**23 - 1)).astype(numpy.int32)
        unsigned = integer.astype(numpy.int64) & 0xFFFFFF
        encoded = numpy.empty((*integer.shape, 3), dtype=numpy.uint8)
        encoded[..., 0] = unsigned & 0xFF
        encoded[..., 1] = (unsigned >> 8) & 0xFF
        encoded[..., 2] = (unsigned >> 16) & 0xFF
        return encoded


class Long(Width):
    """Signed little-endian 32-bit samples."""

    size = WIDTH_32_BIT
    scale = float(2**31)

    def decode(self, raw: bytes) -> tuple[numpy.ndarray, float]:
        """Decodes 32-bit PCM bytes to samples scaled to [-1, 1].

        Args:
            raw: Whole frames of PCM bytes.

        Returns:
            The samples divided by 2**31, and 2**31.
        """
        samples = numpy.frombuffer(raw, dtype="<i4").astype(numpy.float64)
        samples /= self.scale
        return samples, self.scale

    def encode(self, clipped: numpy.ndarray) -> numpy.ndarray:
        """Rounds values in [-1, 1] to signed 32-bit integers.

        Args:
            clipped: Frame-by-channel values, already clipped to [-1, 1].

        Returns:
            The rounded values times 2**31 - 1, as little-endian int32.
        """
        return numpy.rint(clipped * (2**31 - 1)).astype("<i4")


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Wav:
    """One complete WAV payload, read with the standard library.

    Attributes:
        payload: The bytes of a WAV file.
    """

    payload: bytes = dataclasses.field(repr=False)

    @staticmethod
    def invalid(error: Exception) -> ValidationError:
        """Builds the error for a payload the standard library cannot read.

        Args:
            error: The error the `wave` module raised.

        Returns:
            The validation error to raise from it.
        """
        logger.debug("audio payload is not a readable WAV file: %s", error)
        return ValidationError(
            "audio payload is not a readable WAV file",
            {"code": "invalid_wav"},
        )

    def parse(self) -> Metadata:
        """Reads the payload's metadata.

        Returns:
            The format (``wav``), sample rate, channel count, frame count
            and sample width in bytes.

        Raises:
            ValidationError: If the payload is not a readable WAV file.
        """
        try:
            with wave.open(io.BytesIO(self.payload), "rb") as opened:
                return Metadata(
                    format="wav",
                    sample_rate=opened.getframerate(),
                    channels=opened.getnchannels(),
                    frame_count=opened.getnframes(),
                    sample_width=opened.getsampwidth(),
                )
        except (EOFError, wave.Error) as error:
            raise self.invalid(error) from error

    @staticmethod
    def statistics(
        samples: numpy.ndarray,
        channels: int,
        rate: int,
        frames: int,
        scale: float,
    ) -> tuple[float, ...]:
        """Computes the signal statistics of a window of scaled samples.

        Args:
            samples: Interleaved samples scaled to [-1, 1].
            channels: Number of channels.
            rate: Frames per second.
            frames: Number of frames in the window.
            scale: PCM scale the samples were divided by.

        Returns:
            Mean, mean absolute value, RMS, peak absolute value, share of
            samples at or above 0.999 in magnitude, share at or below 0.01,
            window duration in seconds, frame count and PCM scale.

        Raises:
            ValidationError: If a statistic is not finite.
        """
        matrix = samples.reshape(-1, channels)
        absolute = numpy.abs(matrix)
        values = numpy.asarray(
            [
                float(matrix.mean()),
                float(absolute.mean()),
                float(numpy.sqrt(numpy.mean(numpy.square(matrix)))),
                float(absolute.max()),
                float(numpy.mean(absolute >= CLIPPING_LEVEL)),
                float(numpy.mean(absolute <= SILENCE_LEVEL)),
                float(frames / rate),
                float(frames),
                float(scale),
            ],
            dtype=numpy.float64,
        )
        if not numpy.isfinite(values).all():
            logger.debug("WAV signal features are not finite")
            raise ValidationError(
                "WAV signal features must be finite",
                {"code": "non_finite_features"},
            )
        return tuple(float(value) for value in values)

    @staticmethod
    def whole(raw: bytes, width: int, channels: int) -> bytes:
        """Drops a trailing partial frame.

        Args:
            raw: PCM bytes read from the payload.
            width: Bytes per sample.
            channels: Number of channels.

        Returns:
            The bytes of the complete frames.

        Raises:
            ValidationError: If no complete frame remains.
        """
        frame = width * channels
        complete = raw[: len(raw) - (len(raw) % frame)]
        if not complete:
            logger.debug("WAV payload contains no complete audio frames")
            raise ValidationError(
                "WAV payload contains no complete audio frames",
                {"code": "empty_audio_frames"},
            )
        return complete

    def extract(
        self, limit: int, start: int = 0
    ) -> tuple[tuple[float, ...], int]:
        """Extracts bounded, normalized PCM statistics from the payload.

        The returned statistics describe the bounded window beginning at
        `start`. Callers receive the observed frame count so a truncated
        boundary cannot be mistaken for a full-clip measurement.

        Args:
            limit: Largest number of frames to read; at least one.
            start: Index of the first frame to read; not negative.

        Returns:
            A pair. The first item holds nine statistics of the window, with
            samples scaled to [-1, 1]: mean, mean absolute value, RMS, peak
            absolute value, share of samples at or above 0.999 in magnitude,
            share at or below 0.01, window duration in seconds, frame count
            and PCM scale. The second item is the number of frames read.

        Raises:
            InputError: If `limit` is below one or `start` is negative.
            ValidationError: If the payload is not a readable WAV file,
                `start` is at or beyond the last frame, the window has no
                complete frame, the sample width is not 1, 2, 3 or 4 bytes,
                or a statistic is not finite.
        """
        if limit < 1:
            logger.debug("max_frames %d is below one", limit)
            raise errors.InputError("max_frames must be at least one")
        if start < 0:
            logger.debug("start_frame %d is negative", start)
            raise errors.InputError("start_frame must not be negative")
        try:
            with wave.open(io.BytesIO(self.payload), "rb") as opened:
                width = opened.getsampwidth()
                channels = opened.getnchannels()
                rate = opened.getframerate()
                if start >= opened.getnframes():
                    logger.debug(
                        "audio window start %d is beyond the frames", start
                    )
                    raise ValidationError(
                        "audio window starts beyond the available frames",
                        {
                            "code": "window_start_out_of_range",
                            "start_frame": start,
                        },
                    )
                opened.setpos(start)
                raw = opened.readframes(min(opened.getnframes() - start, limit))
        except (EOFError, wave.Error) as error:
            raise self.invalid(error) from error
        raw = self.whole(raw, width, channels)
        frames = len(raw) // (width * channels)
        samples, scale = Width.of(width).decode(raw)
        logger.debug("extracted %d frames from a WAV window", frames)
        return self.statistics(samples, channels, rate, frames, scale), frames

    def pcm(self, limit: int | None = None) -> tuple[Parameters, numpy.ndarray]:
        """Decodes the PCM values and retains the writer parameters.

        Values are normalized to ``[-1, 1]`` and shaped as frames by
        channels; a dependency-light primitive for perturbation probes, not
        a decoder.

        Args:
            limit: Frames decoded from the first (all when None), so a probe
                scoring a prefix holds only the prefix.

        Returns:
            A pair. The first item is the writer parameters as channels,
            sample width in bytes, frame rate, frame count, compression type
            and compression name. The second is a float64 array of shape
            ``(frames, channels)`` with values in [-1, 1].

        Raises:
            ValidationError: If the payload is not a readable WAV file,
                holds no complete frame, has an unsupported sample width, or
                decodes to non-finite values.
        """
        try:
            with wave.open(io.BytesIO(self.payload), "rb") as opened:
                parameters = (
                    opened.getnchannels(),
                    opened.getsampwidth(),
                    opened.getframerate(),
                    opened.getnframes(),
                    opened.getcomptype(),
                    opened.getcompname(),
                )
                raw = opened.readframes(limit or opened.getnframes())
        except (EOFError, wave.Error) as error:
            raise self.invalid(error) from error
        channels, width = parameters[0], parameters[1]
        raw = self.whole(raw, width, channels)
        values = Width.of(width).decode(raw)[0].reshape(-1, channels)
        if not numpy.isfinite(values).all():
            logger.debug("WAV PCM values are not finite")
            raise ValidationError(
                "WAV PCM values must be finite",
                {"code": "non_finite_pcm"},
            )
        return parameters, values

    @classmethod
    def encode(cls, parameters: Parameters, values: numpy.ndarray) -> Self:
        """Encodes normalized PCM values with the supplied WAV parameters.

        Values are clipped to [-1, 1] and rounded to the sample width given
        in `parameters`.

        Args:
            parameters: Writer parameters in the layout `pcm` returns:
                channels, sample width in bytes, frame rate, frame count,
                compression type and compression name.
            values: Frame-by-channel matrix of normalized values.

        Returns:
            The WAV holding the values.

        Raises:
            InputError: If `values` is not a finite two-dimensional matrix.
            ValidationError: If the sample width is not 1, 2, 3 or 4.
        """
        matrix = numpy.asarray(values, dtype=numpy.float64)
        if matrix.ndim != MATRIX_DIMENSIONS or not numpy.isfinite(matrix).all():
            logger.debug("PCM values are not a finite matrix")
            raise errors.InputError(
                "PCM values must be a finite frame-by-channel matrix"
            )
        encoded = Width.of(parameters[1]).encode(numpy.clip(matrix, -1.0, 1.0))
        payload = io.BytesIO()
        with wave.open(payload, "wb") as writer:
            writer.setparams(parameters)
            writer.writeframes(encoded.tobytes())
        return cls(payload=payload.getvalue())
