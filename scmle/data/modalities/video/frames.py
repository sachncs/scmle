"""Numeric video features from probed metadata and decoded frames."""

import logging

import numpy

from scmle.contracts import errors
from scmle.data.modalities.video.evidence import Features
from scmle.data.modalities.video.sample import Decoder
from scmle.data.modalities.video.sample import Sample
from scmle.data.modalities.video.sample import VideoError

logger = logging.getLogger(__name__)


class Frames:
    """Numeric features of a video collection.

    Attributes:
        samples: The samples, in caller order.
    """

    __slots__ = ()

    samples: tuple[Sample, ...]

    def numerize(self) -> Features:
        """Prepares deterministic numeric features from probed metadata.

        This method never decodes or samples frames. Frame-based features
        need an explicit decoder, sampling policy and resource budget; see
        `summarize`.

        Returns:
            One row of ten features per sample: duration in seconds, width,
            height, pixel count, aspect ratio, frame count, frame rate,
            audio track count, byte size and bytes per frame.

        Raises:
            VideoError: If a feature is not finite.
        """
        names = (
            "duration_seconds",
            "width",
            "height",
            "pixel_count",
            "aspect_ratio",
            "frame_count",
            "frames_per_second",
            "audio_tracks",
            "byte_size",
            "bytes_per_frame",
        )
        rows = []
        for sample in self.samples:
            metadata = sample.metadata
            rows.append(
                (
                    metadata.seconds,
                    float(metadata.width),
                    float(metadata.height),
                    float(metadata.width * metadata.height),
                    metadata.width / metadata.height,
                    float(metadata.frames),
                    metadata.rate,
                    float(metadata.tracks),
                    float(sample.size),
                    sample.size / metadata.frames,
                )
            )
        values: numpy.ndarray = numpy.asarray(rows, dtype=numpy.float64)
        if not numpy.isfinite(values).all():
            logger.debug("video metadata features are not finite")
            raise VideoError(
                "video metadata features must be finite",
                {"code": "non_finite_features"},
            )
        return Features(
            sources=tuple(sample.source for sample in self.samples),
            names=names,
            values=tuple(
                tuple(float(value) for value in row) for row in values
            ),
        )

    def summarize(
        self,
        decoder: Decoder,
        max_frames: int = 8,
        max_frame_pixels: int = 1_000_000,
    ) -> Features:
        """Prepares bounded temporal statistics through an explicit decoder.

        The core package does not select or import a video codec. The caller
        supplies a decoder that accepts encoded bytes and an absolute frame
        index. The contract samples evenly spaced frames, validates each
        decoded array, and records the selected indices beside the features.
        Each sampled frame contributes mean, standard deviation, minimum,
        maximum, and an observation flag; absent frame slots are zero-filled.

        Args:
            decoder: Caller-owned frame decoder.
            max_frames: Maximum number of frames decoded per sample.
            max_frame_pixels: Maximum number of decoded array elements per
                frame, including channels.

        Returns:
            Numeric frame-statistics features with temporal provenance.

        Raises:
            TypeError: If ``decoder`` is not callable.
            ValueError: If ``max_frames`` or ``max_frame_pixels`` is below
                one.
            VideoError: If a decoded frame violates its metadata
                or cannot be converted to finite numeric values.
        """
        if not callable(decoder):
            logger.debug("decoder is not callable")
            raise errors.KindError("decoder must be callable")
        if max_frames < 1 or max_frame_pixels < 1:
            logger.debug(
                "frame bounds %d and %d are not positive",
                max_frames,
                max_frame_pixels,
            )
            raise errors.InputError("frame bounds must be positive")
        statistics = ("mean", "std", "min", "max", "observed")
        names = tuple(
            f"frame[{slot}].{name}"
            for slot in range(max_frames)
            for name in statistics
        )
        rows: list[tuple[float, ...]] = []
        sampled: list[tuple[int, ...]] = []
        for sample in self.samples:
            indices = sample.stride(max_frames)
            values = numpy.zeros(
                max_frames * len(statistics), dtype=numpy.float64
            )
            for slot, index in enumerate(indices):
                numeric = sample.measure(decoder, index, max_frame_pixels)
                start = slot * len(statistics)
                values[start : start + len(statistics)] = (
                    float(numeric.mean()),
                    float(numeric.std()),
                    float(numpy.min(numeric)),
                    float(numpy.max(numeric)),
                    1.0,
                )
            rows.append(tuple(float(value) for value in values))
            sampled.append(indices)
        logger.debug(
            "summarized %d videos over %d frames each",
            len(self.samples),
            max_frames,
        )
        return Features(
            sources=tuple(sample.source for sample in self.samples),
            names=names,
            values=tuple(rows),
            frames=tuple(sampled),
        )
