"""The video preparer."""

from __future__ import annotations

import logging
from typing import Any
from typing import TYPE_CHECKING
from typing import TypedDict

import numpy

from scmle.contracts import errors
from scmle.contracts import modalities
from scmle.data.modalities import curation
from scmle.data.modalities import video
from scmle.pipeline.kinds import prepared

if TYPE_CHECKING:
    from collections.abc import Sequence
    from datetime import datetime

    from sklearn.linear_model import LogisticRegression

logger = logging.getLogger(__name__)

SLOT = 5
"""Feature columns of one sampled frame slot: the five frame statistics."""

FRAME_LIMITATIONS = (
    (
        "Raw frame occlusion is bounded decoded-pixel evidence, "
        "not validated motion or semantic saliency."
    ),
    (
        "Audio-video synchronization and temporal event "
        "localization are not established."
    ),
    "Score changes are associational and not causal.",
)
BLANK_LIMITATIONS = (
    ("The caller-owned decoder defines frame pixels and codec semantics."),
    (
        "Frame masks do not establish motion, synchronization, or "
        "semantic localization."
    ),
    "Score changes are associational and not causal.",
)


class Slot(TypedDict):
    """One sampled frame of a feature-row occlusion."""

    frame_index: int
    time_seconds: float
    score_delta: float


class Blank(TypedDict):
    """One sampled frame of a decoded-frame occlusion."""

    frame_index: int
    time_seconds: float
    score_delta_from_full: float


class Footage(prepared.Preparer):
    """Adapter for probed video metadata or an explicit frame decoder.

    Attributes:
        dataset: Immutable video dataset the adapter wraps.
        decoder: Caller-supplied frame decoder, or None to use container
            metadata only.
        frames: Maximum number of frames sampled per video.
        pixels: Maximum number of pixels per decoded frame.
        cutoff: Canonical observation time that separates training
            from later data, or None to split by group.
    """

    modality = modalities.Modality.VIDEO

    def __init__(
        self,
        dataset: video.Dataset,
        decoder: video.Decoder | None = None,
        frames: int = 8,
        pixels: int = 1_000_000,
        cutoff: datetime | str | None = None,
    ) -> None:
        """Binds a dataset, decoder, and optional explicit temporal policy.

        Args:
            dataset: Videos the lifecycle runs on.
            decoder: Decoder that turns encoded bytes and a frame index
                into pixels; if None, only container metadata is used.
            frames: Maximum number of frames sampled per video.
            pixels: Maximum number of pixels per decoded frame.
            cutoff: Time that separates training from later data, if
                the split must be temporal.

        Raises:
            ValueError: If `frames` or `pixels` is below 1.
        """
        if frames < 1 or pixels < 1:
            raise errors.InputError("frame bounds must be positive")
        self.dataset = dataset
        self.decoder = decoder
        self.frames = frames
        self.pixels = pixels
        self.cutoff = (
            video.Sample.timestamp(cutoff) if cutoff is not None else None
        )

    @property
    def digest(self) -> str:
        """The video corpus identity."""
        return self.dataset.digest

    @property
    def samples(self) -> tuple[video.Sample, ...]:
        """The video samples in the dataset."""
        return self.dataset.samples

    def curate(self) -> curation.Curation:
        """Builds encoding, shape, timing, and label evidence.

        Returns:
            The curation report for the dataset.
        """
        return self.dataset.curate()

    def split(self, seed: int) -> prepared.Partitions:
        """Splits by subject/session/camera group, or by time with a cutoff.

        Args:
            seed: Random seed for the group split; unused for a temporal split.

        Returns:
            Train, validation and test partitions with their group IDs. With a
            temporal cutoff, validation is empty and test holds the later data.
        """
        if self.cutoff is not None:
            temporal_result = self.dataset.cutover(self.cutoff)
            return prepared.Partitions(
                train=temporal_result.train,
                validation=(),
                test=temporal_result.future,
                groups={
                    "train": self.groups(temporal_result.train),
                    "validation": (),
                    "test": self.groups(temporal_result.future),
                },
            )
        group_result = self.dataset.split(seed=seed)
        return prepared.Partitions(
            train=group_result.train,
            validation=group_result.validation,
            test=group_result.test,
            groups=group_result.cohorts(),
        )

    def features(self, samples: Sequence[video.Sample]) -> prepared.Batch:
        """Prepares metadata or explicitly decoded temporal features.

        Args:
            samples: Videos to featurize.

        Returns:
            Batch with one row per video, identified by its source; decoded
            frame statistics if a decoder is set, otherwise container metadata.
        """
        dataset = video.Dataset(samples=tuple(samples))
        extracted = (
            dataset.summarize(
                self.decoder,
                max_frames=self.frames,
                max_frame_pixels=self.pixels,
            )
            if self.decoder is not None
            else dataset.numerize()
        )
        return prepared.Batch(
            sample_ids=tuple(extracted.sources),
            feature_names=extracted.names,
            values=extracted.materialize(),
        )

    @staticmethod
    def groups(samples: Sequence[video.Sample]) -> tuple[str, ...]:
        """Names the groups of a temporal partition.

        Args:
            samples: Videos of one partition.

        Returns:
            The sorted group IDs, a video without one counting by its source.
        """
        return tuple(
            sorted({sample.group or sample.source for sample in samples})
        )

    def sample(self, sample: video.Sample) -> str:
        """Gives the video source identity.

        Args:
            sample: Video sample.

        Returns:
            The sample's source.
        """
        return sample.source

    def label(self, sample: video.Sample) -> object | None:
        """Gives the video label.

        Args:
            sample: Video sample.

        Returns:
            The sample's label, or None if it has none.
        """
        return sample.label

    def monitor(self, observed: prepared.Preparer) -> dict[str, object]:
        """Builds curation identity and metadata drift evidence.

        Args:
            observed: Adapter over the newly observed videos.

        Returns:
            Mapping with both dataset hashes, the sample count change (observed
            minus reference) and, per profile key, whether its value differs.

        Raises:
            TypeError: If `observed` is not a `Footage`.
        """
        if not isinstance(observed, Footage):
            raise errors.KindError("observed adapter must be a Footage")
        reference = self.dataset.curate()
        current = observed.dataset.curate()
        return self.drift(reference, current)

    def remarks(self) -> tuple[str, ...]:
        """Describes video lifecycle limits.

        Returns:
            Plain statements of the representation in use and what it does not
            cover.
        """
        representation = (
            "The baseline uses caller-decoded, evenly sampled frame "
            "statistics with a bounded pixel budget."
            if self.decoder is not None
            else "The baseline uses probed container metadata and never "
            "silently decodes frames."
        )
        return (
            representation,
            (
                "Temporal, audio-video synchronization, and frame-local "
                "explanations require a decoder policy."
            ),
        )

    def elucidate(
        self,
        sample: Any,
        model: LogisticRegression,
        feature_names: Sequence[str],  # noqa: ARG002 -- overrides Preparer.elucidate
        coefficients: numpy.ndarray,  # noqa: ARG002 -- overrides Preparer.elucidate
    ) -> dict[str, object]:
        """Builds bounded temporal frame-statistics occlusion evidence.

        Args:
            sample: Video sample to explain.
            model: Fitted classifier.
            feature_names: Names of the model's features (unused).
            coefficients: Linear coefficients (unused).

        Returns:
            Mapping with the score change (zeroed minus full) per sampled frame,
            largest absolute change first, plus raw-frame occlusion evidence; or
            status "not_available" if no frame decoder is set.

        Raises:
            TypeError: If `sample` is not a `Sample`.
        """
        if not isinstance(sample, video.Sample):
            raise errors.KindError("sample must be a Sample")
        if self.decoder is None:
            return prepared.Preparer.unavailable(
                "temporal_frame_statistics_occlusion",
                "an explicit frame decoder is required",
            )
        extracted = self.features((sample,))
        frame_indices = sample.stride(self.frames)
        occlusion = Occlusion(footage=self, sample=sample, model=model)
        full_score, terms = occlusion.slots(extracted.values[0], frame_indices)
        raw_windows = occlusion.blank(full_score)
        return {
            "status": "available",
            "method": "temporal_frame_statistics_occlusion",
            "terms": terms,
            "sampled_frame_indices": list(frame_indices),
            "feature_space_only": True,
            "raw_input_occlusion": raw_windows,
            "limitations": list(FRAME_LIMITATIONS),
        }


class Blackout:
    """Decoder that zeroes one target frame and decodes every other as is.

    Attributes:
        decoder: Caller-owned frame decoder.
        target: Index of the frame decoded as zeros.
    """

    def __init__(self, decoder: video.Decoder, target: int) -> None:
        """Binds the decoder and the frame it blanks.

        Args:
            decoder: Caller-owned frame decoder.
            target: Index of the frame decoded as zeros.
        """
        self.decoder = decoder
        self.target = target

    def __call__(self, payload: bytes, index: int) -> numpy.ndarray:
        """Decodes one frame, as zeros when it is the target.

        Args:
            payload: Encoded video bytes.
            index: Index of the frame to decode.

        Returns:
            The decoded frame, or zeros of its shape for the target frame.
        """
        frame = numpy.asarray(self.decoder(payload, index))
        if index == self.target:
            return numpy.zeros_like(frame)
        return frame


class Occlusion:
    """Frame occlusion evidence for one video sample and one model.

    Attributes:
        footage: Preparer whose decoder and frame bounds apply.
        sample: Video sample to explain.
        model: Fitted classifier.
    """

    def __init__(
        self, footage: Footage, sample: video.Sample, model: LogisticRegression
    ) -> None:
        """Binds the preparer, the sample and the model.

        Args:
            footage: Preparer whose decoder and frame bounds apply.
            sample: Video sample to explain.
            model: Fitted classifier.
        """
        self.footage = footage
        self.sample = sample
        self.model = model

    def decide(self, values: numpy.ndarray) -> float:
        """Scores one feature row.

        Args:
            values: Feature row of the sample.

        Returns:
            The model's first decision value for the row.
        """
        decision = self.model.decision_function(values[None])
        return float(numpy.asarray(decision).reshape(-1)[0])

    def slots(
        self, values: numpy.ndarray, frame_indices: Sequence[int]
    ) -> tuple[float, list[Slot]]:
        """Scores the feature row with each sampled frame's statistics zeroed.

        Args:
            values: Feature row of the sample; `SLOT` statistics per frame
                slot.
            frame_indices: Indices of the sampled frames, in slot order.

        Returns:
            The decision score of the full row, and per sampled frame its
            index, time in seconds and score change (zeroed minus full),
            largest absolute change first and ties by frame index.
        """
        full = self.decide(values)
        terms: list[Slot] = []
        for slot, frame_index in enumerate(frame_indices):
            occluded = values.copy()
            occluded[slot * SLOT : (slot + 1) * SLOT] = 0.0
            terms.append(
                {
                    "frame_index": frame_index,
                    "time_seconds": frame_index / self.sample.metadata.rate,
                    "score_delta": self.decide(occluded) - full,
                }
            )
        terms.sort(
            key=lambda item: (
                -abs(float(item["score_delta"])),
                int(item["frame_index"]),
            )
        )
        return full, terms

    def blank(self, original: float) -> dict[str, object]:
        """Scores sampled decoded frames after replacing each with zeros.

        Args:
            original: Decision score with no frame masked.

        Returns:
            Mapping with one entry per sampled frame holding its index, time in
            seconds and score change (masked minus original); or status
            "not_available" if no frame decoder is set.
        """
        if self.footage.decoder is None:
            return prepared.Preparer.unavailable(
                "raw_video_frame_occlusion",
                "an explicit frame decoder is required",
            )
        frame_indices = self.sample.stride(self.footage.frames)
        return {
            "status": "available",
            "method": "raw_video_frame_occlusion",
            "windows": self.darken(frame_indices, original),
            "sampled_frame_indices": list(frame_indices),
            "baseline": "zero-valued decoded source frames",
            "feature_space_only": False,
            "limitations": list(BLANK_LIMITATIONS),
        }

    def darken(
        self, frame_indices: Sequence[int], original: float
    ) -> list[Blank]:
        """Scores the sample with each sampled frame decoded as zeros.

        Args:
            frame_indices: Indices of the sampled frames.
            original: Decision score with no frame masked.

        Returns:
            Per sampled frame its index, time in seconds and score change
            (masked minus original).

        Raises:
            OrderError: If the preparer has no frame decoder.
        """
        decoder = self.footage.decoder
        if decoder is None:
            raise errors.OrderError("an explicit frame decoder is required")
        windows: list[Blank] = []
        for target in frame_indices:
            extracted = video.Dataset(samples=(self.sample,)).summarize(
                Blackout(decoder, target),
                max_frames=self.footage.frames,
                max_frame_pixels=self.footage.pixels,
            )
            score = self.decide(extracted.materialize()[0])
            windows.append(
                {
                    "frame_index": target,
                    "time_seconds": target / self.sample.metadata.rate,
                    "score_delta_from_full": score - original,
                }
            )
        return windows
