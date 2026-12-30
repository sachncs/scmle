"""The WAV-capable audio preparer."""

from __future__ import annotations

import dataclasses
import io
import logging
import math
from typing import Any
from typing import TYPE_CHECKING
from typing import TypedDict
import wave

import numpy

from scmle.contracts import errors
from scmle.contracts import modalities
from scmle.data.modalities import audio
from scmle.data.modalities import curation
from scmle.pipeline.kinds import prepared

if TYPE_CHECKING:
    from collections.abc import Sequence

    from sklearn.linear_model import LogisticRegression

logger = logging.getLogger(__name__)

LEVELS = 8
"""Most signal-to-noise ratios one noise explanation evaluates.

Each level rescores the sample once, so the bound caps a noise explanation
at eight model calls: a cost bound, not an estimate from data.
"""

CEILING = 120.0
"""Highest signal-to-noise ratio accepted, in dB.

16-bit PCM has a dynamic range of about 96 dB; 120 dB (24-bit range less
a margin) bounds every recording the WAV decoder accepts.
"""

REMARKS = (
    (
        "Signal features are bounded WAV statistics; non-WAV codecs "
        "require an explicit decoder adapter."
    ),
    (
        "The baseline does not claim transcript, speaker, or "
        "time-local explanations."
    ),
)
WINDOW_LIMITATIONS = (
    (
        "Raw waveform windows are bounded occlusion evidence, not "
        "validated waveform saliency."
    ),
    ("The score is associational and does not establish a causal audio event."),
)
NOISE_LIMITATIONS = (
    (
        "Synthetic white noise is a repeatable stressor, not a "
        "model of every recording environment."
    ),
    ("Score changes do not establish perceptual quality or causal robustness."),
    (
        "Clipping is measured after mixing and must be reviewed "
        "before interpreting low-SNR results."
    ),
)
PROBED = 100_000
"""Frames the noise probe decodes: the features it scores read the first
100,000 frames (`audio.Dataset.prepare`), so later frames cannot
move its score, and decoding them only cost memory (register row MM-18)."""
SILENCE_LIMITATIONS = (
    ("The model consumes bounded aggregate signal features after masking."),
    (
        "This does not establish transcript, speaker, event, or "
        "causal attribution."
    ),
)


class Span(TypedDict):
    """One time window of a WAV sample and its score."""

    start_seconds: float
    end_seconds: float
    start_frame: int
    frames_observed: int
    score: float
    score_delta_from_full: float


class Audio(prepared.Preparer):
    """Adapter for WAV-capable audio samples and explicit codec probes.

    Attributes:
        dataset: Immutable audio dataset the adapter wraps.
    """

    modality = modalities.Modality.AUDIO

    def __init__(self, dataset: audio.Dataset) -> None:
        """Binds an immutable audio dataset.

        Args:
            dataset: Audio the lifecycle runs on.
        """
        self.dataset = dataset

    @property
    def digest(self) -> str:
        """The audio corpus identity."""
        return self.dataset.digest

    @property
    def samples(self) -> tuple[audio.Sample, ...]:
        """The audio samples in the dataset."""
        return self.dataset.samples

    def curate(self) -> curation.Curation:
        """Builds codec, signal shape, duration, and label evidence.

        Returns:
            The curation report for the dataset.
        """
        return self.dataset.curate()

    def split(self, seed: int) -> prepared.Partitions:
        """Splits by speaker/session group.

        Args:
            seed: Random seed for the split.

        Returns:
            Train, validation and test partitions, with the dataset's group IDs
            under `groups`.
        """
        result = self.dataset.split(seed=seed)
        return prepared.Partitions(
            train=result.train,
            validation=result.validation,
            test=result.test,
            groups=result.cohorts(),
        )

    def features(self, samples: Sequence[audio.Sample]) -> prepared.Batch:
        """Prepares bounded WAV signal statistics.

        Args:
            samples: Audio samples to featurize.

        Returns:
            Batch with one row per sample, identified by its source.
        """
        extracted = audio.Dataset(samples=tuple(samples)).prepare()
        return prepared.Batch(
            sample_ids=tuple(extracted.sources),
            feature_names=extracted.names,
            values=extracted.materialize(),
        )

    def sample(self, sample: audio.Sample) -> str:
        """Gives the audio source identity.

        Args:
            sample: Audio sample.

        Returns:
            The sample's source.
        """
        return sample.source

    def label(self, sample: audio.Sample) -> object | None:
        """Gives the audio label.

        Args:
            sample: Audio sample.

        Returns:
            The sample's label, or None if it has none.
        """
        return sample.label

    def monitor(self, observed: prepared.Preparer) -> dict[str, object]:
        """Builds curation identity and profile drift evidence.

        Args:
            observed: Adapter over the newly observed audio.

        Returns:
            Mapping with both dataset hashes, the sample count change (observed
            minus reference) and, per profile key, whether its value differs.

        Raises:
            KindError: If `observed` is not an `Audio`.
        """
        if not isinstance(observed, Audio):
            raise errors.KindError("observed adapter must be an AudioPreparer")
        return self.drift(self.dataset.curate(), observed.dataset.curate())

    def remarks(self) -> tuple[str, ...]:
        """Describes audio lifecycle limits.

        Returns:
            Plain statements of what the representation does not claim.
        """
        return REMARKS

    def elucidate(
        self,
        sample: Any,
        model: LogisticRegression,
        feature_names: Sequence[str],  # noqa: ARG002 -- overrides Preparer.elucidate
        coefficients: numpy.ndarray,  # noqa: ARG002 -- overrides Preparer.elucidate
    ) -> dict[str, object]:
        """Builds bounded time-local score evidence for WAV samples.

        Args:
            sample: Audio sample to explain.
            model: Fitted classifier.
            feature_names: Names of the model's features (unused).
            coefficients: Linear coefficients (unused).

        Returns:
            Mapping with the model's decision score for up to eight consecutive
            time windows of the sample, raw-waveform occlusion scores and a
            noise robustness probe; or a mapping with status "not_available" if
            the sample is not WAV.

        Raises:
            KindError: If `sample` is not a `Sample`.
        """
        if not isinstance(sample, audio.Sample):
            raise errors.KindError("sample must be an Sample")
        if sample.metadata.format.lower() != "wav":
            return self.unavailable(
                "time_local_wav_window_score",
                "an explicit WAV decoder is required",
            )
        probe = Probe(preparer=self, sample=sample, model=model)
        width, full, windows = probe.timeline(
            self.features((sample,)).values[0]
        )
        return {
            "status": "available",
            "method": "time_local_wav_window_score",
            "window_count": len(windows),
            "windows": windows,
            "feature_space_only": True,
            "raw_input_occlusion": probe.silence(full, width),
            "background_noise_robustness": probe.perturb(full),
            "limitations": list(WINDOW_LIMITATIONS),
        }


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Probe:
    """Perturbation probes of one WAV sample under one fitted model.

    Attributes:
        preparer: Preparer that featurizes the perturbed samples.
        sample: WAV audio sample to explain.
        model: Fitted classifier whose decision score is tracked.
    """

    preparer: Audio
    sample: audio.Sample
    model: LogisticRegression

    def decide(self, features: numpy.ndarray) -> float:
        """The model's decision score of the first feature row.

        Args:
            features: Feature rows.

        Returns:
            The first row's decision score.
        """
        return float(
            numpy.asarray(self.model.decision_function(features)).reshape(-1)[0]
        )

    def timeline(self, row: numpy.ndarray) -> tuple[int, float, list[Span]]:
        """Scores up to eight consecutive time windows of the sample.

        Args:
            row: Feature row of the whole sample.

        Returns:
            The number of frames per window, the decision score of the whole
            sample, and per window its bounds in seconds and frames, its
            score and its score change from the whole sample.
        """
        metadata = self.sample.metadata
        count = min(8, metadata.frame_count)
        width = max(1, int(numpy.ceil(metadata.frame_count / count)))
        full = self.decide(row[None])
        windows: list[Span] = []
        for start in range(0, metadata.frame_count, width):
            extracted = audio.Dataset(samples=(self.sample,)).prepare(
                max_frames=width,
                start_frame=start,
            )
            score = self.decide(extracted.materialize()[0][None])
            windows.append(
                {
                    "start_seconds": start / metadata.sample_rate,
                    "end_seconds": min(
                        metadata.frame_count, start + extracted.observed[0]
                    )
                    / metadata.sample_rate,
                    "start_frame": start,
                    "frames_observed": extracted.observed[0],
                    "score": score,
                    "score_delta_from_full": score - full,
                }
            )
        return width, full, windows

    def perturb(
        self,
        original: float,
        snr: tuple[float, ...] = (20.0, 10.0, 0.0),
        seed: int = 0,
    ) -> dict[str, object]:
        """Measures bounded score changes under deterministic additive noise.

        This is a reproducible perturbation probe for the current linear
        baseline. It is not a perceptual speech-quality test, a denoising
        system, or evidence that the model is robust to real recording noise.

        Args:
            original: Decision score of the unperturbed sample.
            snr: Requested signal-to-noise ratios in decibels; one to eight
                finite values in [0, 120].
            seed: Seed of the noise generator.

        Returns:
            Mapping with one scenario per requested ratio holding the observed
            ratio, the score, its change from `original` and the share of
            clipped values over the `PROBED` frames scored; or status
            "not_available" if the sample is not WAV or is silent there.

        Raises:
            InputError: If `snr` is empty, has more than eight values, or
                holds a value outside [0, 120].
        """
        method = "deterministic_additive_background_noise"
        if self.sample.metadata.format.lower() != "wav":
            return self.preparer.unavailable(
                method, "an explicit WAV decoder is required"
            )
        if not snr or len(snr) > LEVELS:
            raise errors.InputError(
                "snr_db must contain between one and eight values"
            )
        if any(
            not numpy.isfinite(value) or value < 0.0 or value > CEILING
            for value in snr
        ):
            raise errors.InputError(
                "snr_db values must be finite and in [0, 120]"
            )
        parameters, values = audio.Wav(payload=self.sample.encoded).pcm(PROBED)
        level = float(numpy.sqrt(numpy.mean(numpy.square(values))))
        if level <= 0.0:
            return self.preparer.unavailable(method, "source signal is silent")
        randomizer = numpy.random.default_rng(seed)
        scenarios = [
            self.scenario(
                (parameters, values, level), (requested, randomizer, original)
            )
            for requested in snr
        ]
        return {
            "status": "available",
            "method": method,
            "seed": seed,
            "scenarios": scenarios,
            "feature_space_only": False,
            "limitations": list(NOISE_LIMITATIONS),
        }

    def scenario(
        self,
        signal: tuple[Any, numpy.ndarray, float],
        noise: tuple[float, numpy.random.Generator, float],
    ) -> dict[str, object]:
        """Scores the sample after mixing in white noise at one ratio.

        Args:
            signal: The sample's WAV parameters, PCM values and RMS level.
            noise: The requested signal-to-noise ratio in decibels, the noise
                generator, and the decision score of the clean sample.

        Returns:
            The requested and observed ratios, the score, its change from the
            clean score and the share of clipped values.
        """
        parameters, values, level = signal
        requested, randomizer, original = noise
        spread = level / (10.0 ** (requested / 20.0))
        mixed = values + randomizer.normal(0.0, spread, size=values.shape)
        clipping = float(numpy.mean(numpy.abs(mixed) > 1.0))
        perturbed = audio.Sample.decode(
            audio.Wav.encode(parameters, mixed).payload,
            source=f"{self.sample.source}#noise-{requested:g}",
            label=self.sample.label,
            group_id=self.sample.group,
            transcript=self.sample.transcript,
        )
        score = self.decide(self.preparer.features((perturbed,)).values)
        observed = float(numpy.sqrt(numpy.mean(numpy.square(mixed - values))))
        return {
            "requested_snr_db": requested,
            "observed_snr_db": 20.0 * math.log10(level / observed),
            "score": score,
            "score_delta_from_clean": score - original,
            "clipping_fraction": clipping,
        }

    def silence(self, original: float, width: int) -> dict[str, object]:
        """Scores source PCM windows after replacing them with silence.

        Args:
            original: Decision score of the unmasked sample.
            width: Number of PCM frames in each window.

        Returns:
            Mapping with one entry per window holding its frame and second
            bounds and the score change (masked score minus original); or
            status "not_available" if the sample width is unknown.
        """
        metadata = self.sample.metadata
        if metadata.sample_width is None:
            return self.preparer.unavailable(
                "raw_wav_waveform_window_occlusion",
                "sample width is required to mask PCM frames",
            )
        with wave.open(io.BytesIO(self.sample.encoded), "rb") as opened:
            parameters = opened.getparams()
            frames = bytearray(opened.readframes(metadata.frame_count))
        windows: list[dict[str, object]] = []
        for start in range(0, metadata.frame_count, width):
            end = min(metadata.frame_count, start + width)
            masked = self.mute(parameters, frames, (start, end))
            score = self.decide(self.preparer.features((masked,)).values)
            windows.append(
                {
                    "start_frame": start,
                    "end_frame": end,
                    "start_seconds": start / metadata.sample_rate,
                    "end_seconds": end / metadata.sample_rate,
                    "score_delta_from_full": score - original,
                }
            )
        return {
            "status": "available",
            "method": "raw_wav_waveform_window_occlusion",
            "windows": windows,
            "sample_rate": metadata.sample_rate,
            "frame_count": metadata.frame_count,
            "baseline": "silence replacement in source PCM frames",
            "feature_space_only": False,
            "limitations": list(SILENCE_LIMITATIONS),
        }

    def mute(
        self, parameters: Any, frames: bytearray, window: tuple[int, int]
    ) -> audio.Sample:
        """Replaces one window of the sample's PCM frames with silence.

        Args:
            parameters: The sample's WAV parameters.
            frames: The sample's PCM frames; left unchanged.
            window: First frame and the frame after the last.

        Returns:
            A sample with the same source, label and group whose frames in
            the window are silent.
        """
        start, end = window
        width = parameters.sampwidth * parameters.nchannels
        quiet = 128 if parameters.sampwidth == 1 else 0
        masked = frames.copy()
        masked[start * width : end * width] = (
            bytes([quiet]) * width * (end - start)
        )
        payload = io.BytesIO()
        with wave.open(payload, "wb") as writer:
            writer.setparams(parameters)
            writer.writeframes(bytes(masked))
        return audio.Sample.decode(
            payload.getvalue(),
            source=self.sample.source,
            label=self.sample.label,
            group_id=self.sample.group,
        )
