"""Profiling and curation of an audio collection."""

from collections.abc import Sequence
import logging
from typing import Any

from scmle.contracts import data
from scmle.data.modalities.audio.metadata import Profile
from scmle.data.modalities.audio.metadata import Transcript
from scmle.data.modalities.audio.sample import Sample
from scmle.data.modalities.curation import Curation

logger = logging.getLogger(__name__)


class Survey:
    """Profiling and curation of an audio collection.

    Attributes:
        samples: The samples, in caller order.
        digest: Content hash of the dataset.
    """

    __slots__ = ()

    samples: tuple[Sample, ...]
    digest: str

    def profiles(self) -> tuple[Profile, ...]:
        """Returns profiles in sample order for deterministic curation.

        Returns:
            One profile per sample.
        """
        return tuple(sample.profile() for sample in self.samples)

    def confidence(
        self, transcripts: Sequence[Transcript]
    ) -> list[data.Finding]:
        """Builds the finding on transcripts that carry no confidence.

        Args:
            transcripts: The transcripts of the samples, where present.

        Returns:
            One warning when a transcript has no confidence on itself or on
            any segment; otherwise nothing.
        """
        missing = sum(
            transcript.confidence is None
            and all(
                segment.confidence is None for segment in transcript.segments
            )
            for transcript in transcripts
        )
        if not missing:
            return []
        return [
            Curation.flaw(
                "quality.audio-transcript-confidence-missing",
                data.Severity.WARNING,
                {
                    "sources": [
                        sample.source
                        for sample in self.samples
                        if sample.transcript is not None
                    ]
                },
                {"sample_count": missing},
                "Obtain confidence from the transcript provider or "
                "record why confidence is unavailable before using "
                "transcript-dependent claims.",
                blocking=False,
            )
        ]

    def drift(
        self,
        formats: list[str],
        rates: list[int],
        channels: list[int],
    ) -> list[data.Finding]:
        """Builds the findings on format, sample-rate and channel drift.

        Args:
            formats: Sorted distinct formats.
            rates: Sorted distinct sample rates.
            channels: Sorted distinct channel counts.

        Returns:
            A warning when there is more than one format, then one when
            there is more than one sample rate or channel count.
        """
        sources = [profile.source for profile in self.profiles()]
        findings = []
        if len(formats) > 1:
            findings.append(
                Curation.flaw(
                    "quality.audio-format-drift",
                    data.Severity.WARNING,
                    {"sources": sources},
                    {"formats": formats},
                    "Select an explicit codec normalization policy before "
                    "training.",
                    blocking=False,
                )
            )
        if len(rates) > 1 or len(channels) > 1:
            findings.append(
                Curation.flaw(
                    "quality.audio-shape-drift",
                    data.Severity.WARNING,
                    {"sources": sources},
                    {
                        "sample_rates": rates,
                        "channels": channels,
                    },
                    "Resample or channel-normalize with the transformation "
                    "recorded.",
                    blocking=False,
                )
            )
        return findings

    @staticmethod
    def risks(
        digest: str,
        labels: dict[str, int],
        conflicts: Sequence[Any],
    ) -> list[data.Finding]:
        """Builds the label risk findings of an audio curation.

        Args:
            digest: Content hash of the dataset.
            labels: Label counts.
            conflicts: Groups of identical content with conflicting labels.

        Returns:
            A warning for a mix of labelled and unlabelled clips, then a
            blocking finding for conflicting labels.
        """
        findings = []
        if "unlabeled" in labels and len(labels) > 1:
            findings.append(
                Curation.flaw(
                    "risk.audio-mixed-label-state",
                    data.Severity.WARNING,
                    {"dataset": digest},
                    {"label_counts": labels},
                    "Declare whether unlabeled clips are valid for the "
                    "intended task.",
                    blocking=False,
                )
            )
        if conflicts:
            findings.append(
                Curation.flaw(
                    "risk.audio-conflicting-duplicate-labels",
                    data.Severity.ERROR,
                    {"dataset": digest},
                    {"groups": list(conflicts)},
                    "Resolve the label conflict or explicitly exclude the "
                    "affected audio content.",
                    blocking=True,
                )
            )
        return findings

    @staticmethod
    def transcription(
        transcripts: Sequence[Transcript], count: int
    ) -> dict[str, float | list[str] | None]:
        """Summarises the transcripts of a dataset for its curation profile.

        Args:
            transcripts: The transcripts present.
            count: Number of samples in the dataset.

        Returns:
            Coverage, sorted sources, providers and languages, the
            confidence range over transcripts and segments (None when no
            confidence is known) and the segment count.
        """
        confidences = [
            value
            for transcript in transcripts
            for value in (
                [transcript.confidence]
                + [segment.confidence for segment in transcript.segments]
            )
            if value is not None
        ]
        return {
            "transcript_coverage": len(transcripts) / count,
            "transcript_sources": sorted(
                {transcript.source for transcript in transcripts}
            ),
            "transcript_providers": sorted(
                {transcript.provider for transcript in transcripts}
            ),
            "transcript_languages": sorted(
                {transcript.language for transcript in transcripts}
            ),
            "transcript_confidence_min": (
                min(confidences) if confidences else None
            ),
            "transcript_confidence_max": (
                max(confidences) if confidences else None
            ),
            "transcript_segment_count": sum(
                len(transcript.segments) for transcript in transcripts
            ),
        }

    def curate(self) -> Curation:
        """Builds reviewable metadata and compatibility findings.

        Returns:
            A curation report for modality ``audio`` with format, sample
            rate, channel, duration, label and transcript statistics, and
            findings for missing transcript confidence, format drift,
            sample-rate or channel drift, mixed labelled and unlabelled
            clips, and conflicting labels.
        """
        profiles = self.profiles()
        formats = sorted({profile.format for profile in profiles})
        rates = sorted({profile.sample_rate for profile in profiles})
        channels = sorted({profile.channels for profile in profiles})
        durations = [profile.duration_seconds for profile in profiles]
        labels = Curation.tally(sample.label for sample in self.samples)
        conflicts = Curation.conflict(
            (sample.file_hash, sample.source, sample.label)
            for sample in self.samples
        )
        transcripts = [
            sample.transcript
            for sample in self.samples
            if sample.transcript is not None
        ]
        findings = self.confidence(transcripts)
        findings.extend(self.drift(formats, rates, channels))
        logger.info(
            "curated %d audio samples: %d quality findings, %d conflicts",
            len(self.samples),
            len(findings),
            len(conflicts),
        )
        return Curation(
            modality="audio",
            dataset_hash=self.digest,
            samples=len(self.samples),
            profile={
                "formats": formats,
                "sample_rates": rates,
                "channels": channels,
                "duration_min_seconds": min(durations),
                "duration_max_seconds": max(durations),
                "duration_mean_seconds": sum(durations) / len(durations),
                "total_bytes": sum(profile.byte_size for profile in profiles),
                "label_counts": labels,
                "conflicting_label_groups": list(conflicts),
                **self.transcription(transcripts, len(self.samples)),
            },
            findings=tuple(findings),
            risk_findings=tuple(self.risks(self.digest, labels, conflicts)),
        )
