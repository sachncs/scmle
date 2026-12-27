"""Profiling and curation of a video collection."""

from collections.abc import Sequence
import logging
from typing import Any

from scmle.contracts import data
from scmle.data.modalities.curation import Curation
from scmle.data.modalities.video.sample import Profile
from scmle.data.modalities.video.sample import Sample

logger = logging.getLogger(__name__)


class Survey:
    """Profiling and curation of a video collection.

    Attributes:
        samples: The samples, in caller order.
        digest: Content hash of the dataset.
    """

    __slots__ = ()

    samples: tuple[Sample, ...]
    digest: str

    def synchronization(self) -> list[data.Finding]:
        """Builds the findings on audio/video synchronization.

        Returns:
            A blocking finding when a clip is out of tolerance, then a
            warning when a clip's synchronization is unknown.
        """
        findings = []
        outside = [
            sample.source
            for sample in self.samples
            if sample.metadata.synchrony == "out_of_tolerance"
        ]
        unknown = [
            sample.source
            for sample in self.samples
            if sample.metadata.synchrony == "unknown"
        ]
        if outside:
            findings.append(
                Curation.flaw(
                    "quality.video-audio-sync-out-of-tolerance",
                    data.Severity.ERROR,
                    {"sources": outside},
                    {"count": len(outside)},
                    "Align audio and video or exclude synchronization-"
                    "dependent tasks from the capability declaration.",
                    blocking=True,
                )
            )
        if unknown:
            findings.append(
                Curation.flaw(
                    "quality.video-audio-sync-unknown",
                    data.Severity.WARNING,
                    {"sources": unknown},
                    {"count": len(unknown)},
                    "Supply measured audio duration, offset, and tolerance "
                    "before making audio-video timing claims.",
                    blocking=False,
                )
            )
        return findings

    def drift(
        self,
        formats: list[str],
        codecs: list[str],
        dimensions: list[tuple[int, int]],
    ) -> list[data.Finding]:
        """Builds the findings on encoding and dimension drift.

        Args:
            formats: Sorted distinct container names.
            codecs: Sorted distinct codec names.
            dimensions: Sorted distinct (width, height) pairs.

        Returns:
            A warning when there is more than one format or codec, then one
            when there is more than one frame size.
        """
        findings = []
        sources = [sample.source for sample in self.samples]
        if len(formats) > 1 or len(codecs) > 1:
            findings.append(
                Curation.flaw(
                    "quality.video-encoding-drift",
                    data.Severity.WARNING,
                    {"sources": sources},
                    {"formats": formats, "codecs": codecs},
                    "Choose an explicit decoder and normalization policy "
                    "before training.",
                    blocking=False,
                )
            )
        if len(dimensions) > 1:
            findings.append(
                Curation.flaw(
                    "quality.video-dimension-drift",
                    data.Severity.WARNING,
                    {"sources": sources},
                    {"dimensions": [list(value) for value in dimensions]},
                    "Record frame resizing or bucketing as a versioned "
                    "transformation.",
                    blocking=False,
                )
            )
        return findings

    def timeline(self) -> dict[str, str | int]:
        """Summarises how completely the clips carry observation times.

        Returns:
            Status ``"absent"`` when no clip is timed, ``"complete"`` with
            the earliest and latest time when every clip is, and ``"mixed"``
            with the timed and untimed counts otherwise.
        """
        times = tuple(
            sample.time for sample in self.samples if sample.time is not None
        )
        if not times:
            return {"status": "absent"}
        if len(times) == len(self.samples):
            return {
                "status": "complete",
                "observation_time_min": min(times).isoformat(),
                "observation_time_max": max(times).isoformat(),
            }
        return {
            "status": "mixed",
            "timed_video_count": len(times),
            "untimed_video_count": len(self.samples) - len(times),
        }

    @staticmethod
    def risks(
        digest: str,
        labels: dict[str, int],
        conflicts: Sequence[Any],
    ) -> list[data.Finding]:
        """Builds the label risk findings of a video curation.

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
                    "risk.video-mixed-label-state",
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
                    "risk.video-conflicting-duplicate-labels",
                    data.Severity.ERROR,
                    {"dataset": digest},
                    {"groups": list(conflicts)},
                    "Resolve the label conflict or explicitly exclude the "
                    "affected video content.",
                    blocking=True,
                )
            )
        return findings

    def profiles(self) -> tuple[Profile, ...]:
        """Returns profiles in sample order for deterministic curation.

        Returns:
            One profile per sample.
        """
        return tuple(sample.profile() for sample in self.samples)

    def curate(self) -> Curation:
        """Builds reviewable metadata and compatibility findings.

        Returns:
            A curation report for modality ``video`` with format, codec,
            dimension, duration, synchronization, label and temporal
            statistics, and findings for audio/video synchronization,
            encoding or dimension drift, partly timestamped data, mixed
            labelled and unlabelled clips, and conflicting labels.
        """
        profiles = self.profiles()
        formats = sorted({profile.format for profile in profiles})
        codecs = sorted({profile.codec for profile in profiles})
        dimensions = sorted(
            {(profile.width, profile.height) for profile in profiles}
        )
        durations = [profile.duration for profile in profiles]
        labels = Curation.tally(sample.label for sample in self.samples)
        conflicts = Curation.conflict(
            (sample.file_hash, sample.source, sample.label)
            for sample in self.samples
        )
        findings = self.synchronization()
        findings.extend(self.drift(formats, codecs, dimensions))
        profile = {
            "formats": formats,
            "codecs": codecs,
            "dimensions": [list(value) for value in dimensions],
            "duration_min_seconds": min(durations),
            "duration_max_seconds": max(durations),
            "duration_mean_seconds": sum(durations) / len(durations),
            "total_bytes": sum(profile.size for profile in profiles),
            "synchronization_statuses": sorted(
                {sample.metadata.synchrony for sample in self.samples}
            ),
            "label_counts": labels,
            "conflicting_label_groups": list(conflicts),
        }
        temporal = self.timeline()
        profile["temporal"] = temporal
        if temporal["status"] == "mixed":
            findings.append(
                Curation.flaw(
                    "quality.video-mixed-temporal-state",
                    data.Severity.WARNING,
                    {"dataset": self.digest},
                    temporal,
                    "Supply observation times for every clip before using "
                    "temporal evaluation or declare the untimed subset.",
                    blocking=False,
                )
            )
        hazards = tuple(self.risks(self.digest, labels, conflicts))
        logger.info(
            "curated %d videos: %d quality and %d risk findings",
            len(self.samples),
            len(findings),
            len(hazards),
        )
        return Curation(
            modality="video",
            dataset_hash=self.digest,
            samples=len(self.samples),
            profile=profile,
            findings=tuple(findings),
            risk_findings=hazards,
        )
