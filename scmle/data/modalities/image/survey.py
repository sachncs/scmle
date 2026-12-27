"""Profiling and curation of an image collection."""

from collections.abc import Sequence
import logging
from typing import Any

import numpy

from scmle.contracts import data
from scmle.contracts import errors
from scmle.data.modalities.curation import Curation
from scmle.data.modalities.image.duplicates import Duplicates
from scmle.data.modalities.image.evidence import Profile
from scmle.data.modalities.image.pixels import Pixels
from scmle.data.modalities.image.sample import DEFAULT_PROFILE_SIZE
from scmle.data.modalities.image.sample import Sample

logger = logging.getLogger(__name__)

EMPTY_PROFILE = Profile(
    samples=0,
    profiled=0,
    truncated=False,
    size=0,
    unique=0,
    duplicates=0,
    modes=(),
    channels=(),
    width_min=0,
    width_max=0,
    width_mean=0.0,
    height_min=0,
    height_max=0,
    height_mean=0.0,
    mean_pixel=(0.0, 0.0, 0.0),
    pixel_std=(0.0, 0.0, 0.0),
)


class Risks(Duplicates):
    """The risk findings an image curation reports.

    A base without fields, so the dataset that extends `Survey` keeps its
    slots.
    """

    __slots__ = ()

    @staticmethod
    def hazards(
        conflicts: Sequence[Any],
        sensitive: list[str],
        labels: dict[str, int],
    ) -> list[data.Finding]:
        """Builds the risk findings of an image curation.

        Args:
            conflicts: Groups of identical content with conflicting labels.
            sensitive: Sorted names of sensitive EXIF fields present.
            labels: Label counts.

        Returns:
            Findings for conflicting labels, sensitive metadata and a mix of
            labelled and unlabelled images, in that order.
        """
        findings = []
        if conflicts:
            findings.append(
                Curation.flaw(
                    "risk.image-conflicting-duplicate-labels",
                    data.Severity.ERROR,
                    {"dataset": "all_samples"},
                    {"groups": list(conflicts)},
                    "Resolve the label conflict or explicitly exclude the "
                    "affected content.",
                    blocking=True,
                )
            )
        if sensitive:
            findings.append(
                Curation.flaw(
                    "risk.image-sensitive-metadata",
                    data.Severity.ERROR,
                    {"dataset": "all_samples"},
                    {"tags": sensitive},
                    "Review, redact, or explicitly approve image metadata "
                    "before training or distribution.",
                    blocking=True,
                )
            )
        if "unlabeled" in labels and len(labels) > 1:
            findings.append(
                Curation.flaw(
                    "risk.image-mixed-label-state",
                    data.Severity.WARNING,
                    {"dataset": "all_samples"},
                    {"label_counts": labels},
                    "Declare whether unlabeled images are valid for the "
                    "intended task before training.",
                    blocking=False,
                )
            )
        return findings


class Survey(Risks):
    """Profiling and curation of an image collection.

    Attributes:
        samples: The samples, in caller order.
        digest: Content hash of the dataset.
    """

    __slots__ = ()

    samples: tuple[Sample, ...]
    digest: str

    def palette(
        self, count: int, size: tuple[int, int]
    ) -> tuple[numpy.ndarray, numpy.ndarray]:
        """Averages per-channel RGB statistics over resized copies.

        Args:
            count: Number of leading samples averaged; at least one of them
                must exist.
            size: ``(width, height)`` each image is resized to.

        Returns:
            The mean over samples of each sample's per-channel mean, and the
            mean over samples of each sample's per-channel variance.
        """
        means: list[numpy.ndarray] = []
        variances: list[numpy.ndarray] = []
        for sample in self.samples[:count]:
            pixels = sample.decode("RGB", size).astype(numpy.float64)
            means.append(pixels.mean(axis=(0, 1)))
            variances.append(pixels.var(axis=(0, 1)))
        mean = numpy.mean(numpy.stack(means), axis=0)
        variance = numpy.mean(numpy.stack(variances), axis=0)
        return mean, variance

    def augmentation(self) -> dict[str, str | int | list[str]]:
        """Summarises the declared augmentation provenance of the dataset.

        Returns:
            The status (``absent`` or ``declared``), the augmented sample
            count, the sorted operations and the sorted parent sources that
            are not in the dataset.
        """
        augmented = [
            sample for sample in self.samples if sample.augmentation is not None
        ]
        sources = {sample.source for sample in self.samples}
        return {
            "status": "absent" if not augmented else "declared",
            "augmented_sample_count": len(augmented),
            "operations": sorted(
                {
                    sample.augmentation.operation
                    for sample in augmented
                    if sample.augmentation is not None
                }
            ),
            "external_parent_sources": sorted(
                {
                    sample.augmentation.source
                    for sample in augmented
                    if sample.augmentation is not None
                    and sample.augmentation.source not in sources
                }
            ),
        }

    def defects(
        self,
        profile: Profile,
        groups: Sequence[tuple[str, ...]],
        limit: int,
    ) -> list[data.Finding]:
        """Builds the quality findings of an image curation.

        Args:
            profile: The bounded profile.
            groups: Groups of visually similar images.
            limit: Number of leading samples profiled.

        Returns:
            Findings for an empty dataset, duplicate content, near-duplicate
            content and a truncated profile, in that order.
        """
        findings = []
        if not self.samples:
            findings.append(
                Curation.flaw(
                    "quality.image-empty-dataset",
                    data.Severity.CRITICAL,
                    {"dataset": "empty"},
                    {"sample_count": 0},
                    "Provide at least one validated image before training.",
                    blocking=True,
                )
            )
        if profile.duplicates:
            findings.append(
                Curation.flaw(
                    "quality.image-duplicate-content",
                    data.Severity.WARNING,
                    {"dataset": "profiled_samples"},
                    {"duplicate_count": profile.duplicates},
                    "Review duplicate content and prevent split contamination.",
                    blocking=False,
                )
            )
        if groups:
            findings.append(
                Curation.flaw(
                    "quality.image-near-duplicate-content",
                    data.Severity.WARNING,
                    {"dataset": "profiled_samples"},
                    {
                        "group_count": len(groups),
                        "groups": [list(group) for group in groups],
                    },
                    "Review visually similar images and keep related content "
                    "within one split before training.",
                    blocking=False,
                )
            )
        if profile.truncated:
            findings.append(
                Curation.flaw(
                    "quality.image-profile-truncated",
                    data.Severity.INFO,
                    {"dataset": "profiled_samples"},
                    {
                        "max_samples": limit,
                        "profiled_count": profile.profiled,
                    },
                    "Run a full-content audit before release or record the "
                    "sampling policy.",
                    blocking=False,
                )
            )
        return findings

    def profile(
        self,
        max_samples: int = 1024,
        profile_size: tuple[int, int] = DEFAULT_PROFILE_SIZE,
    ) -> Profile:
        """Profiles at most ``max_samples`` images and bounded pixels.

        Args:
            max_samples: Number of leading samples profiled.
            profile_size: ``(width, height)`` each image is resized to
                before pixel statistics are computed.

        Returns:
            The profile; an empty dataset gives all-zero counts.

        Raises:
            ValueError: If ``max_samples`` is not a positive integer.
                ``profile_size`` that is not two positive integers also
                raises ValueError, from `Pixels.configure`.
        """
        limit: object = max_samples
        if not isinstance(limit, int) or isinstance(limit, bool):
            logger.debug("max_samples %r is not an integer", limit)
            raise errors.InputError("max_samples must be a positive integer")
        if max_samples <= 0:
            logger.debug("max_samples %d is not positive", max_samples)
            raise errors.InputError("max_samples must be a positive integer")
        Pixels.configure(profile_size, "RGB")
        profiled = self.samples[:max_samples]
        if not profiled:
            return EMPTY_PROFILE
        mean, variance = self.palette(max_samples, profile_size)
        modes = tuple(
            sorted(
                (mode, sum(sample.mode == mode for sample in profiled))
                for mode in {sample.mode for sample in profiled}
            )
        )
        channels = tuple(
            sorted(
                (
                    channel,
                    sum(sample.channels == channel for sample in profiled),
                )
                for channel in {sample.channels for sample in profiled}
            )
        )
        unique = len({sample.content_hash for sample in profiled})
        return Profile(
            samples=len(self.samples),
            profiled=len(profiled),
            truncated=len(profiled) < len(self.samples),
            size=sum(sample.size for sample in profiled),
            unique=unique,
            duplicates=len(profiled) - unique,
            modes=modes,
            channels=channels,
            width_min=min(sample.width for sample in profiled),
            width_max=max(sample.width for sample in profiled),
            width_mean=float(numpy.mean([sample.width for sample in profiled])),
            height_min=min(sample.height for sample in profiled),
            height_max=max(sample.height for sample in profiled),
            height_mean=float(
                numpy.mean([sample.height for sample in profiled])
            ),
            mean_pixel=tuple(float(value) for value in mean),
            pixel_std=tuple(float(value) for value in numpy.sqrt(variance)),
        )

    def curate(
        self,
        max_samples: int = 1024,
        profile_size: tuple[int, int] = DEFAULT_PROFILE_SIZE,
    ) -> Curation:
        """Builds bounded image statistics and reviewable findings.

        Args:
            max_samples: Number of leading samples profiled and checked for
                near duplicates.
            profile_size: Resize target used for pixel statistics.

        Returns:
            A curation report for modality ``image`` carrying the profile,
            label counts, conflicting labels, sensitive metadata,
            near-duplicate groups and augmentation summary, with quality and
            risk findings. Invalid ``max_samples`` or ``profile_size``
            (ValueError) and an undecodable image (ViolationError)
            propagate from `profile`.
        """
        profile = self.profile(max_samples, profile_size)
        labels = Curation.tally(sample.label for sample in self.samples)
        conflicts = Curation.conflict(
            (sample.content_hash, sample.source, sample.label)
            for sample in self.samples
        )
        summary = profile.encode()
        summary["label_counts"] = labels
        summary["conflicting_label_groups"] = list(conflicts)
        sensitive = sorted(
            {tag for sample in self.samples for tag in sample.metadata}
        )
        summary["sensitive_metadata"] = sensitive
        groups = self.group(max_samples)
        summary["near_duplicate_groups"] = [list(group) for group in groups]
        summary["augmentation"] = self.augmentation()
        findings = tuple(self.defects(profile, groups, max_samples))
        risks = tuple(self.hazards(conflicts, sensitive, labels))
        logger.info(
            "curated %d images: %d quality and %d risk findings",
            len(self.samples),
            len(findings),
            len(risks),
        )
        return Curation(
            modality="image",
            dataset_hash=self.digest,
            samples=len(self.samples),
            profile=summary,
            findings=findings,
            risk_findings=risks,
        )
