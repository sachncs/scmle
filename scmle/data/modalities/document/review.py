"""Quality and risk findings of a document dataset."""

from collections import defaultdict
from collections.abc import Mapping
import dataclasses
import logging
from typing import Any
from typing import ClassVar

from scmle.contracts import data
from scmle.data.modalities import curation
from scmle.data.modalities.document.elements import Layout
from scmle.data.modalities.document.elements import Profile
from scmle.data.modalities.document.sample import Sample
from scmle.data.modalities.document.text import Text

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Layering:
    """The layout and OCR fields of a document `Curation`.

    Attributes:
        layout_providers: Sorted names of the layout providers.
        layout_element_count: Total number of layout elements.
        tables: Total number of table elements.
        ocr_confidence_min: Smallest OCR confidence, or None.
        ocr_confidence_max: Largest OCR confidence, or None.
    """

    layout_providers: tuple[str, ...]
    layout_element_count: int
    tables: int
    ocr_confidence_min: float | None
    ocr_confidence_max: float | None


class Corpus:
    """Layout, OCR and sensitive-content evidence of a document corpus.

    Attributes:
        samples: The samples, in caller order.
    """

    __slots__ = ()

    samples: tuple[Sample, ...]

    def layouts(self) -> list[Layout]:
        """Returns the layouts the samples carry.

        Returns:
            The layout of each sample that has one, in sample order.
        """
        return [
            sample.layout
            for sample in self.samples
            if sample.layout is not None
        ]

    def layering(self) -> Layering:
        """Summarises the layout and OCR evidence of the samples.

        Returns:
            The `Curation` fields ``layout_providers``,
            ``layout_element_count``, ``tables``, ``ocr_confidence_min`` and
            ``ocr_confidence_max``.
        """
        layouts = self.layouts()
        confidences = [
            layout.confidence
            for layout in layouts
            if layout.confidence is not None
        ]
        return Layering(
            layout_providers=tuple(
                sorted({layout.provider for layout in layouts})
            ),
            layout_element_count=sum(
                len(layout.elements) for layout in layouts
            ),
            tables=sum(layout.tables for layout in layouts),
            ocr_confidence_min=min(confidences) if confidences else None,
            ocr_confidence_max=max(confidences) if confidences else None,
        )

    def sensitivity(self) -> tuple[dict[str, int], list[str]]:
        """Counts sensitive-value matches across the corpus.

        Returns:
            The match count of each sensitive-value name, and the ids of the
            documents that have any match, in sample order.
        """
        counts: defaultdict[str, int] = defaultdict(int)
        identifiers: list[str] = []
        for sample in self.samples:
            matches = Text(content=sample.content).pii()
            if matches:
                identifiers.append(sample.identifier)
                for name, count in matches.items():
                    counts[name] += count
        return counts, identifiers


class Review(Corpus):
    """Sensitive-content, quality and risk review of a document dataset.

    Attributes:
        samples: The samples, in caller order.
        digest: Order-independent content hash of the dataset.
        RULE: Rule version every document finding carries.
    """

    __slots__ = ()

    RULE: ClassVar[str] = "document-curation.v1"

    samples: tuple[Sample, ...]
    digest: str

    @classmethod
    def flaw(
        cls,
        identifier: str,
        severity: data.Severity,
        scope: dict[str, Any],
        evidence: dict[str, Any],
        remediation: str,
        blocking: bool,
    ) -> data.Finding:
        """Creates a document-specific finding under the review's rule.

        Args:
            identifier: Identifier of the finding.
            severity: Severity of the finding.
            scope: Description of what the finding affects.
            evidence: Evidence supporting the finding.
            remediation: Action that would resolve the finding.
            blocking: Whether the finding blocks release until resolved.

        Returns:
            An open finding with rule `RULE`, confidence 1.0 and owner
            ``data-curation``.
        """
        return data.Finding(
            identifier=identifier,
            rule=cls.RULE,
            severity=severity,
            confidence=1.0,
            scope=scope,
            evidence=evidence,
            remediation=remediation,
            owner="data-curation",
            reviewer=None,
            disposition=data.Disposition.OPEN,
            blocking=blocking,
        )

    def legibility(self) -> list[data.Finding]:
        """Builds the finding on layouts that carry no OCR confidence.

        Returns:
            One warning when a layout has no OCR confidence; otherwise
            nothing.
        """
        missing = sum(layout.confidence is None for layout in self.layouts())
        if not missing:
            return []
        return [
            self.flaw(
                "quality.document-ocr-confidence-missing",
                data.Severity.WARNING,
                {
                    "document_ids": [
                        sample.identifier
                        for sample in self.samples
                        if sample.layout is not None
                    ]
                },
                {"sample_count": missing},
                "Record OCR confidence or an explicit reason it is "
                "unavailable before making extraction-quality claims.",
                blocking=False,
            )
        ]

    def traceability(self) -> list[data.Finding]:
        """Builds the finding on samples with only half of a source identity.

        Returns:
            One warning when a sample has a source URI without a source
            digest, or the reverse; otherwise nothing.
        """
        partial = tuple(
            sample
            for sample in self.samples
            if bool(sample.uri.strip()) != (sample.digest is not None)
        )
        if not partial:
            return []
        return [
            self.flaw(
                "quality.document-source-traceability-incomplete",
                data.Severity.WARNING,
                {"document_ids": [sample.identifier for sample in partial]},
                {"sample_count": len(partial)},
                "Provide both the source URI and raw-source digest before "
                "claiming citation traceability.",
                blocking=False,
            )
        ]

    def inspect(
        self,
        profiles: tuple[Profile, ...],
        duplicates: tuple[tuple[str, ...], ...],
        characters: int,
        tokens: int,
    ) -> list[data.Finding]:
        """Builds the data-quality findings of the corpus.

        Args:
            profiles: One profile per sample.
            duplicates: Groups of document ids with identical content.
            characters: Maximum characters inspected per sample.
            tokens: Maximum tokens retained per sample.

        Returns:
            The findings for missing OCR confidence, duplicate content,
            truncated profiles, unknown language and incomplete source
            traceability, in that order.
        """
        findings: list[data.Finding] = []
        findings.extend(self.legibility())

        if duplicates:
            findings.append(
                self.flaw(
                    "quality.duplicate-document-content",
                    data.Severity.WARNING,
                    {"groups": [list(group) for group in duplicates]},
                    {"group_count": len(duplicates)},
                    "Confirm duplicates are intentional or deduplicate "
                    "before training.",
                    blocking=False,
                )
            )

        truncated = [
            profile.document_id for profile in profiles if profile.truncated
        ]
        if truncated:
            findings.append(
                self.flaw(
                    "quality.profile-truncated",
                    data.Severity.INFO,
                    {"document_ids": truncated},
                    {"max_characters": characters, "max_tokens": tokens},
                    "Increase profiling bounds or run a full-content audit "
                    "before release.",
                    blocking=False,
                )
            )

        unknown = [
            profile.document_id
            for profile in profiles
            if profile.language == "unknown"
        ]
        if unknown:
            findings.append(
                self.flaw(
                    "quality.unknown-language",
                    data.Severity.WARNING,
                    {"document_ids": unknown},
                    {"count": len(unknown)},
                    "Confirm language coverage and configure an appropriate "
                    "tokenizer.",
                    blocking=False,
                )
            )

        findings.extend(self.traceability())
        logger.debug("found %d document quality findings", len(findings))
        return findings

    def assess(
        self,
        labels: Mapping[str, int],
        sensitive: Mapping[str, int],
        identifiers: list[str],
    ) -> list[data.Finding]:
        """Builds the risk findings of the corpus.

        Identical content is grouped by its hash over the samples themselves,
        so two samples that repeat one document id are still compared
        (MM-16).

        Args:
            labels: Samples per label bucket.
            sensitive: Match count of each sensitive-value name.
            identifiers: Ids of the documents with a match.

        Returns:
            The findings for sensitive content, conflicting labels among
            samples of identical content and a mix of labelled and
            unlabelled samples, in that order.
        """
        findings: list[data.Finding] = []
        copies: dict[str, list[Sample]] = {}
        for sample in self.samples:
            copies.setdefault(sample.content_hash, []).append(sample)
        if sensitive:
            findings.append(
                self.flaw(
                    "risk.document-sensitive-content",
                    data.Severity.ERROR,
                    {"document_ids": sorted(identifiers)},
                    {"match_counts": dict(sorted(sensitive.items()))},
                    "Redact or explicitly govern detected sensitive content "
                    "before training or promotion.",
                    blocking=True,
                )
            )
        conflicts = sorted(
            (
                tuple(sorted(sample.identifier for sample in members)),
                {curation.Curation.bucket(sample.label) for sample in members},
            )
            for members in copies.values()
            if len(members) > 1
        )
        for group, buckets in conflicts:
            if len(buckets) > 1:
                findings.append(
                    self.flaw(
                        "risk.conflicting-duplicate-labels",
                        data.Severity.ERROR,
                        {"document_ids": list(group)},
                        {"labels": sorted(buckets)},
                        "Resolve the label conflict or explicitly exclude "
                        "the affected content.",
                        blocking=True,
                    )
                )
        if "unlabeled" in labels and len(labels) > 1:
            findings.append(
                self.flaw(
                    "risk.mixed-label-state",
                    data.Severity.WARNING,
                    {"dataset": self.digest},
                    {"label_counts": dict(labels)},
                    "Declare whether unlabeled samples are valid for the "
                    "intended task.",
                    blocking=False,
                )
            )
        return findings
