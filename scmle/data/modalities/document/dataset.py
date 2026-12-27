"""The immutable document dataset."""

from collections import defaultdict
import dataclasses
import hashlib
import logging

import pandas

from scmle.contracts import errors
from scmle.data.modalities import cohorts
from scmle.data.modalities import curation
from scmle.data.modalities.document import likeness
from scmle.data.modalities.document.elements import DocumentError
from scmle.data.modalities.document.elements import Profile
from scmle.data.modalities.document.report import Curation
from scmle.data.modalities.document.review import Review
from scmle.data.modalities.document.sample import Sample
from scmle.data.modalities.document.sample import Split

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Dataset(Review):
    """Immutable collection of documents with identity and split operations.

    Attributes:
        samples: The samples, in caller order.
        digest: SHA-256 hex digest of the sorted document ids and
            content hashes, so independent of sample order; set on
            construction.
    """

    samples: tuple[Sample, ...]
    digest: str = dataclasses.field(init=False)

    def __post_init__(self) -> None:
        """Validates the collection and derives order-independent identity.

        Raises:
            DocumentError: If there are no samples.
            KindError: If an element is not a Sample.
        """
        samples = tuple(self.samples)
        if not samples:
            raise DocumentError(
                "document dataset must contain at least one sample",
                "empty_dataset",
            )
        if any(not isinstance(sample, Sample) for sample in samples):
            raise errors.KindError("samples must contain only Sample values")
        identities = sorted(
            f"{sample.identifier}\0{sample.content_hash}" for sample in samples
        )
        digest = hashlib.sha256("\n".join(identities).encode()).hexdigest()
        object.__setattr__(self, "samples", samples)
        object.__setattr__(self, "digest", digest)

    def group(self) -> tuple[tuple[str, ...], ...]:
        """Returns deterministic groups of samples with identical content.

        Returns:
            Groups of two or more document ids that share a content hash.
            Each group is sorted, and the groups are sorted.
        """
        groups: defaultdict[str, list[str]] = defaultdict(list)
        for sample in self.samples:
            groups[sample.content_hash].append(sample.identifier)
        duplicates = [
            tuple(sorted(identifiers))
            for identifiers in groups.values()
            if len(identifiers) > 1
        ]
        return tuple(sorted(duplicates))

    def profile(
        self,
        characters: int = 100_000,
        tokens: int = 20_000,
    ) -> tuple[Profile, ...]:
        """Profiles every sample using the same bounded limits.

        Args:
            characters: Maximum characters inspected per sample.
            tokens: Maximum tokens retained per sample.

        Returns:
            One profile per sample, in sample order. A bound that is not
            positive raises InputError from `Sample.profile`.
        """
        return tuple(
            sample.profile(characters, tokens) for sample in self.samples
        )

    def curate(
        self,
        characters: int = 100_000,
        tokens: int = 20_000,
    ) -> Curation:
        """Builds bounded, reviewable curation evidence for the corpus.

        Duplicate content is reported separately from conflicting labels. A
        duplicate is often expected for replicated sources, while identical
        content with different labels is a blocking risk for supervised work.
        The method does not silently remove samples or infer a modelling task.

        Args:
            characters: Maximum characters inspected per sample.
            tokens: Maximum tokens retained per sample.

        Returns:
            The curation report: profiles, duplicate groups, language,
            format and label counts, layout and OCR statistics, sensitive
            value matches, source traceability, and findings.

        Raises:
            InputError: If either bound is not positive.
        """
        if characters < 1 or tokens < 1:
            raise errors.InputError("curation bounds must be positive")
        profiles = self.profile(characters, tokens)
        duplicates = self.group()
        languages: dict[str, int] = defaultdict(int)
        formats: dict[str, int] = defaultdict(int)
        labels: dict[str, int] = defaultdict(int)
        for sample, profile in zip(self.samples, profiles, strict=True):
            languages[profile.language] += 1
            formats[sample.format.value] += 1
            labels[curation.Curation.bucket(sample.label)] += 1
        sensitive, identifiers = self.sensitivity()
        quality = self.inspect(profiles, duplicates, characters, tokens)
        risk = self.assess(labels, sensitive, identifiers)
        traceable = tuple(
            sample
            for sample in self.samples
            if sample.uri.strip() and sample.digest is not None
        )
        report = Curation(
            dataset_hash=self.digest,
            samples=len(self.samples),
            documents=len({sample.identifier for sample in self.samples}),
            profiles=profiles,
            duplicates=duplicates,
            language_counts=dict(sorted(languages.items())),
            format_counts=dict(sorted(formats.items())),
            label_counts=dict(sorted(labels.items())),
            layout_coverage=len(self.layouts()) / len(self.samples),
            **dataclasses.asdict(self.layering()),
            sensitive_match_counts=dict(sorted(sensitive.items())),
            traceability=len(traceable) / len(self.samples),
            citations=sum(len(sample.citations()) for sample in traceable),
            quality_findings=tuple(quality),
            risk_findings=tuple(risk),
            characters=characters,
            tokens=tokens,
        )
        logger.info(
            "curated %d documents with %d blocking findings",
            report.samples,
            len(report.blockers),
        )
        return report

    def split(
        self,
        validation: float = 0.2,
        test: float = 0.2,
        seed: int = 0,
        kin: likeness.Resemblance | None = None,
    ) -> Split:
        """Splits samples without placing one document in two partitions.

        Samples are grouped by document id, so the chunks of one document
        stay together, and emitted in their original order within each
        partition (`cohorts.Cohorts.divide`). With `kin`, each group also
        joins the near-duplicate cluster of its content, so exact and
        near-duplicate content never straddles partitions (MM-10), and groups
        are allocated stratified by their most frequent label (MM-8). Without
        it the split is the one the modality lifecycle signed its checkpoints
        with.

        Args:
            validation: Share of groups for validation, in [0, 1).
            test: Share of groups for testing, in [0, 1).
            seed: Seed of the allocation.
            kin: The near-duplicate clustering, or None to group by document
                id alone.

        Returns:
            The split. With at least three groups a non-zero fraction gets
            at least one group; the remaining samples form the training
            set.

        Raises:
            InputError: If a fraction is outside [0, 1) or the fractions
                sum to 1 or more.
        """
        holdout = curation.Holdout(validation=validation, test=test, seed=seed)
        keys = [sample.identifier for sample in self.samples]
        labels = None
        if kin is not None:
            clusters = kin.cluster([sample.content for sample in self.samples])
            keys = likeness.Forest.merge(
                pandas.Series(keys), pandas.Series(clusters)
            ).tolist()
            labels = [sample.label for sample in self.samples]
        parts = cohorts.Cohorts(keys=keys, labels=labels).divide(
            self.samples, holdout
        )
        logger.info(
            "split %d documents into %d, %d and %d",
            len(self.samples),
            len(parts[0]),
            len(parts[1]),
            len(parts[2]),
        )
        return Split(train=parts[0], validation=parts[1], test=parts[2])
