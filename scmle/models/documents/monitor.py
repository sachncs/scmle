"""Corpus-profile monitoring against a reference snapshot."""

import logging

from scmle.contracts import errors
from scmle.data.modalities import document
from scmle.models.documents.records import Drift

logger = logging.getLogger(__name__)


class Monitor:
    """Monitors bounded corpus-profile signals against a reference snapshot.

    Attributes:
        reference: Curation report of the reference corpus.
        threshold: Level above which a signal counts as shifted.
    """

    def __init__(
        self,
        reference: document.Curation,
        threshold: float = 0.25,
    ) -> None:
        """Initializes a monitor with an explicit normalized drift threshold.

        Args:
            reference: Curation report of the reference corpus.
            threshold: Level above which a signal counts as shifted; in
                (0, 1].

        Raises:
            ValueError: If `threshold` is outside (0, 1].
        """
        if not 0 < threshold <= 1:
            logger.debug("refused a drift threshold of %s", threshold)
            raise errors.InputError("threshold must be in (0, 1]")
        self.reference = reference
        self.threshold = threshold

    def observe(
        self,
        observed: document.Dataset,
    ) -> Drift:
        """Compares observed document profiles with the reference corpus.

        Args:
            observed: Documents to compare against the reference.

        Returns:
            Drift report with the language distance, the relative change in
            mean character count and the duplicate rate.
        """
        current = observed.curate(
            self.reference.characters,
            self.reference.tokens,
        )
        languages = set(self.reference.language_counts) | set(
            current.language_counts
        )
        before = max(self.reference.samples, 1)
        after = max(current.samples, 1)
        distance = (
            sum(
                abs(
                    self.reference.language_counts.get(language, 0) / before
                    - current.language_counts.get(language, 0) / after
                )
                for language in languages
            )
            / 2
        )
        baseline = self.reference.length
        mean = current.length
        duplicates = (
            sum(len(group) for group in current.duplicates) / current.samples
        )
        drift = Drift(
            reference_hash=self.reference.dataset_hash,
            observed_hash=current.dataset_hash,
            language=distance,
            characters=(mean - baseline) / max(baseline, 1.0),
            duplicates=duplicates,
            threshold=self.threshold,
        )
        logger.info(
            "compared %d documents with the reference: shifted=%s",
            current.samples,
            drift.shifted,
        )
        return drift
