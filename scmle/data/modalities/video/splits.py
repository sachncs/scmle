"""Group-aware and temporal splits of a video collection."""

from datetime import datetime
import logging

from scmle.data.modalities.curation import Holdout
from scmle.data.modalities.video.evidence import Chronology
from scmle.data.modalities.video.evidence import Split
from scmle.data.modalities.video.sample import Sample
from scmle.data.modalities.video.sample import TemporalError

logger = logging.getLogger(__name__)


class Splits:
    """Group-aware and temporal splits of a video collection.

    Attributes:
        samples: The samples, in caller order.
    """

    __slots__ = ()

    samples: tuple[Sample, ...]

    def split(
        self,
        validation_fraction: float = 0.2,
        test_fraction: float = 0.2,
        seed: int = 0,
    ) -> Split:
        """Splits clips by explicit group identity to prevent leakage.

        A caller should use a subject, session, camera, or other identity as
        ``group_id``. Without one, source identity is the conservative group
        and repeated clips are not assumed to share an identity.

        Args:
            validation_fraction: Share of groups for validation, in [0, 1).
            test_fraction: Share of groups for testing, in [0, 1).
            seed: Seed of the shuffle of the sorted group ids.

        Returns:
            The split. Whole groups go to one partition; with at least three
            groups a non-zero fraction gets at least one group, and the
            remaining groups form the training set.

        Raises:
            ValueError: If a fraction is outside [0, 1) or the fractions sum
                to 1 or more.
        """
        holdout = Holdout(
            validation=validation_fraction, test=test_fraction, seed=seed
        )
        grouped: dict[str, list[Sample]] = {}
        for sample in self.samples:
            grouped.setdefault(sample.group or sample.source, []).append(sample)
        validating, testing = holdout.allocate(grouped)
        held = validating | testing
        train = tuple(
            sample
            for sample in self.samples
            if (sample.group or sample.source) not in held
        )
        validation = tuple(
            sample
            for sample in self.samples
            if (sample.group or sample.source) in validating
        )
        test = tuple(
            sample
            for sample in self.samples
            if (sample.group or sample.source) in testing
        )
        logger.info(
            "split %d video groups: %d validation, %d test",
            len(grouped),
            len(validating),
            len(testing),
        )
        return Split(train=train, validation=validation, test=test)

    def cutover(self, cutoff: datetime | str) -> Chronology:
        """Splits fully timestamped videos into past and future partitions.

        Videos at the cutoff belong to training. Videos after the cutoff
        belong to future evaluation. Untimestamped videos fail closed because
        assigning them a temporal position would invent ordering evidence.

        Args:
            cutoff: Timezone-aware datetime or ISO 8601 text.

        Returns:
            The split, with the cutoff in UTC.

        Raises:
            TemporalError: If any video has no observation time, or the
                cutoff is invalid (see `Sample.timestamp`).
        """
        moment = Sample.timestamp(cutoff)
        if any(sample.time is None for sample in self.samples):
            logger.debug("a video has no observation time")
            raise TemporalError(
                "temporal splitting requires an observation time on every "
                "video",
                {"code": "incomplete_observation_times"},
            )
        train = tuple(
            sample
            for sample in self.samples
            if isinstance(sample.time, datetime) and sample.time <= moment
        )
        future = tuple(
            sample
            for sample in self.samples
            if isinstance(sample.time, datetime) and sample.time > moment
        )
        return Chronology(
            cutoff=moment,
            train=train,
            future=future,
        )
