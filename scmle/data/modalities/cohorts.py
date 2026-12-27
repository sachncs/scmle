"""The one group split of the modalities (MM-22).

Every modality splits its samples by group, so related samples (chunks of
one document, frames of one video, near duplicates) never straddle
partitions. `Cohorts.divide` is that split: groups are allocated whole by
`curation.Holdout.allocate`, stratified by each group's most frequent label
(`Cohorts.consensus`, MM-8) when labels are given.
"""

from collections.abc import Sequence
import dataclasses
import logging
from typing import Any
from typing import TypeVar

from scmle.contracts import errors
from scmle.data.modalities.curation import Curation
from scmle.data.modalities.curation import Holdout

logger = logging.getLogger(__name__)

Item = TypeVar("Item")
"""The sample type `Cohorts.divide` splits."""


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Cohorts:
    """The group, and optionally the label, of each sample of a split.

    Attributes:
        keys: The group of each item.
        labels: The label of each item (None is unlabeled), or None to
            allocate without strata.
    """

    keys: Sequence[str]
    labels: Sequence[Any] | None = None

    def consensus(self) -> dict[str, str]:
        """The stratum of each group: its most frequent label bucket.

        Returns:
            For each group, its most frequent bucket (`Curation.bucket`); a
            tie goes to the first bucket by name.

        Raises:
            InputError: If there are no labels.
        """
        if self.labels is None:
            logger.debug("a consensus was asked of unlabelled cohorts")
            raise errors.InputError("consensus needs labels")
        tallies: dict[str, dict[str, int]] = {}
        for key, label in zip(self.keys, self.labels, strict=True):
            tally = tallies.setdefault(key, {})
            name = Curation.bucket(label)
            tally[name] = tally.get(name, 0) + 1
        return {
            key: min(tally, key=lambda name: (-tally[name], name))
            for key, tally in tallies.items()
        }

    def divide(
        self, items: Sequence[Item], holdout: Holdout
    ) -> tuple[tuple[Item, ...], tuple[Item, ...], tuple[Item, ...]]:
        """Splits items so no group spans two partitions.

        The one group split of the modalities (MM-22). With labels, a
        group's stratum is its most frequent label bucket (ties go to the
        first bucket by name) and the groups are allocated with
        `Holdout.allocate` under those strata (MM-8); without, they are
        allocated unstratified.

        Args:
            items: The samples, in order, one per key.
            holdout: The holdout shares and seed.

        Returns:
            The training, validation and test items, each in input order.

        Raises:
            InputError: If the items, keys and labels differ in length.
        """
        if len(items) != len(self.keys) or (
            self.labels is not None and len(self.labels) != len(self.keys)
        ):
            logger.debug("items, keys and labels differ in length")
            raise errors.InputError("items, keys and labels must align")
        strata = None if self.labels is None else self.consensus()
        validation, test = holdout.allocate(set(self.keys), strata)
        sides = [
            tuple(
                item
                for item, key in zip(items, self.keys, strict=True)
                if (key in test, key in validation) == flags
            )
            for flags in ((False, False), (False, True), (True, False))
        ]
        logger.info(
            "divided %d items into %d train, %d validation and %d test",
            len(items),
            len(sides[0]),
            len(sides[1]),
            len(sides[2]),
        )
        return sides[0], sides[1], sides[2]
