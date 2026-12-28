"""Shared permutations of the outcome and the early stop of each hypothesis."""

from collections.abc import Sequence
import dataclasses
from fractions import Fraction
import logging
import math

import numpy

from scmle.assurance.admissibility.screen.fitting import Strata
from scmle.assurance.admissibility.screen.mechanisms import Pending
from scmle.assurance.admissibility.screen.settings import BATCH
from scmle.assurance.admissibility.screen.settings import TOLERANCE
from scmle.assurance.ledger import multiplicity
from scmle.runtime import randomness

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Permutations:
    """The permutations a Benjamini-Yekutieli step at one level needs.

    Attributes:
        alpha: Level of the Benjamini-Yekutieli step.
    """

    alpha: Fraction

    def resamples(self, family: int) -> int:
        """Finds the smallest `B` with `1 / (B + 1) < alpha / (family * H)`.

        `H` is the harmonic number of `family`.

        Args:
            family: Number of hypotheses adjusted together.

        Returns:
            The number of permutations `B`; 0 when `family` is not positive.
        """
        if family <= 0:
            return 0
        need = family * multiplicity.Yekutieli().factor(family) / self.alpha
        # floor, not ceil - 1: when `need` is a whole number (7 hypotheses at
        # 0.05 need 363) ceil - 1 puts 1 / (B + 1) exactly on the threshold,
        # and the float p-value the step reads rounds to just above it. One
        # more permutation makes the inequality strict by
        # 1 / (need * (need + 1)), far above any float rounding.
        return max(0, math.floor(need))

    def draw(
        self,
        pending: Sequence[Pending],
        labels: numpy.ndarray,
        binned: numpy.ndarray,
        strata: Strata,
        total: int,
        seed: int,
    ) -> None:
        """Draws `total` shared permutations and updates every hypothesis.

        A hypothesis stops once its final p-value is certain to exceed the
        largest threshold of the step-up rule. The `exceed`, `drawn` and
        `active` fields of each hypothesis in `pending` with a statistic are
        updated in place; one with an analytic p-value is left unchanged.

        Args:
            pending: The hypotheses of the family.
            labels: Class codes (or values) of the outcome, per row.
            binned: Binned outcome codes, per row.
            strata: Permutation stratum per row.
            total: Number of permutations to draw.
            seed: Run seed of the permutation streams.
        """
        family = len(Pending.members(pending))
        ceiling = self.alpha / multiplicity.Yekutieli().factor(family)
        live = [h for h in pending if h.statistic is not None]
        done = 0
        batch = 0
        while done < total and any(h.active for h in live):
            count = min(BATCH, total - done)
            rng = randomness.Stream(
                seed=seed, component="leakage.screen.batch", index=batch
            ).spawn()
            index = strata.permute(count, rng)
            permuted = labels[index]
            bins = binned[index]
            for h in live:
                if not h.active or h.statistic is None:
                    continue
                values = h.statistic(bins if h.binned else permuted)
                h.exceed += int((values >= h.observed - TOLERANCE).sum())
                h.drawn += count
                if Fraction(h.exceed + 1, total + 1) > ceiling:
                    h.active = False
            done += count
            batch += 1
        logger.debug("drew %d permutations in %d batches", done, batch)
