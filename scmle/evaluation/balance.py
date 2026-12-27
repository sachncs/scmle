"""Permutation test of covariate balance across treatment arms.

The check that the arms of a supposedly randomized experiment look alike on
the covariates. The statistic is the sum over numeric covariates of the
squared standardized difference in means between the arms. Its null
distribution is built by permuting the arm labels, which keeps the arm sizes,
so the test is exact for assignment that is randomized (given the sizes, every
labelling is equally likely) and its false-alarm rate is the level by
construction; `tests/unit/test_balance.py` checks that by simulation, and also
how often assignment that follows a covariate is flagged. It replaces the
cross-validated AUC cutoff of `uplift.Propensity.randomised` as the judge of
"looks randomized", an uncertified rule, though the AUC stays in that
report as a description.

What it does not do: it sees only numeric covariates, only differences in
means (not interactions), and a pass says no imbalance was found, not that
assignment was randomized. Balance on observed covariates says nothing about
unobserved ones.
"""

import dataclasses
import itertools
import logging
import operator
from typing import Any

import numpy
from numpy.typing import ArrayLike
import pandas

from scmle.contracts import errors
from scmle.runtime import randomness

logger = logging.getLogger(__name__)

LEVEL = 0.05
PERMUTATIONS = 499
COMPONENT = "evaluation.balance"
NOTE = (
    "numeric covariates, differences in means only; a pass is the absence of "
    "a found imbalance, not evidence that assignment was random"
)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Balance:
    """Permutation test that the covariates are balanced across the arms.

    Attributes:
        features: Covariates, one row per unit.
        treatment: 0 or 1 per unit.
        seed: Seed of the permutations.
        permutations: Number of label permutations.
        level: Size of the test; `balanced` is `p_value > level`.
    """

    features: pandas.DataFrame
    treatment: ArrayLike
    seed: int = 0
    permutations: int = PERMUTATIONS
    level: float = LEVEL

    def impute(self) -> numpy.ndarray:
        """The numeric covariates with non-finite values set to the median.

        Returns:
            The numeric columns as floats; a column without a finite value
            is filled with zero.
        """
        matrix = self.features.select_dtypes("number").to_numpy(dtype=float)
        if matrix.size:
            medians = numpy.nanmedian(
                numpy.where(numpy.isfinite(matrix), matrix, numpy.nan), 0
            )
            medians = numpy.where(numpy.isfinite(medians), medians, 0.0)
            matrix = numpy.where(numpy.isfinite(matrix), matrix, medians)
        return matrix

    @staticmethod
    def contrast(
        labels: numpy.ndarray, standard: numpy.ndarray
    ) -> numpy.ndarray:
        """Sum of squared standardized differences in means between the arms.

        Args:
            labels: Arm labels (0.0 or 1.0), one row per labelling.
            standard: Standardized covariates, one row per unit.

        Returns:
            The statistic of each labelling.
        """
        ones = labels.sum(axis=-1, keepdims=True)
        zeros = labels.shape[-1] - ones
        up = labels @ standard / ones
        down = (1.0 - labels) @ standard / zeros
        return numpy.asarray(((up - down) ** 2).sum(axis=-1))

    def test(self) -> dict[str, Any]:
        """Runs the permutation test.

        Returns:
            A mapping with `statistic`, the permutation p-value `p_value` =
            `(1 + #extreme) / (B + 1)`, `balanced`, `level`, `permutations`,
            `covariates` (the number of numeric covariates with non-zero
            spread that entered the statistic) and `note` on what was and
            was not looked at. `statistic`, `p_value` and `balanced` are
            None when no such covariate remains or one arm is empty.
            Non-finite covariate values are replaced by the column median.

        Raises:
            InputError: On unequal lengths, no permutations, or a level
                outside (0, 1).
        """
        permutations, level = self.permutations, self.level
        arm = numpy.asarray(self.treatment).astype(int)
        if len(self.features) != len(arm):
            logger.debug(
                "refused: %d feature rows, %d arms",
                len(self.features),
                len(arm),
            )
            raise errors.InputError(
                "features and treatment must have the same length"
            )
        if permutations < 1:
            logger.debug("refused: %d permutations", permutations)
            raise errors.InputError("permutations must be positive")
        if not 0.0 < level < 1.0:
            logger.debug("refused: level %s", level)
            raise errors.InputError("level must lie in (0, 1)")
        matrix = self.impute()
        spread = matrix.std(axis=0) if matrix.size else numpy.zeros(0)
        keep = spread > 0.0
        base = {
            "level": level,
            "permutations": permutations,
            "covariates": int(keep.sum()),
            "note": NOTE,
        }
        treated = int(arm.sum())
        if not keep.any() or treated in (0, len(arm)):
            logger.info("balance test skipped: no covariate or an empty arm")
            return {
                **base,
                "statistic": None,
                "p_value": None,
                "balanced": None,
            }
        standard = (matrix[:, keep] - matrix[:, keep].mean(0)) / spread[keep]
        rng = randomness.Stream(
            seed=self.seed, component=COMPONENT, index=0
        ).spawn()
        observed = float(self.contrast(arm.astype(float)[None, :], standard)[0])
        draws = numpy.stack(
            list(
                map(
                    operator.call,
                    itertools.repeat(
                        lambda: rng.permutation(arm), permutations
                    ),
                )
            )
        )
        null = self.contrast(draws.astype(float), standard)
        p_value = float((1 + numpy.sum(null >= observed)) / (permutations + 1))
        return {
            **base,
            "statistic": observed,
            "p_value": p_value,
            "balanced": bool(p_value > level),
        }
