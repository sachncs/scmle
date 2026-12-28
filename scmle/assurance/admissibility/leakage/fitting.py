"""Cross-fitted skill of one feature, its permutation null and its bounds.

The folds do not depend on the outcome, so the observed skill and every
permuted one come from the same procedure.
"""

from collections.abc import Callable
from collections.abc import Sequence
import dataclasses
import itertools
import logging
import math
import operator
from typing import Self

import numpy
import pandas
from sklearn.model_selection import GroupKFold
from sklearn.model_selection import KFold

from scmle.assurance.admissibility.leakage.kinds import Target
from scmle.assurance.admissibility.leakage.settings import Config
from scmle.assurance.admissibility.leakage.settings import MAX_LEVELS
from scmle.assurance.admissibility.leakage.settings import Splits
from scmle.contracts import errors
from scmle.runtime import randomness

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Blocks:
    """The exchangeable blocks of the rows: groups, time blocks or none.

    Attributes:
        groups: Group label per row, or None. Takes precedence over
            `block`.
        block: Consecutive rows per time block, or None.
    """

    groups: numpy.ndarray | None = None
    block: int | None = None

    @classmethod
    def read(cls, groups: pandas.Series | None, block: int | None) -> Self:
        """Builds the blocks of a test from its arguments.

        Args:
            groups: Group label per row, or None.
            block: Consecutive rows per time block, or None.

        Returns:
            The blocks.

        Raises:
            ValueError: If both `groups` and `block` are given.
        """
        if groups is not None and block is not None:
            logger.debug("refused groups together with a block size")
            raise errors.InputError("use groups or block_size, not both")
        return cls(
            groups=None if groups is None else groups.to_numpy(), block=block
        )

    def members(self) -> list[numpy.ndarray] | None:
        """Lists the row positions of each group.

        Returns:
            One array of positions per group, in order of first
            appearance, or None without groups.
        """
        if self.groups is None:
            return None
        groups = self.groups
        return [numpy.flatnonzero(groups == g) for g in pandas.unique(groups)]

    def permute(self, n: int, rng: numpy.random.Generator) -> numpy.ndarray:
        """Draws a row permutation, global, within groups, or within blocks.

        Args:
            n: Number of rows.
            rng: Random generator.

        Returns:
            Integer positions; `values[positions]` is the permuted sequence.
            With `groups`, rows move only within their group; with `block`,
            only within their block of consecutive rows.
        """
        out = numpy.arange(n)
        if self.groups is not None:
            for label in pandas.unique(self.groups):
                where = numpy.flatnonzero(self.groups == label)
                out[where] = where[rng.permutation(len(where))]
        elif self.block is not None:
            for start in range(0, n, self.block):
                where = numpy.arange(start, min(start + self.block, n))
                out[where] = where[rng.permutation(len(where))]
        else:
            out = rng.permutation(n)
        return out

    def carve(
        self, y: numpy.ndarray, target: Target, folds: int, seed: int
    ) -> Splits:
        """Makes cross-fitting folds: by group, contiguous in time, or shuffled.

        Args:
            y: The encoded target.
            target: The kind of target; it draws the shuffled folds.
            folds: Requested number of folds; capped at the number of groups
                when there are groups.
            seed: Seed of the shuffling for the shuffled folds.

        Returns:
            A list of (train positions, test positions) pairs, one per fold.
            Whole groups stay in one fold; with a block size (and no groups)
            folds are contiguous and unshuffled; otherwise they are shuffled,
            and stratified by class for a classification target.
        """
        rows = numpy.arange(len(y))
        if self.groups is not None:
            k = min(folds, len(pandas.unique(self.groups)))
            return list(GroupKFold(n_splits=k).split(rows, y, self.groups))
        if self.block is not None:
            return list(KFold(n_splits=folds).split(rows))
        return target.shuffle(y, folds, seed)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Fitting:
    """Cross-fitted skill of one feature under fixed settings and blocks.

    Attributes:
        target: The kind of target.
        cfg: Settings.
        blocks: The exchangeable blocks of the rows.
    """

    target: Target
    cfg: Config
    blocks: Blocks

    @classmethod
    def build(
        cls,
        task: str,
        cfg: Config,
        groups: pandas.Series | None = None,
        block: int | None = None,
    ) -> Self:
        """Builds the fitting of a test from its arguments.

        Args:
            task: `classification` or `regression`.
            cfg: Settings.
            groups: Group label per row, or None.
            block: Consecutive rows per time block, or None.

        Returns:
            The fitting.

        Raises:
            ValueError: If both `groups` and `block` are given, or the task
                is unknown.
        """
        blocks = Blocks.read(groups, block)
        return cls(target=Target.named(task), cfg=cfg, blocks=blocks)

    @staticmethod
    def design(series: pandas.Series) -> numpy.ndarray:
        """Builds the numeric design of one feature, keeping missing values.

        A numeric feature is one column (trees send NaN down a learned
        branch). Anything else is one-hot encoded, with a level for missing
        values; levels beyond the `MAX_LEVELS` most frequent are pooled.

        Args:
            series: One feature.

        Returns:
            A float64 array with one row per entry of `series`: one column
            for a numeric (non-boolean) feature, otherwise one column per
            level.
        """
        if pandas.api.types.is_numeric_dtype(
            series
        ) and not pandas.api.types.is_bool_dtype(series):
            return series.to_numpy(dtype="float64").reshape(-1, 1)
        labels = series.astype("object").where(series.notna(), "<missing>")
        labels = labels.astype(str)
        top = labels.value_counts().index[:MAX_LEVELS]
        pooled = labels.where(labels.isin(top), "<other>")
        return pandas.get_dummies(pooled).to_numpy(dtype="float64")

    def crossfit(
        self, x: numpy.ndarray, y: numpy.ndarray, seed: int
    ) -> tuple[float, numpy.ndarray]:
        """Computes the out-of-fold skill of a feature.

        Args:
            x: Feature design.
            y: The encoded target.
            seed: Seed of the folds and trees.

        Returns:
            A pair (skill, out-of-fold predictions), the predictions being
            the output of `Target.predict`.
        """
        splits = self.blocks.carve(y, self.target, self.cfg.folds, seed)
        pred = self.target.predict(x, y, splits, self.cfg, seed)
        return self.target.skill(pred, y), pred

    def rescore(
        self,
        pred: numpy.ndarray,
        y: numpy.ndarray,
        members: list[numpy.ndarray] | None,
        rng: numpy.random.Generator,
    ) -> float | None:
        """Computes the skill on one bootstrap resample.

        Args:
            pred: Output of `Target.predict`.
            y: The encoded target.
            members: Row positions of each group, so whole groups are
                resampled, or None to resample rows.
            rng: Random generator.

        Returns:
            The skill on the resample, or None when it cannot be computed (a
            class is missing, or a regression target is constant).
        """
        n = len(y)
        if members is not None:
            picks = rng.integers(0, len(members), size=len(members))
            index = numpy.concatenate([members[i] for i in picks])
        else:
            index = rng.integers(0, n, size=n)
        try:
            return self.target.skill(pred[index], y[index])
        except ValueError:
            # handled: uncomputable resample skill returned as None, documented
            return None

    def hedge(
        self,
        pred: numpy.ndarray,
        y: numpy.ndarray,
        rng: numpy.random.Generator,
    ) -> float:
        """Computes a one-sided lower bound on the skill by bootstrap.

        Rows are resampled, or whole groups when there are groups. Draws
        whose skill cannot be computed (a class is missing, or a regression
        target is constant) are skipped; if every draw is skipped the bound
        is -inf.

        Args:
            pred: Output of `Target.predict`.
            y: The encoded target.
            rng: Random generator.

        Returns:
            The `1 - confidence` quantile of the bootstrap skills, or -inf.
        """
        members = self.blocks.members()
        draws = list(
            map(
                operator.call,
                itertools.repeat(
                    lambda: self.rescore(pred, y, members, rng),
                    self.cfg.bootstrap,
                ),
            )
        )
        values = [v for v in draws if v is not None]
        if not values:
            return -math.inf
        return float(numpy.quantile(values, 1.0 - self.cfg.confidence))

    def measure(
        self,
        x: numpy.ndarray,
        y: numpy.ndarray,
        path: str,
        draw: Callable[
            [numpy.random.Generator], tuple[numpy.ndarray, numpy.ndarray]
        ],
    ) -> tuple[float, numpy.ndarray, list[float]]:
        """Cross-fits the observed skill and its permutation null.

        The folds and trees are seeded from `path` and are the same for the
        observed fit and every permuted one; `draw` permutes the design or
        the target with a generator seeded from `path` too.

        Args:
            x: Feature design.
            y: The encoded target.
            path: Seed path of the test.
            draw: Returns one permuted (design, target) pair from the
                generator.

        Returns:
            The observed skill, its out-of-fold predictions, and the skill
            of each of `cfg.permutations` permuted fits.
        """
        cfg = self.cfg
        seed = randomness.Stream(
            seed=cfg.seed, component=path, index=0
        ).narrow()
        skill, pred = self.crossfit(x, y, seed)
        rng = randomness.Stream(seed=cfg.seed, component=path, index=1).spawn()
        null = list(
            map(
                operator.call,
                itertools.repeat(
                    lambda: self.crossfit(*draw(rng), seed)[0],
                    cfg.permutations,
                ),
            )
        )
        return skill, pred, null

    @staticmethod
    def significance(observed: float, null: Sequence[float]) -> float:
        """Computes `(1 + #{null >= observed}) / (B + 1)` (Phipson and Smyth).

        Args:
            observed: The observed statistic.
            null: Statistics under permutations of the target.

        Returns:
            The permutation p-value, in (0, 1].
        """
        exceed = sum(1 for value in null if value >= observed)
        return (1.0 + exceed) / (len(null) + 1.0)
