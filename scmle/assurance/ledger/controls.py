"""Negative controls: how many discoveries appear when there is nothing real.

The whole exploration is re-run `B` times on data where the finding of
interest has been destroyed, and the number of discoveries in each re-run is
recorded. The gate compares the discoveries found on the real data with the
95th percentile of those counts: if the real count does not exceed it, the
findings do not clearly rise above the false-discovery floor and no claim is
promoted.

Two controls:

``Control.placebo``
    Permutes the *target* within strata (entity groups, or contiguous time
    blocks) and never globally on structured data, so the dependence between
    rows that share a group or a time block survives while any feature-target
    association inside a stratum is destroyed. A global permutation of grouped
    or drifting data destroys that dependence too, which makes the floor look
    lower than it is: the control then passes findings that are artefacts of
    the structure. `benchmarks.qualification.controls_check` measures this.

``Control.resample``
    For findings that do not use the target (drift, shape, pairwise feature
    structure). Each feature column is shuffled independently (within
    strata), which breaks association between features, or the order of
    contiguous blocks of each column is shuffled, which breaks time drift. It
    shuffles rather than bootstraps: it keeps each column's marginal
    distribution exactly and destroys the structure being controlled, which a
    resample would only do on average.

The percentile is the ``ceil(0.95 * (B + 1))``-th smallest re-run count, so
if the observed count is exchangeable with the re-run counts the gate passes
by chance with probability at most 1/21 for B = 20 (and at most 0.05 in
general), which is what a "95th percentile" gate is meant to give.

Monte Carlo error. With `B` repeats the 95th percentile is itself an
estimate. `Control` reports an approximate distribution-free interval
for it from order statistics and the exceedance p-value
``(1 + #{permuted >= observed}) / (B + 1)``, which is a valid p-value for
"the real count is not larger than a typical null count".
"""

from collections.abc import Callable
from collections.abc import Mapping
import dataclasses
import logging
import math
from typing import Any
from typing import ClassVar

import numpy
import pandas
from scipy import stats

from scmle.assurance.ledger import budget
from scmle.contracts import errors
from scmle.contracts import qualification
from scmle.contracts import records
from scmle.runtime import randomness

logger = logging.getLogger(__name__)

QUANTILE = 0.95
INTERVAL_CONFIDENCE = 0.90
PERMUTED_TARGET = "permuted_target"
RESAMPLING = "resampling"
COUNT_FUNCTION = Callable[[pandas.DataFrame, pandas.Series], int]


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Quantile:
    """Order-statistic estimates of a quantile of re-run counts.

    Attributes:
        q: Quantile level in (0, 1).
        confidence: Nominal coverage of the interval (`bracket`).
    """

    q: float = QUANTILE
    confidence: float = INTERVAL_CONFIDENCE

    def rank(self, b: int) -> int:
        """Returns the 0-based index of the ``ceil(q (B + 1))``-th smallest.

        Using ``B + 1`` (the observed count plus the B re-runs) makes the
        gate a Monte Carlo test: if the observed count is exchangeable with
        the re-run counts, ``P(observed > percentile) <= 1 - q``. With B = 20
        that is the largest of the 20 counts (``1/21 < 0.05``), not the
        19th, which would allow ``2/21 = 9.5%``.

        Args:
            b: Number of re-run counts.

        Returns:
            The index into the ascending-sorted counts, clamped to the range
            0 to ``b - 1``.
        """
        return min(b, max(1, math.ceil(self.q * (b + 1) - 1e-9))) - 1

    def percentile(self, counts: tuple[int, ...]) -> int:
        """Returns the conservative order-statistic percentile of the counts.

        It is the ``ceil(q * (B + 1))``-th smallest value (see `rank`).

        Args:
            counts: Discovery counts of the re-runs.

        Returns:
            The selected order statistic of `counts`.

        Raises:
            InputError: If `counts` is empty.
        """
        if not counts:
            raise errors.InputError("counts must not be empty")
        return sorted(counts)[self.rank(len(counts))]

    def bracket(self, counts: tuple[int, ...]) -> tuple[int, int]:
        """Returns an approximate distribution-free interval for the quantile.

        Uses the binomial distribution of the number of draws below the
        quantile to pick two order statistics. With few repeats the interval
        is wide and reaches the largest count; that is the honest statement
        of the error.

        Args:
            counts: Discovery counts of the re-runs.

        Returns:
            The (lower, upper) bounds, each an element of `counts`.

        Raises:
            InputError: If `counts` is empty.
        """
        b = len(counts)
        if b == 0:
            raise errors.InputError("counts must not be empty")
        ordered = sorted(counts)
        tail = (1.0 - self.confidence) / 2.0
        low = int(stats.binom.ppf(tail, b, self.q))
        high = int(stats.binom.ppf(1.0 - tail, b, self.q)) + 1
        return ordered[min(max(low - 1, 0), b - 1)], ordered[
            min(max(high - 1, 0), b - 1)
        ]

    def cover(self, b: int) -> float:
        """Returns the exact coverage of `bracket` for `b` draws.

        For continuous draws the number of them below the true q-quantile is
        binomial, and the interval from the k-th to the h-th smallest draw
        covers the quantile exactly when that number is at least k and at
        most h - 1. So the coverage is a binomial probability, not an
        approximation. With few draws it is below the nominal `confidence`,
        because the upper bound cannot pass the largest draw, which lies
        above the quantile with probability only `1 - q ** b`.

        Args:
            b: Number of re-runs.

        Returns:
            The probability that the interval contains the true q-quantile.

        Raises:
            InputError: If `b` is not positive.
        """
        if b <= 0:
            raise errors.InputError("b must be positive")
        tail = (1.0 - self.confidence) / 2.0
        low = int(stats.binom.ppf(tail, b, self.q))
        high = int(stats.binom.ppf(1.0 - tail, b, self.q)) + 1
        smallest = min(max(low - 1, 0), b - 1) + 1
        largest = min(max(high - 1, 0), b - 1) + 1
        return float(stats.binom.cdf(largest - 1, b, self.q)) - float(
            stats.binom.cdf(smallest - 1, b, self.q)
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Shuffle:
    """Shuffles values with one random generator, within strata when given.

    Attributes:
        rng: Random generator; advanced by every shuffle.
        strata: A label per entry; entries move only among equal labels.
            None shuffles globally, which is only right for rows that are
            exchangeable.
    """

    rng: numpy.random.Generator
    strata: numpy.ndarray | None = None

    @staticmethod
    def block(order: numpy.ndarray, size: int) -> numpy.ndarray:
        """Labels rows, ordered by `order`, by contiguous block.

        Args:
            order: Sort key per row (for example a timestamp or row
                position).
            size: Rows per block, at least 2.

        Returns:
            An integer block label per row; ties in `order` keep row order. A
            `size` that is not an integer of at least 2 raises an
            `InputError` from `qualification.Field.count`.
        """
        qualification.Field(name="block_size").count(size, minimum=2)
        ranks = numpy.empty(len(order), dtype=int)
        ranks[numpy.argsort(order, kind="stable")] = numpy.arange(len(order))
        return ranks // size

    def permute(self, values: numpy.ndarray) -> numpy.ndarray:
        """Permutes `values` within each stratum, or globally without strata.

        Args:
            values: The array to permute.

        Returns:
            A permuted copy.

        Raises:
            InputError: If `strata` is given and does not have one label per
                entry of `values`.
        """
        out = numpy.array(values, copy=True)
        if self.strata is None:
            return out[self.rng.permutation(len(out))]
        labels = numpy.asarray(self.strata)
        if len(labels) != len(out):
            raise errors.InputError("strata needs one label per row")
        order = numpy.argsort(labels, kind="stable")
        ordered = labels[order]
        cuts = numpy.flatnonzero(ordered[1:] != ordered[:-1]) + 1
        for block in numpy.split(order, cuts):
            out[block] = values[self.rng.permutation(block)]
        return out

    def scramble(self, features: pandas.DataFrame) -> pandas.DataFrame:
        """Shuffles every column independently (within strata when given).

        Args:
            features: The columns to shuffle.

        Returns:
            A new frame with the same index and columns.
        """
        out = {}
        for name in features.columns:
            out[name] = self.permute(features[name].to_numpy())
        return pandas.DataFrame(out, index=features.index)

    def jumble(
        self, features: pandas.DataFrame, blocks: numpy.ndarray
    ) -> pandas.DataFrame:
        """Shuffles the order of contiguous blocks of each column independently.

        Rows are first ordered by block label; a column's values keep their
        order inside each block but the blocks are laid out in a random
        order, which destroys slow drift while keeping short-range structure.

        Args:
            features: The columns to shuffle.
            blocks: Block label per row; one block order is drawn per column.

        Returns:
            A new frame with the same index and columns.
        """
        labels = numpy.asarray(blocks)
        order = numpy.argsort(labels, kind="stable")
        ordered = labels[order]
        cuts = numpy.flatnonzero(ordered[1:] != ordered[:-1]) + 1
        pieces = numpy.split(order, cuts)
        out = {}
        for name in features.columns:
            column = features[name].to_numpy()
            shuffled = numpy.array(column, copy=True)
            sequence = numpy.concatenate(
                [pieces[i] for i in self.rng.permutation(len(pieces))]
            )
            shuffled[order] = column[sequence]
            out[name] = shuffled
        return pandas.DataFrame(out, index=features.index)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Control:
    """The outcome of a negative control.

    Attributes:
        kind: `permuted_target` or `resampling`.
        scope: `strata` (within groups or blocks) or `global`.
        observed: Discoveries on the real data.
        permuted: Discovery counts of the B re-runs.
        p95: The 95th percentile of the permuted counts
            (`Quantile.percentile`).
        interval: Distribution-free interval for that percentile; its
            exact coverage is `Quantile.cover`.
        exceedance: The exceedance p-value,
            ``(1 + #{permuted >= observed}) / (B + 1)``.
        exceeds: Whether ``observed > p95``.
    """

    current: ClassVar[int] = 2

    kind: str
    scope: str
    observed: int
    permuted: tuple[int, ...]
    p95: int
    interval: tuple[int, int]
    exceedance: float
    exceeds: bool

    @property
    def b(self) -> int:
        """Number of re-runs."""
        return len(self.permuted)

    @property
    def message(self) -> str:
        """The sentence the report shows."""
        if self.exceeds:
            return (
                f"{self.observed} discoveries exceed the 95th percentile "
                f"({self.p95}) of {self.b} {self.kind} re-runs"
            )
        return (
            "findings do not clearly exceed the false-discovery floor: "
            f"{self.observed} discoveries, 95th percentile of {self.b} "
            f"{self.kind} re-runs is {self.p95}"
        )

    def encode(self) -> dict[str, Any]:
        """Builds the JSON-ready record (``negative_control.json``).

        Returns:
            A mapping of every field and the `schema_version`, plus the
            number of re-runs, the interval confidence, the report message
            and a note on Monte Carlo error; lists replace tuples.
        """
        return {
            records.KEY: self.current,
            "kind": self.kind,
            "scope": self.scope,
            "observed": self.observed,
            "permuted": list(self.permuted),
            "b": self.b,
            "p95": self.p95,
            "interval": list(self.interval),
            "p95_interval_confidence": INTERVAL_CONFIDENCE,
            "p95_interval_achieved_confidence": Quantile().cover(self.b),
            "exceedance": self.exceedance,
            "exceeds": self.exceeds,
            "message": self.message,
            "note": (
                "The 95th percentile is estimated from B re-runs and has "
                "Monte Carlo error; the interval is distribution-free "
                "and its confidence is the achieved value, which is "
                "below the nominal one when B is small."
            ),
        }

    @classmethod
    def decode(cls, record: Mapping[str, Any]) -> "Control":
        """Rebuilds a result from its JSON record.

        Args:
            record: A mapping with the fields written by `encode`, at any
                schema version.

        Returns:
            The result described by the record. The fields are not
            validated, `b`, `message` and the other derived entries are
            ignored, and a missing key raises `KeyError`.
        """
        record = records.Version(cls.current, cls.__name__).load(record)
        counts = tuple(int(c) for c in record["permuted"])
        low, high = record["interval"]
        return cls(
            kind=record["kind"],
            scope=record["scope"],
            observed=int(record["observed"]),
            permuted=counts,
            p95=int(record["p95"]),
            interval=(int(low), int(high)),
            exceedance=float(record["exceedance"]),
            exceeds=bool(record["exceeds"]),
        )

    @classmethod
    def summarize(
        cls, kind: str, scope: str, observed: int, counts: tuple[int, ...]
    ) -> "Control":
        """Builds the result for an observed count and the re-run counts.

        Args:
            kind: `permuted_target` or `resampling`.
            scope: `strata`, `blocks` or `global`.
            observed: Discoveries on the real data.
            counts: Discovery counts of the re-runs.

        Returns:
            The control result, with the 95th percentile, its interval and
            the exceedance p-value computed from `counts`.

        Raises:
            InputError: If there are fewer re-runs than the minimum number of
                permutations, or `observed` is not a non-negative integer.
        """
        qualification.Field(name="observed").count(observed)
        if len(counts) < budget.MIN_PERMUTATIONS:
            raise errors.InputError(
                f"a control needs at least {budget.MIN_PERMUTATIONS} re-runs"
            )
        quantile = Quantile()
        p95 = quantile.percentile(counts)
        large = sum(1 for c in counts if c >= observed)
        control = cls(
            kind=kind,
            scope=scope,
            observed=observed,
            permuted=counts,
            p95=p95,
            interval=quantile.bracket(counts),
            exceedance=(1 + large) / (len(counts) + 1),
            exceeds=observed > p95,
        )
        logger.info(
            "the %s control %s the floor",
            kind,
            "exceeds" if control.exceeds else "does not exceed",
        )
        return control

    @classmethod
    def placebo(
        cls,
        discoveries: COUNT_FUNCTION,
        features: pandas.DataFrame,
        target: pandas.Series,
        *,
        observed: int,
        b: int,
        seed: int,
        strata: numpy.ndarray | None,
        component: str = "ledger.control.permuted_target",
    ) -> "Control":
        """Re-runs the exploration with the target permuted within strata.

        Args:
            discoveries: Runs the *whole* exploration (registration, tests
                and the online rule) on the given data and returns the number
                of rejections. It must be the same function used on the real
                data.
            features: Exploration features, unchanged in every re-run.
            target: Exploration target.
            observed: Discoveries on the real data.
            b: Number of re-runs, at least 20.
            seed: Run seed; re-run `i` uses stream ``(seed, component, i)``.
            strata: Group label or time-block label per row. Pass None only
                for rows that are exchangeable (no groups, no time order):
                the result is then labelled `global`.
            component: Name of the random stream.

        Returns:
            The control result, of kind `permuted_target` and scope `global`
            (no strata) or `strata`.

        Raises:
            InputError: If `b` is below the minimum or `strata` has the wrong
                length.
        """
        qualification.Field(name="b").count(b, minimum=budget.MIN_PERMUTATIONS)
        if strata is not None and len(strata) != len(target):
            raise errors.InputError("strata needs one label per row")
        counts = []
        for repeat in range(b):
            rng = randomness.Stream(
                seed=seed, component=component, index=repeat
            ).spawn()
            values = Shuffle(rng=rng, strata=strata).permute(target.to_numpy())
            shuffled = pandas.Series(
                values, index=target.index, name=target.name
            )
            counts.append(int(discoveries(features, shuffled)))
        return cls.summarize(
            PERMUTED_TARGET,
            "global" if strata is None else "strata",
            observed,
            tuple(counts),
        )

    @classmethod
    def resample(
        cls,
        discoveries: COUNT_FUNCTION,
        features: pandas.DataFrame,
        target: pandas.Series,
        *,
        observed: int,
        b: int,
        seed: int,
        mode: str = "columns",
        strata: numpy.ndarray | None = None,
        blocks: numpy.ndarray | None = None,
        component: str = "ledger.control.resampling",
    ) -> "Control":
        """Re-runs the exploration with the features shuffled.

        Args:
            discoveries: Runs the whole exploration and returns the
                rejections.
            features: Exploration features.
            target: Exploration target, passed through unchanged.
            observed: Discoveries on the real data.
            b: Number of re-runs, at least 20.
            seed: Run seed.
            mode: `columns` (independent column shuffles, breaks association
                between features) or `blocks` (shuffles contiguous blocks of
                each column, breaks time drift; needs `blocks`).
            strata: Labels within which `columns` shuffles; None is global.
            blocks: Block label per row for `blocks` mode.
            component: Name of the random stream.

        Returns:
            The control result (kind `resampling`); its scope is `blocks` in
            `blocks` mode, otherwise `strata` or `global`.

        Raises:
            InputError: On an unknown mode, `blocks` mode without labels, or
                `b` below the minimum.
        """
        qualification.Field(name="b").count(b, minimum=budget.MIN_PERMUTATIONS)
        if mode not in ("columns", "blocks"):
            raise errors.InputError("mode must be 'columns' or 'blocks'")
        if mode == "blocks" and blocks is None:
            raise errors.InputError("blocks mode needs block labels")
        counts = []
        for repeat in range(b):
            rng = randomness.Stream(
                seed=seed, component=component, index=repeat
            ).spawn()
            shuffle = Shuffle(rng=rng, strata=strata)
            if blocks is not None and mode == "blocks":
                changed = shuffle.jumble(features, blocks)
            else:
                changed = shuffle.scramble(features)
            counts.append(int(discoveries(changed, target)))
        scope = (
            "blocks"
            if mode == "blocks"
            else ("global" if strata is None else "strata")
        )
        return cls.summarize(RESAMPLING, scope, observed, tuple(counts))
