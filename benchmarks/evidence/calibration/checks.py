"""The judgements of the C3 calibration and the record they read.

A `Scenario` is one simulated world and the product call it calibrates;
its `Check`s judge the records of its trials:

* `Rate` of kind `coverage`: the share of intervals holding the truth.
* `Rate` of kind `size`: the share of rejections when the null holds.
* `Uniform` (rank): a rank that a calibrated procedure spreads evenly over
  `BINS` equal-probability bins.

Every rate gets a two-sided Clopper-Pearson interval at the level the
package's `level` gives, every bin of a rank one at that level over
`BINS`; `chance` is the exact chance such a bound detects a `DELTA`
miscalibration and `search` the trial count at which it reaches `power`.
"""

import abc
from collections.abc import Callable
from collections.abc import Sequence
import dataclasses
import functools
import math
from typing import Any

import numpy
from scipy import stats

from benchmarks import acceptance
from scmle.contracts import errors
import scmle.evaluation.coverage

# Half the gap between the conventional levels 0.90 and 0.95: an interval
# whose coverage is off by more reports closer to another conventional
# level than its own, and a size 0.075 is half again the 0.05 promised.
DELTA = 0.025
# Rank bins: ten keeps each bin's share (0.1) four times DELTA, so a bin
# DELTA heavy is a 25 percent excess, and divides the 200-value rank grids
# of the conformal and permutation scenarios into whole bins.
BINS = 10
# A rank on a grid k / m lands on a bin edge when m is a multiple of BINS;
# 1 - p can round to just below that edge (1 - 0.8 = 0.19999999999999996).
# EDGE lifts such ranks back: it is ~1e6 times the double rounding error of
# a rank times BINS (~1e-15) and ~1e-6 of the finest grid step used (1/200),
# so no rank moves past an edge it truly lies below.
EDGE = 1e-9
STATES = ("nominal", "liberal", "conservative", "nonuniform", "errored")
# The confidence of every product interval a scenario calls and one minus
# the level of every test: the conventional 0.95.
LEVEL = 0.95


class Check(abc.ABC):
    """A judgement of one recorded field over the trials of a scenario."""

    field: str
    location: str

    @abc.abstractmethod
    def judge(
        self, values: Sequence[float | None], level: float
    ) -> dict[str, Any]:
        """Decides whether the records are nominal.

        Args:
            values: One record per trial; None where the trial errored.
            level: Error rate of the exact bound.

        Returns:
            The counts, the exact bound and the state.
        """

    @abc.abstractmethod
    def plan(self, level: float) -> int:
        """Trials that detect a `DELTA` miscalibration with chance `power`.

        Args:
            level: Error rate of the exact bound.

        Returns:
            The trial count.
        """

    @abc.abstractmethod
    def chance(self, trials: int, level: float) -> float:
        """Exact chance of detecting a `DELTA` miscalibration.

        Args:
            trials: Trials run.
            level: Error rate of the exact bound.

        Returns:
            The probability that the bound excludes the nominal value.
        """


@dataclasses.dataclass(frozen=True)
class Rate(Check):
    """A coverage or a size against its nominal rate.

    Attributes:
        field: The 0/1 record judged.
        nominal: The rate the product promises.
        liberal: -1 when a low rate is the unsafe side (coverage), +1 when
            a high rate is (size).
        location: The product code that produced the record, when narrower
            than the scenario's.
        exact: False when the product promises only that the rate is no
            worse than `nominal` (see the module's Promises).
    """

    field: str
    nominal: float
    liberal: int
    location: str = ""
    exact: bool = True

    @property
    def kind(self) -> str:
        """`coverage` or `size`."""
        return "coverage" if self.liberal < 0 else "size"

    def judge(
        self, values: Sequence[float | None], level: float
    ) -> dict[str, Any]:
        """Counts the hits and bounds their rate exactly.

        Args:
            values: One 0/1 record per trial; None where the trial errored,
                counted against the product.
            level: Two-sided error rate of the Clopper-Pearson interval.

        Returns:
            The kind, promise (`exact` or `bound`), nominal rate, count,
            trials, rate, bounds, errors and state.
        """
        against = 1.0 if self.liberal > 0 else 0.0
        flags = [against if v is None else v for v in values]
        count, trials = int(sum(flags)), len(flags)
        low, high = scmle.evaluation.coverage.Binomial(
            covered=count, rows=trials
        ).interval(level=1 - level)
        state = "nominal"
        if high < self.nominal:
            state = "liberal" if self.liberal < 0 else "conservative"
        elif low > self.nominal:
            state = "liberal" if self.liberal > 0 else "conservative"
        return {
            "field": self.field,
            "kind": self.kind,
            "promise": "exact" if self.exact else "bound",
            "nominal": self.nominal,
            "count": count,
            "trials": trials,
            "rate": count / trials if trials else None,
            "low": low,
            "high": high,
            "errors": sum(v is None for v in values),
            "state": state,
        }

    def plan(self, level: float) -> int:
        """Trials that see the rate `DELTA` off on its unsafe side.

        Args:
            level: Two-sided error rate of the bound.

        Returns:
            The planned count (`search`).
        """
        truth = self.nominal + self.liberal * DELTA
        return search(self.nominal, truth, level)

    def chance(self, trials: int, level: float) -> float:
        """Exact chance of seeing the rate `DELTA` off on its unsafe side.

        Args:
            trials: Trials run.
            level: Two-sided error rate of the bound.

        Returns:
            The probability (`chance`).
        """
        truth = self.nominal + self.liberal * DELTA
        return chance(self.nominal, truth, trials, level)


@dataclasses.dataclass(frozen=True)
class Uniform(Check):
    """A rank that is uniform on [0, 1) when the procedure is calibrated.

    Attributes:
        field: The rank judged, in [0, 1).
        location: The product code that produced the record, when narrower
            than the scenario's.
        bins: Equal-probability bins.
    """

    field: str
    location: str = ""
    bins: int = BINS

    @property
    def kind(self) -> str:
        """`rank`."""
        return "rank"

    def judge(
        self, values: Sequence[float | None], level: float
    ) -> dict[str, Any]:
        """Fills the bins and bounds each bin's share exactly.

        Args:
            values: One rank per trial; None where the trial errored.
            level: Error rate shared by the bins (Bonferroni).

        Returns:
            The kind, bin counts, trials, the share and bounds of the bin
            furthest from `1 / bins`, errors and state.
        """
        ranks = [v for v in values if v is not None]
        counts = [0] * self.bins
        for rank in ranks:
            place = math.floor(rank * self.bins + EDGE)
            counts[min(place, self.bins - 1)] += 1
        share = 1 / self.bins
        worst, state = 0, "nominal"
        bounds = [(0.0, 1.0)] * self.bins
        if ranks:
            bounds = [
                scmle.evaluation.coverage.Binomial(
                    covered=c, rows=len(ranks)
                ).interval(level=1 - level / self.bins)
                for c in counts
            ]
            worst = max(
                range(self.bins),
                key=lambda b: abs(counts[b] / len(ranks) - share),
            )
            if any(high < share or low > share for low, high in bounds):
                state = "nonuniform"
        errored = len(values) - len(ranks)
        return {
            "field": self.field,
            "kind": self.kind,
            "nominal": share,
            "bins": counts,
            "trials": len(values),
            "rate": counts[worst] / len(ranks) if ranks else None,
            "low": bounds[worst][0],
            "high": bounds[worst][1],
            "errors": errored,
            "state": "errored" if errored else state,
        }

    def plan(self, level: float) -> int:
        """Trials that see one bin `DELTA` heavier than its share.

        Args:
            level: Error rate shared by the bins.

        Returns:
            The planned count (`search`).
        """
        share = 1 / self.bins
        return search(share, share + DELTA, level / self.bins)

    def chance(self, trials: int, level: float) -> float:
        """Exact chance of seeing one bin `DELTA` heavier than its share.

        Args:
            trials: Trials run.
            level: Error rate shared by the bins.

        Returns:
            The probability (`chance`).
        """
        share = 1 / self.bins
        return chance(share, share + DELTA, trials, level / self.bins)


@dataclasses.dataclass(frozen=True)
class Scenario:
    """A simulated world and the product call it calibrates.

    Attributes:
        name: Unique name; it also seeds the trials.
        location: The product function called, `path:qualified name`.
        draw: One trial: simulates, calls the product, returns the records.
        checks: What is judged of the records.
    """

    name: str
    location: str
    draw: Callable[[numpy.random.Generator], dict[str, float]]
    checks: tuple[Check, ...]


def accepted(record: dict[str, Any]) -> bool:
    """Whether a judged check keeps its promise.

    Args:
        record: A check's judgement, as `Check.judge` returns it.

    Returns:
        True when it is `nominal`, or `conservative` under a one-sided
        promise (`promise: bound`).
    """
    state = record.get("state")
    return state == "nominal" or (
        state == "conservative" and record.get("promise") == "bound"
    )


def chance(null: float, truth: float, trials: int, level: float) -> float:
    """Exact chance that the two-sided bound excludes `null`.

    Args:
        null: The nominal rate.
        truth: The true rate.
        trials: Trials run.
        level: Two-sided error rate of the Clopper-Pearson interval.

    Returns:
        The probability, under `truth`, that the interval misses `null`.
    """
    k = numpy.arange(trials + 1)
    low = numpy.where(
        k > 0, stats.beta.ppf(level / 2, numpy.maximum(k, 1), trials - k + 1), 0
    )
    high = numpy.where(
        k < trials,
        stats.beta.ppf(1 - level / 2, k + 1, numpy.maximum(trials - k, 1)),
        1,
    )
    excluded = (high < null) | (low > null)
    return float(stats.binom.pmf(k, trials, truth)[excluded].sum())


@functools.cache
def search(null: float, truth: float, level: float) -> int:
    """Trials whose exact chance of seeing `truth` reaches `power`.

    The chance is a saw-tooth in the count, so the bisection returns a count
    that reaches `power`, not always the smallest that does.

    Args:
        null: The nominal rate.
        truth: The miscalibrated rate to detect.
        level: Two-sided error rate of the bound.

    Returns:
        The count.

    Raises:
        InputError: If no count up to `acceptance.LIMIT` reaches `power`.
    """
    power = acceptance.load()["power"].value
    low, high = 0, 1
    while chance(null, truth, high, level) < power:
        low, high = high, high * 2
        if high > acceptance.LIMIT:
            raise errors.InputError(
                f"no count up to {acceptance.LIMIT} detects {truth}"
            )
    while high - low > 1:
        middle = (low + high) // 2
        if chance(null, truth, middle, level) >= power:
            high = middle
        else:
            low = middle
    return high


def rank(p: float) -> float:
    """The complement of a p-value, uniform on [0, 1) under the null."""
    return min(1.0 - p, math.nextafter(1.0, 0.0))


class Lattice:
    """Randomized ranks of tests whose p-values sit on a lattice.

    An exact discrete test (a binomial count, a permutation count) gives
    p-values on a grid, with positive mass at each grid point, so `rank` of
    its p-value is not uniform even when the test's size is nominal: bins
    that hold no grid point stay empty and the bin holding ``p = 1`` (rank
    0) overfills. The randomized probability integral transform
    ``rank = 1 - p + U * P(p_value = p)``, with ``U`` uniform on [0, 1)
    and drawn independently of the data, is exactly uniform under the null
    (the randomized PIT for discrete data of Czado, Gneiting and Held 2009,
    Biometrics 65(4)). Its rejection record stays on the plain p-value.
    """

    @classmethod
    def rank(cls, p: float, mass: float, draw: float) -> float:
        """The randomized rank of a discrete p-value.

        Args:
            p: The test's p-value, the null chance of a statistic at least
                as extreme as the one seen.
            mass: The null chance that the p-value equals `p`.
            draw: A uniform draw on [0, 1), independent of the data.

        Returns:
            The rank in [0, 1), uniform under the null.
        """
        return min(1.0 - p + draw * mass, math.nextafter(1.0, 0.0))

    @classmethod
    def binomial(cls, count: int, total: int) -> float:
        """The atom of the two-sided binomial test at one half.

        `scipy.stats.binomtest` at ``p = 0.5`` gives the same p-value to
        every count at the same distance from ``total / 2``, so the atom is
        the null chance of that distance.

        Args:
            count: The count seen.
            total: The number of trials.

        Returns:
            The null chance that the test's p-value equals the one seen.
        """
        counts = numpy.arange(total + 1)
        tied = numpy.abs(2 * counts - total) == abs(2 * count - total)
        return float(stats.binom.pmf(counts[tied], total, 0.5).sum())
