"""Circular blocks of an automatic length for the temporal bootstrap.

A series is resampled in circular blocks (Politis and Romano, 1992): each
block starts at a uniformly drawn row and wraps past the last row to the
first, so every row is drawn equally often and the resample statistic is
centred on the full-sample one (`Blocks.circle`). Moving blocks that stop
at the last row under-sample both ends of the series.

The block length is at least `Block.fixed` (`sqrt(n)`), lengthened to the
circular-bootstrap optimum of Politis and White (2004, with the correction
of Patton, Politis and White, 2009) estimated on the metric's influence
series (`Block.influence`, jackknife pseudo-values) when that is longer, so
a metric of strongly dependent errors gets the longer blocks it needs
(`Block.choose`, `Series.length`).

With blocks of `l` rows out of `n`, the circular-bootstrap variance of a
mean is `sigma^2 / n * (1 - l / n)` for independent rows (`Blocks.widen`),
so the interval's half-widths are scaled by `sqrt(n / (n - l))`; and since
that variance is estimated from about `b = n / l` independent blocks, they
are scaled again by `t_(b-1) / z` at the interval's level
(`Blocks.student`), as a cluster-robust interval of `b` clusters uses `t`
with `b - 1` degrees of freedom.

The metrics with closed-form influences, which the bootstrap studentizes,
are in `scmle.evaluation.influence`. A zero-width interval at a bound of
the metric's range gets the exact zero-failure bound instead
(`Blocks.edge`).
"""

import dataclasses
import logging
import math

import numpy
import pandas
from scipy import stats

from scmle.contracts import errors
from scmle.contracts import models
from scmle.evaluation import diagnostics

logger = logging.getLogger(__name__)

# Rows of the series the influence is computed on: the jackknife scores the
# metric once per row on the others, so it costs STRETCH^2 = 1e6 rows
# scored, a quarter of `bootstrap.Uncertainty.budget`. At 1,000 rows the
# correlogram cut-off `2 sqrt(log10(n) / n)` is 0.11, so a dependence of
# lag correlation above 0.11 is detected.
STRETCH = 1000
# Politis-White constants: `CRITICAL` times `sqrt(log10(n) / n)` is the
# approximate 95 percent bound of a sample autocorrelation of independent
# rows (2 standard errors, with the log10(n) factor making the test
# conservative over the lags searched); `RUN` (at least) consecutive lags
# inside it end the search for the last significant lag (K_n = max(5,
# sqrt(log10 n)) in the paper).
CRITICAL = 2.0
RUN = 5
# Caps of the length, as in the authors' reference code: at most `CAP`
# times sqrt(n), and at most a `SHARE`-th of the rows, so a resample has
# at least `SHARE` blocks to vary.
CAP = 3.0
SHARE = 3.0
# Smallest series the length can be estimated from: one lag needs two rows.
LEAST = 2
# The fewest rows of a fixed-length block (`Block.fixed`): the length used where
# no influence series is computed (a caller's draw without a length, such
# as the champion comparison, and a series too short to score). An AR(1)
# of lag-one correlation 0.5 keeps 0.5^5 = 3 percent of its correlation
# past five rows.
SHORTEST = 5
# The values each metric can take, by name. A widened (`Blocks.expand`) or
# studentized (`bootstrap.Uncertainty.bound`) interval is clipped to it, so
# a near-perfect score cannot get a bound past its ceiling (an accuracy
# above 1) or an error a bound below 0. These are definitions, not
# estimates: proportions, AUCs, F scores, ranking gains and the integrated
# Brier score (a time-averaged Brier score) lie in [0, 1]; losses and
# absolute errors in [0, inf); SMAPE (`forecast.Misses.smape`, a fraction) in
# [0, 2]; Cohen's weighted kappa in [-1, 1]; R^2 in (-inf, 1]. Qini and
# uplift at 30 percent are differences of gains with no fixed range, and a
# metric not listed (a plug-in) is left unclipped.
UNIT = (0.0, 1.0)
POSITIVE = (0.0, numpy.inf)
RANGES = {
    **dict.fromkeys(
        (
            "roc_auc",
            "roc_auc_ovr",
            "pr_auc",
            "f1",
            "f1_macro",
            "balanced_accuracy",
            "accuracy",
            "accuracy_levels",
            "f1_macro_labels",
            "f1_micro_labels",
            "hamming",
            "subset_accuracy",
            "ndcg",
            "map",
            "mrr",
            "precision_at_10",
            "recall_at_10",
            "c_index",
            "td_auc",
            "ibs",
        ),
        UNIT,
    ),
    **dict.fromkeys(
        (
            "log_loss",
            "mae",
            "rmse",
            "mace",
            "mase",
            "forecast_mae",
            "mae_scaled",
        ),
        POSITIVE,
    ),
    "forecast_smape": (0.0, 2.0),
    "qwk": (-1.0, 1.0),
    "r2": (-numpy.inf, 1.0),
    "r2_mean": (-numpy.inf, 1.0),
}


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Series:
    """A series whose circular block length is estimated.

    Attributes:
        values: The series, in time order.
        total: Rows of the whole series `n` when `values` is a stretch of
            it (the autocovariances come from the stretch, the optimum
            scales with the whole); None for `len(values)`.
    """

    values: numpy.ndarray
    total: int | None = None

    @staticmethod
    def window(lags: numpy.ndarray, span: int) -> numpy.ndarray:
        """The flat-top lag window of Politis and Romano (1995).

        Args:
            lags: Absolute lags.
            span: The bandwidth `M`.

        Returns:
            1 up to `M / 2`, falling linearly to 0 at `M`, 0 beyond.
        """
        ratio = lags / span
        return numpy.clip(2.0 * (1.0 - ratio), 0.0, 1.0)

    @staticmethod
    def cutoff(correlations: numpy.ndarray, rows: int) -> int:
        """The last significant lag `m` of an autocorrelation sequence.

        Args:
            correlations: Sample autocorrelations at lags 0, 1, ...
            rows: Length of the series.

        Returns:
            The smallest `m` after which `RUN` (or `sqrt(log10(n))`)
            consecutive autocorrelations lie within
            `CRITICAL * sqrt(log10(n) / n)`; the last lag searched when
            none does.
        """
        bound = CRITICAL * math.sqrt(math.log10(rows) / rows)
        run = max(RUN, math.ceil(math.sqrt(math.log10(rows))))
        small = numpy.abs(correlations[1:]) < bound
        for lag in range(len(small) - run + 1):
            if small[lag : lag + run].all():
                return lag
        return len(small)

    def length(self) -> int:
        """The Politis-White circular block length of the series.

        `b = (2 G^2 / D)^(1/3) n^(1/3)` with `G = sum lambda(k / M) |k| R(k)`,
        `D = 4/3 (sum lambda(k / M) R(k))^2` over `|k| <= M = 2 m`, `R` the
        sample autocovariance and `m` its last significant lag (`cutoff`).

        Returns:
            The length rounded to whole rows, at least 1 and at most
            `min(CAP sqrt(n), n / SHARE)`; 1 for a constant series.

        Raises:
            InputError: For fewer than `LEAST` values.
        """
        values = self.values
        rows = len(values)
        if rows < LEAST:
            logger.debug("block length refused: %d values", rows)
            raise errors.InputError(
                f"a block length needs at least {LEAST} values, got {rows}"
            )
        centred = numpy.asarray(values, dtype=float) - numpy.mean(values)
        lags = min(rows - 1, max(int(CAP * math.sqrt(rows)), RUN) + RUN)
        covariances = numpy.array(
            [centred[: rows - k] @ centred[k:] / rows for k in range(lags + 1)]
        )
        if covariances[0] <= 0:
            return 1
        span = max(2 * self.cutoff(covariances / covariances[0], rows), 1)
        span = min(span, lags)
        steps = numpy.arange(span + 1)
        weights = self.window(steps, span) * covariances[: span + 1]
        spread = weights[0] + 2 * weights[1:].sum()
        slope = 2 * (steps * weights).sum()
        if spread <= 0:
            return 1
        whole = rows if self.total is None else self.total
        best = (1.5 * (slope / spread) ** 2) ** (1 / 3) * whole ** (1 / 3)
        return int(
            min(max(round(best), 1), CAP * math.sqrt(whole), whole / SHARE)
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Blocks:
    """Rows of a series resampled in blocks, or independent units.

    Attributes:
        rows: Length of the series `n` (or the groups or rows, the
            independent units, when `block` is None).
        block: Rows per block `l`; None for a bootstrap of rows or groups.
    """

    rows: int
    block: int | None = None

    def count(self) -> int:
        """The independent units of a resample.

        Returns:
            `rows` without blocks; else the blocks, `ceil(rows / block)`.
        """
        return self.rows if self.block is None else -(-self.rows // self.block)

    def circle(
        self, rng: numpy.random.Generator
    ) -> tuple[numpy.ndarray, numpy.ndarray]:
        """One circular block resample of the series.

        Args:
            rng: Source of randomness.

        Returns:
            `rows` positions: `ceil(rows / block)` blocks, each starting at
            a uniform row and wrapping from the last row to the first, the
            last block truncated; and the block (independent unit) of each
            position.

        Raises:
            InputError: Without a block length.
        """
        if self.block is None:
            logger.debug("circular resample refused: no block length")
            raise errors.InputError("a circular resample needs a block")
        count = self.count()
        starts = rng.integers(0, self.rows, count)
        positions = (starts[:, None] + numpy.arange(self.block)) % self.rows
        units = numpy.repeat(numpy.arange(count), self.block)
        return positions.ravel()[: self.rows], units[: self.rows]

    def widen(self) -> float:
        """The factor that undoes the block shrinkage of the variance.

        For independent rows of variance `sigma^2`, a block mean `B` and the
        full mean `X` have `Var(B - X) = sigma^2 (1 / l - 1 / n)`, and the
        circular-bootstrap mean averages `n / l` such block means, so its
        variance is `sigma^2 / n * (1 - l / n)`.

        Returns:
            `sqrt(n / (n - l))`, the scale of the interval's half-widths;
            1 without blocks.
        """
        if self.block is None:
            return 1.0
        return math.sqrt(self.rows / (self.rows - self.block))

    @staticmethod
    def student(count: int, level: float) -> float:
        """The small-sample factor of a variance from `count` blocks.

        Args:
            count: Independent blocks per resample, `b`.
            level: Two-sided confidence, in percent.

        Returns:
            `t_(b-1) / z` at the upper `(100 + level) / 200` quantile; 1
            for fewer than `LEAST` blocks (no degrees of freedom to count).
        """
        if count < LEAST:
            return 1.0
        upper = (100 + level) / 200
        return float(stats.t.ppf(upper, count - 1) / stats.norm.ppf(upper))

    def expand(
        self,
        interval: list[float],
        estimate: float,
        level: float,
        name: str,
    ) -> list[float]:
        """Scales an interval's half-widths by `widen` and `student`.

        Args:
            interval: The bootstrap interval, low then high.
            estimate: The full-sample metric it surrounds.
            level: Two-sided confidence of the interval, in percent.
            name: Metric name, whose `RANGES` entry bounds the result.

        Returns:
            `estimate - w (estimate - low)` and `estimate + w (high -
            estimate)` with `w = widen() * student(ceil(rows / block),
            level)`, clipped to the metric's `RANGES` (unclipped for a
            metric not listed); `interval` itself when `block` is None or
            not below `rows`.
        """
        if self.block is None or self.block >= self.rows:
            return interval
        scale = self.widen() * self.student(self.count(), level)
        low, high = interval
        floor, ceiling = RANGES.get(name, (-numpy.inf, numpy.inf))
        return [
            float(max(estimate - scale * (estimate - low), floor)),
            float(min(estimate + scale * (high - estimate), ceiling)),
        ]

    def edge(
        self,
        interval: list[float],
        estimate: float,
        level: float,
        name: str,
    ) -> list[float]:
        """The exact interval of a sample sitting at a bound of its metric.

        When every independent unit scores the metric's best (or worst) value,
        every resample does too and the bootstrap gives a zero-width interval,
        which covers nothing short of a perfect truth (C3 ranking mrr: 15
        queries at MRR 1 in most trials, true MRR 0.993, covered 35 of 200).
        Observing none of `K` units off the bound, the exact (Clopper-Pearson)
        upper bound of the share of units off it is `1 - (tail)^(1/K)` at the
        one-sided tail `(100 - level) / 200`, and a metric that is a mean of
        unit values within `RANGES` moves from the bound by at most that share
        times the range. For a metric that is not a mean of unit values (F1, a
        ratio) the same share bounds the units that could move it, so the width
        is a heuristic there, not exact.

        `K` is `count()`: the groups or rows, or for a series the blocks,
        `ceil(rows / block)`.

        Args:
            interval: The bootstrap interval, low then high.
            estimate: The full-sample metric.
            level: Two-sided confidence, in percent.
            name: Metric name, whose `RANGES` entry gives the bounds.

        Returns:
            `interval` unless it has zero width at a finite bound of the
            metric's range; then from that bound inward by `(1 -
            tail^(1/K))` times the range.
        """
        floor, ceiling = RANGES.get(name, (-numpy.inf, numpy.inf))
        low, high = interval
        bounded = numpy.isfinite(floor) and numpy.isfinite(ceiling)
        if low != high or not bounded or estimate not in (floor, ceiling):
            return interval
        tail = (100 - level) / 200
        width = (1 - tail ** (1 / max(self.count(), 1))) * (ceiling - floor)
        if estimate == ceiling:
            return [float(ceiling - width), float(ceiling)]
        return [float(floor), float(floor + width)]


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Block:
    """The evaluation data and cached predictions a block length is read on.

    Attributes:
        inputs: The evaluation data, with its metric and positive class.
        replay: The cached predictions.
    """

    inputs: diagnostics.Input
    replay: models.Estimator

    @staticmethod
    def fixed(rows: int) -> int:
        """The block length used without an influence series.

        Args:
            rows: Length of the series.

        Returns:
            `max(SHORTEST, int(sqrt(rows)))`, the rule of the moving blocks
            this module replaced.
        """
        return max(SHORTEST, int(math.sqrt(rows)))

    def attempt(
        self, frame: pandas.DataFrame, target: pandas.Series
    ) -> float | None:
        """The metric of some rows, or None when it cannot score them.

        Args:
            frame: The rows' features.
            target: Their labels.

        Returns:
            The score; None when the metric raises a `ValueError` (such as
            for rows missing a class), which the callers count or
            neutralize.
        """
        try:
            return float(
                self.inputs.metric.score(
                    self.replay, frame, target, self.inputs.positive
                )
            )
        except ValueError:  # handled: the caller counts or neutralizes it
            return None

    def influence(
        self, features: pandas.DataFrame, target: pandas.Series
    ) -> numpy.ndarray:
        """Jackknife pseudo-values of the metric on its first `STRETCH` rows.

        The pseudo-value `s * T - (s - 1) * T_(-i)` of row `i` on a stretch
        of `s` rows is its empirical influence on the metric (exactly the
        row's own value for a mean), so its autocorrelation is the
        dependence the bootstrap must preserve.

        Args:
            features: The evaluation features, in time order.
            target: The evaluation target, in time order.

        Returns:
            One pseudo-value per row of the stretch; a row whose deletion
            could not be scored (`attempt`) gets the mean of the others (no
            influence on the correlogram). Empty when the stretch itself
            cannot be scored.
        """
        stretch = min(len(target), STRETCH)
        positions = numpy.arange(stretch)
        whole = self.attempt(features.iloc[positions], target.iloc[positions])
        if whole is None:
            return numpy.empty(0)
        found = numpy.full(stretch, numpy.nan)
        for row in range(stretch):
            kept = numpy.delete(positions, row)
            left = self.attempt(features.iloc[kept], target.iloc[kept])
            if left is not None:
                found[row] = stretch * whole - (stretch - 1) * left
        scored = numpy.isfinite(found)
        if not scored.any():
            return numpy.empty(0)
        found[~scored] = found[scored].mean()
        return found

    def choose(
        self, features: pandas.DataFrame, target: pandas.Series
    ) -> int | None:
        """The circular block length of a temporal bootstrap.

        The Politis-White length minimizes the error of the variance estimate,
        trading the O(1/l) truncation bias for less noise. Alone it was measured
        too short for coverage on the C3 AR(1) regression world (median 4 rows;
        917 of 1,000 rmse intervals covered against 934 with the floor), where
        the squared errors are correlated 0.25 at lag one. The floor `fixed`
        keeps the earlier length; Politis-White lengthens it under strong
        dependence, and `Blocks.widen` and `Blocks.student` remove the variance
        cost of the longer block.

        Args:
            features: The evaluation features, indexed from zero.
            target: The evaluation target, in time order.

        Returns:
            None for data that is not temporal or is grouped; else the
            larger of `fixed` and the Politis-White length
            (`Series.length`) of the metric's influence series on its first
            `STRETCH` rows (`fixed` alone when fewer than two rows can be
            scored).
        """
        if not self.inputs.temporal or self.inputs.groups is not None:
            return None
        series = self.influence(features, target)
        floor = self.fixed(len(target))
        if len(series) < LEAST:
            logger.info("block length %d: too few rows scored", floor)
            return floor
        found = max(floor, Series(values=series, total=len(target)).length())
        logger.info("circular block length %d rows", found)
        return found
