"""Circular blocks of an automatic length for the temporal bootstrap.

A series is resampled in circular blocks (Politis and Romano, 1992): each
block starts at a uniformly drawn row and wraps past the last row to the
first, so every row is drawn equally often and the resample statistic is
centred on the full-sample one. Moving blocks that stop at the last row
under-sample both ends of the series.

The block length is at least `fixed` (`sqrt(n)`), lengthened to the
circular-bootstrap optimum of Politis and White (2004, with the correction
of Patton, Politis and White, 2009) estimated on the metric's influence
series (`influence`, jackknife pseudo-values) when that is longer, so a
metric of strongly dependent errors gets the longer blocks it needs
(`choose`).

With blocks of `l` rows out of `n`, the circular-bootstrap variance of a
mean is `sigma^2 / n * (1 - l / n)` for independent rows (`widen`), so the
interval's half-widths are scaled by `sqrt(n / (n - l))`; and since that
variance is estimated from about `b = n / l` independent blocks, they are
scaled again by `t_(b-1) / z` at the interval's level (`student`), as a
cluster-robust interval of `b` clusters uses `t` with `b - 1` degrees of
freedom.

ROC AUC (`rank`, DeLong), RMSE (`square`, the delta method) and the
label metrics (`LABELS`: `apportion`, `harmonize`, `average`, `match`,
`balance`) have closed-form influences, which the bootstrap studentizes
(`bootstrap.studentize`), as do the ranking metrics (`Queries`, a mean of
per-query scores). A zero-width interval at a bound of the metric's
range gets the exact zero-failure bound instead (`edge`).
"""

from collections.abc import Callable
import math

import numpy
import pandas
from scipy import stats

from scmle.contracts import errors
from scmle.contracts import models
from scmle.evaluation import diagnostics
from scmle.evaluation import ranking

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
# The fewest rows of a fixed-length block (`fixed`): the length used where
# no influence series is computed (a caller's draw without a length, such
# as the champion comparison, and a series too short to score). An AR(1)
# of lag-one correlation 0.5 keeps 0.5^5 = 3 percent of its correlation
# past five rows.
SHORTEST = 5
# The values each metric can take, by name. A widened (`expand`) or
# studentized (`bootstrap.Uncertainty.bound`) interval is clipped to it, so
# a near-perfect score cannot get a bound past its ceiling (an accuracy
# above 1) or an error a bound below 0. These are definitions, not
# estimates: proportions, AUCs, F scores, ranking gains and the integrated
# Brier score (a time-averaged Brier score) lie in [0, 1]; losses and
# absolute errors in [0, inf); SMAPE (`forecast.smape`, a fraction) in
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


def cutoff(correlations: numpy.ndarray, rows: int) -> int:
    """The last significant lag `m` of an autocorrelation sequence.

    Args:
        correlations: Sample autocorrelations at lags 0, 1, ...
        rows: Length of the series.

    Returns:
        The smallest `m` after which `RUN` (or `sqrt(log10(n))`) consecutive
        autocorrelations lie within `CRITICAL * sqrt(log10(n) / n)`; the
        last lag searched when none does.
    """
    bound = CRITICAL * math.sqrt(math.log10(rows) / rows)
    run = max(RUN, math.ceil(math.sqrt(math.log10(rows))))
    small = numpy.abs(correlations[1:]) < bound
    for lag in range(len(small) - run + 1):
        if small[lag : lag + run].all():
            return lag
    return len(small)


def length(values: numpy.ndarray, total: int | None = None) -> int:
    """The Politis-White circular block length of a series.

    `b = (2 G^2 / D)^(1/3) n^(1/3)` with `G = sum lambda(k / M) |k| R(k)`,
    `D = 4/3 (sum lambda(k / M) R(k))^2` over `|k| <= M = 2 m`, `R` the
    sample autocovariance and `m` its last significant lag (`cutoff`).

    Args:
        values: The series, in time order.
        total: Rows of the whole series `n` when `values` is a stretch of
            it (the autocovariances come from the stretch, the optimum
            scales with the whole); None for `len(values)`.

    Returns:
        The length rounded to whole rows, at least 1 and at most
        `min(CAP sqrt(n), n / SHARE)`; 1 for a constant series.

    Raises:
        errors.InputError: For fewer than `LEAST` values.
    """
    rows = len(values)
    if rows < LEAST:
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
    span = max(2 * cutoff(covariances / covariances[0], rows), 1)
    span = min(span, lags)
    steps = numpy.arange(span + 1)
    weights = window(steps, span) * covariances[: span + 1]
    spread = weights[0] + 2 * weights[1:].sum()
    slope = 2 * (steps * weights).sum()
    if spread <= 0:
        return 1
    whole = rows if total is None else total
    best = (1.5 * (slope / spread) ** 2) ** (1 / 3) * whole ** (1 / 3)
    return int(min(max(round(best), 1), CAP * math.sqrt(whole), whole / SHARE))


def influence(
    score: Callable[[numpy.ndarray], float | None], rows: int
) -> numpy.ndarray:
    """Jackknife pseudo-values of a metric on its first `STRETCH` rows.

    The pseudo-value `s * T - (s - 1) * T_(-i)` of row `i` on a stretch of
    `s` rows is its empirical influence on the metric (exactly the row's
    own value for a mean), so its autocorrelation is the dependence the
    bootstrap must preserve.

    Args:
        score: The metric of the rows at the given positions, or None when
            those rows cannot be scored.
        rows: Number of rows in time order.

    Returns:
        One pseudo-value per row of the stretch; a row whose deletion
        could not be scored gets the mean of the others (no influence on
        the correlogram). Empty when the stretch itself cannot be scored.
    """
    stretch = min(rows, STRETCH)
    positions = numpy.arange(stretch)
    whole = score(positions)
    if whole is None:
        return numpy.empty(0)
    found = numpy.full(stretch, numpy.nan)
    for row in range(stretch):
        left = score(numpy.delete(positions, row))
        if left is not None:
            found[row] = stretch * whole - (stretch - 1) * left
    kept = numpy.isfinite(found)
    if not kept.any():
        return numpy.empty(0)
    found[~kept] = found[kept].mean()
    return found


def fixed(rows: int) -> int:
    """The block length used without an influence series.

    Args:
        rows: Length of the series.

    Returns:
        `max(SHORTEST, int(sqrt(rows)))`, the rule of the moving blocks
        this module replaced.
    """
    return max(SHORTEST, int(math.sqrt(rows)))


def circle(
    rows: int, block: int, rng: numpy.random.Generator
) -> tuple[numpy.ndarray, numpy.ndarray]:
    """One circular block resample of a series.

    Args:
        rows: Length of the series.
        block: Rows per block.
        rng: Source of randomness.

    Returns:
        `rows` positions: `ceil(rows / block)` blocks, each starting at a
        uniform row and wrapping from the last row to the first, the last
        block truncated; and the block (independent unit) of each position.
    """
    count = -(-rows // block)
    starts = rng.integers(0, rows, count)
    positions = (starts[:, None] + numpy.arange(block)) % rows
    units = numpy.repeat(numpy.arange(count), block)
    return positions.ravel()[:rows], units[:rows]


def widen(rows: int, block: int) -> float:
    """The factor that undoes the block shrinkage of the variance.

    For independent rows of variance `sigma^2`, a block mean `B` and the
    full mean `X` have `Var(B - X) = sigma^2 (1 / l - 1 / n)`, and the
    circular-bootstrap mean averages `n / l` such block means, so its
    variance is `sigma^2 / n * (1 - l / n)`.

    Args:
        rows: Length of the series `n`.
        block: Rows per block `l`, below `rows`.

    Returns:
        `sqrt(n / (n - l))`, the scale of the interval's half-widths.
    """
    return math.sqrt(rows / (rows - block))


def student(count: int, level: float) -> float:
    """The small-sample factor of a variance from `count` blocks.

    Args:
        count: Independent blocks per resample, `b`.
        level: Two-sided confidence, in percent.

    Returns:
        `t_(b-1) / z` at the upper `(100 + level) / 200` quantile; 1 for
        fewer than `LEAST` blocks (no degrees of freedom to count).
    """
    if count < LEAST:
        return 1.0
    upper = (100 + level) / 200
    return float(stats.t.ppf(upper, count - 1) / stats.norm.ppf(upper))


def expand(
    interval: list[float],
    estimate: float,
    rows: int,
    block: int | None,
    level: float,
    name: str,
) -> list[float]:
    """Scales an interval's half-widths by `widen` and `student`.

    Args:
        interval: The bootstrap interval, low then high.
        estimate: The full-sample metric it surrounds.
        rows: Length of the series.
        block: Rows per block; None for a bootstrap of rows or groups,
            which is left as it is.
        level: Two-sided confidence of the interval, in percent.
        name: Metric name, whose `RANGES` entry bounds the result.

    Returns:
        `estimate - w (estimate - low)` and `estimate + w (high -
        estimate)` with `w = widen(rows, block) * student(ceil(rows /
        block), level)`, clipped to the metric's `RANGES` (unclipped for
        a metric not listed); `interval` itself when `block` is None or
        not below `rows`.
    """
    if block is None or block >= rows:
        return interval
    scale = widen(rows, block) * student(-(-rows // block), level)
    low, high = interval
    floor, ceiling = RANGES.get(name, (-numpy.inf, numpy.inf))
    return [
        float(max(estimate - scale * (estimate - low), floor)),
        float(min(estimate + scale * (high - estimate), ceiling)),
    ]


def rank(
    values: numpy.ndarray, truth: numpy.ndarray
) -> tuple[float, numpy.ndarray] | None:
    """ROC AUC and each row's share of its sampling error (DeLong).

    Args:
        values: Scores of the positive class.
        truth: Whether each row is positive.

    Returns:
        The area (ties count one half) and each row's influence: for a
        positive row, its placement among the negatives minus the area,
        over the number of positives; likewise for a negative row. None
        when a class is absent.
    """
    positives, negatives = values[truth], values[~truth]
    if not len(positives) or not len(negatives):
        return None
    ordered = numpy.sort(negatives)
    wins = (
        numpy.searchsorted(ordered, positives, "left")
        + numpy.searchsorted(ordered, positives, "right")
    ) / (2 * len(negatives))
    ordered = numpy.sort(positives)
    losses = 1 - (
        numpy.searchsorted(ordered, negatives, "left")
        + numpy.searchsorted(ordered, negatives, "right")
    ) / (2 * len(positives))
    area = float(wins.mean())
    effects = numpy.empty(len(values))
    effects[truth] = (wins - area) / len(positives)
    effects[~truth] = (losses - area) / len(negatives)
    return area, effects


def square(
    values: numpy.ndarray, truth: numpy.ndarray
) -> tuple[float, numpy.ndarray] | None:
    """RMSE and each row's share of its sampling error (delta method).

    Args:
        values: Predictions.
        truth: Observed values.

    Returns:
        The RMSE and each row's influence, `(e^2 - MSE) / (2 n RMSE)`; None
        when the RMSE is zero (no spread to studentize by).
    """
    squares = (truth - values) ** 2
    mean = float(squares.mean())
    if mean <= 0:
        return None
    error = numpy.sqrt(mean)
    return float(error), (squares - mean) / (2 * len(values) * error)


# The label metrics the bootstrap studentizes (`bootstrap.LINEAR`), by
# their influence functions below. They read only each row's cached label,
# so given the predictions a resample's metric is a smooth function of the
# resample's means: accuracy a mean (`match`), F1 a ratio of means
# (`harmonize`), macro F1 and balanced accuracy means of ratios (`average`,
# `balance`). The threshold is the model's, fixed before the bootstrap and
# not re-chosen per resample, so it adds no non-smoothness. For a smooth
# function of means the bootstrap-t interval with a delta-method standard
# error is second-order accurate (coverage error O(1/n)) and the percentile
# interval only first-order (O(1/sqrt(n))), Hall (1988); the percentile's
# miss on binary_rows f1_macro (376 of 400) was of that order. Measured
# with benchmarks/evidence/calibration (trials 0..399, percentile ->
# studentized): binary_rows f1_macro 376 -> 383, f1 387 -> 387, accuracy
# 386 -> 388, balanced_accuracy 378 -> 381; multiclass_rows f1_macro 374 ->
# 378, accuracy 376 -> 378, balanced_accuracy 378 -> 378; the groups
# worlds 372..389 -> 377..389. At the 1,786 planned trials, studentized:
# 1,686..1,713 (0.944..0.959), each nominal.
LABELS = ("f1", "f1_macro", "accuracy", "balanced_accuracy")


def apportion(
    numerators: numpy.ndarray, denominators: numpy.ndarray
) -> tuple[float, numpy.ndarray] | None:
    """A ratio of sums and each row's share of its sampling error.

    For `R = sum x / sum y` the delta method gives row `i` the influence
    `(x_i - R y_i) / sum y`, whose clustered sum of squares is the
    variance of `R` (`bootstrap.studentize`).

    Args:
        numerators: Each row's `x`.
        denominators: Each row's `y`.

    Returns:
        The ratio and each row's influence; None when `sum y` is zero.
    """
    total = float(denominators.sum())
    if total <= 0:
        return None
    value = float(numerators.sum()) / total
    return value, (numerators - value * denominators) / total


def harmonize(
    predicted: numpy.ndarray, truth: numpy.ndarray
) -> tuple[float, numpy.ndarray] | None:
    """F1 of positive flags and each row's influence.

    F1 is `2 TP / (2 TP + FP + FN)`, the ratio of `2 [predicted and true]`
    to `[predicted] + [true]` summed over rows (`apportion`).

    Args:
        predicted: Whether each row is predicted positive.
        truth: Whether each row is positive.

    Returns:
        F1 and each row's influence; None when no row is predicted or
        truly positive (scikit-learn's zero-division case).
    """
    flags = numpy.asarray(predicted, bool)
    actual = numpy.asarray(truth, bool)
    return apportion(
        2.0 * (flags & actual), flags.astype(float) + actual.astype(float)
    )


def mean(
    found: list[tuple[float, numpy.ndarray] | None],
) -> tuple[float, numpy.ndarray] | None:
    """The unweighted mean of per-class metrics and of their influences.

    Args:
        found: Each class's metric and influences.

    Returns:
        Their means; None when any class is None or there is none.
    """
    if not found or any(part is None for part in found):
        return None
    kept = [part for part in found if part is not None]
    return (
        float(numpy.mean([part[0] for part in kept])),
        numpy.mean([part[1] for part in kept], axis=0),
    )


def average(
    predicted: numpy.ndarray, truth: numpy.ndarray
) -> tuple[float, numpy.ndarray] | None:
    """Macro F1 and each row's influence.

    Args:
        predicted: Predicted labels.
        truth: True labels.

    Returns:
        The mean over the labels predicted or present (scikit-learn's
        labels) of each label's F1 (`harmonize`), and the mean of their
        influences.
    """
    return mean(
        [
            harmonize(predicted == label, truth == label)
            for label in numpy.union1d(predicted, truth)
        ]
    )


def match(
    predicted: numpy.ndarray, truth: numpy.ndarray
) -> tuple[float, numpy.ndarray] | None:
    """Accuracy and each row's influence, `(correct_i - accuracy) / n`.

    Args:
        predicted: Predicted labels.
        truth: True labels.

    Returns:
        The share of correct rows and each row's influence; None for no
        rows.
    """
    correct = (numpy.asarray(predicted) == numpy.asarray(truth)).astype(float)
    return apportion(correct, numpy.ones(len(correct)))


def balance(
    predicted: numpy.ndarray, truth: numpy.ndarray
) -> tuple[float, numpy.ndarray] | None:
    """Balanced accuracy and each row's influence.

    Args:
        predicted: Predicted labels.
        truth: True labels.

    Returns:
        The mean over the labels present in `truth` (scikit-learn's) of
        each label's recall, a ratio of the correct rows of the label to
        its rows (`apportion`), and the mean of their influences.
    """
    correct = numpy.asarray(predicted) == numpy.asarray(truth)
    return mean(
        [
            apportion(
                (correct & (truth == label)).astype(float),
                (truth == label).astype(float),
            )
            for label in numpy.unique(truth)
        ]
    )


class Precision:
    """Average precision (PR AUC) and each row's influence.

    scikit-learn's average precision is `AP = (1 / P) sum_i y_i r_i` over
    the `P` positive rows, with `r_i = A_i / B_i` the precision at row
    `i`'s score: `A_i` positives and `B_i` rows scored at least `s_i`
    (ties included, as its thresholds group them). Weighting the rows by
    `w` and differentiating at `w = 1` (the infinitesimal jackknife,
    Efron 1982, ch. 6) gives row `k` the influence

        `[y_k (r_k - AP) + sum_(i: s_i <= s_k) y_i (y_k - r_i) / B_i] / P`,

    the first term its own precision and its weight in `P`, the sum its
    weight in the precision of every positive it is ranked at or above.
    The influences sum to zero, and their clustered sum of squares is the
    delta-method variance of AP (`bootstrap.studentize`).

    The percentile interval of AP on 60 groups covered 0.918 in the C3
    `binary_groups` world: AP is biased at small `n` and its spread moves
    with the estimate (the delta-method error correlated -0.77 with the
    estimate over 1,500 draws), which the bootstrap-t pivot divides out.
    Measured on that world after the change: 938 of 1,000 trials of the
    harness's `measure` (2,000 resamples, a model refitted per trial),
    943 of 1,000 at 1,000 resamples against one fixed model, and 0.945
    and 0.948 over two runs of 1,500 trials at 1,000 resamples (against
    0.933 and 0.929 for the percentile interval, and 0.929 for BCa with a
    grouped-jackknife acceleration, on the same draws). Rows
    (`binary_rows`): 946 of 1,000.
    """

    @staticmethod
    def average(
        values: numpy.ndarray, truth: numpy.ndarray
    ) -> tuple[float, numpy.ndarray] | None:
        """Average precision and each row's influence.

        Args:
            values: Scores of the positive class.
            truth: Whether each row is positive.

        Returns:
            Average precision, as `sklearn.metrics.average_precision_score`,
            and each row's influence; None when no row is positive.
        """
        scores = numpy.asarray(values, dtype=float)
        flags = numpy.asarray(truth, dtype=bool).astype(float)
        positives = flags.sum()
        if positives <= 0:
            return None
        order = numpy.argsort(scores, kind="stable")
        ordered = scores[order]
        below = numpy.searchsorted(ordered, scores, "left")
        through = numpy.searchsorted(ordered, scores, "right")
        lower = numpy.concatenate([[0.0], numpy.cumsum(flags[order])])
        reached = len(scores) - below
        found = positives - lower[below]
        precision = found / reached
        value = float((flags * precision).sum() / positives)
        shares = numpy.concatenate(
            [[0.0], numpy.cumsum((flags / reached)[order])]
        )
        weighted = numpy.concatenate(
            [[0.0], numpy.cumsum((flags * precision / reached)[order])]
        )
        effects = (
            flags * (precision - value)
            + flags * shares[through]
            - weighted[through]
        ) / positives
        return value, effects


class Queries:
    """A ranking metric as the mean of its queries' scores (bootstrap-t).

    NDCG, MAP, MRR and precision and recall at 10 (`ranking.FUNCTIONS`)
    are each the unweighted mean of one score per scorable query, and a
    query's score depends only on its own documents. Given the cached
    predictions, a bootstrap that draws whole queries (each drawn copy its
    own query, `separate`) therefore draws whole per-query scores, and the
    resample metric is the mean of the `K` drawn scores. Its influence is
    closed-form: query `q` moves the mean by `(score_q - mean) / K`, whose
    clustered sum of squares is the variance of the mean
    (`bootstrap.studentize`).

    Each row carries its query's score and the weight `1 / n_q` of its
    query's `n_q` rows (0 for a query that cannot be scored), so a drawn
    copy of a query adds weight 1, and the metric is the ratio of sums
    `sum w s / sum w` (`apportion`), whose row influences
    `w (s - mean) / K` sum to `(score_q - mean) / K` per query.

    The percentile interval of this mean of `K = 15` queries (the C3
    ranking world) has the spread `sqrt((K - 1) / K)` of the standard
    error read against `z` rather than `t_(K-1)`, so it covers about
    `P(|t_14| < 1.96 sqrt(14 / 15)) = 0.921` (recorded 0.908 to 0.917);
    the bootstrap-t interval reads its quantiles off the resampled pivots,
    which carry the `t`-like tails of a standard error estimated from `K`
    units. Measured on that world (800 trials each, 2,000 resamples):
    NDCG 0.949, MAP 0.950, precision at 10 0.958, recall at 10 0.945.
    """

    names = frozenset(ranking.FUNCTIONS)

    @staticmethod
    def spread(
        name: str,
        relevance: numpy.ndarray,
        predictions: numpy.ndarray,
        queries: numpy.ndarray,
    ) -> tuple[numpy.ndarray, numpy.ndarray]:
        """Each row's query score and weight.

        Args:
            name: A key of `ranking.FUNCTIONS`.
            relevance: Relevance grade of each row.
            predictions: Predicted score of each row.
            queries: Query label of each row.

        Returns:
            The score of each row's query (0 where the query cannot be
            scored) and the row's weight, `1 / n_q` for a scorable query
            of `n_q` rows and 0 otherwise.
        """
        function = ranking.FUNCTIONS[name]
        grades = numpy.asarray(relevance, dtype=float)
        values = numpy.asarray(predictions, dtype=float)
        scores = numpy.zeros(len(grades))
        weights = numpy.zeros(len(grades))
        for rows in ranking.group(queries):
            found = function(grades[rows], values[rows], numpy.zeros(len(rows)))
            if numpy.isfinite(found):
                scores[rows] = found
                weights[rows] = 1.0 / len(rows)
        return scores, weights

    @staticmethod
    def pool(
        scores: numpy.ndarray, weights: numpy.ndarray
    ) -> tuple[float, numpy.ndarray] | None:
        """The mean of the drawn query scores and each row's influence.

        Args:
            scores: Each row's query score (`spread`).
            weights: Each row's weight (`spread`).

        Returns:
            `sum w s / sum w` and each row's influence (`apportion`); None
            when no scorable query was drawn.
        """
        return apportion(scores * weights, weights)

    @classmethod
    def gather(
        cls,
        inputs: diagnostics.Input,
        predictions: pandas.Series | pandas.DataFrame,
        target: pandas.Series,
        groups: pandas.Series | None,
    ) -> tuple[numpy.ndarray, numpy.ndarray] | None:
        """The query scores and row weights of the evaluation rows.

        Args:
            inputs: The evaluation data, with the metric and the query
                column.
            predictions: The cached predictions of the evaluation rows.
            target: Their relevance grades, indexed from zero.
            groups: The evaluation groups, indexed from zero, if any.

        Returns:
            `spread` of the rows when groups are resampled and every query
            lies within one group (`nested`), so whole queries are drawn;
            None otherwise (a bootstrap of rows splits queries, and the
            resample metric is then not a mean of fixed query scores).
        """
        column = getattr(inputs.estimator, "query_column", None)
        if (
            groups is None
            or column is None
            or column not in inputs.features.columns
            or predictions.ndim > 1
        ):
            return None
        queries = inputs.features[column].to_numpy()
        if not cls.nested(queries, groups.to_numpy()):
            return None
        return cls.spread(
            inputs.metric.name,
            target.to_numpy(float),
            predictions.to_numpy(float),
            queries,
        )

    @staticmethod
    def nested(queries: numpy.ndarray, groups: numpy.ndarray) -> bool:
        """Whether every query lies within one group.

        Only then does a bootstrap of groups draw whole queries, so that
        the per-query scores are fixed and `pool` is the resample metric.

        Args:
            queries: Query label of each row.
            groups: Group label of each row.

        Returns:
            True when no query spans two groups.
        """
        frame = pandas.DataFrame(
            {
                "query": pandas.Series(numpy.asarray(queries)).astype(str),
                "group": numpy.asarray(groups),
            }
        )
        return not frame.drop_duplicates().duplicated("query").any()


def edge(
    interval: list[float],
    estimate: float,
    units: tuple[int, int | None],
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
    ratio) the same share bounds the units that could move it, so the
    width is a heuristic there, not exact.

    Args:
        interval: The bootstrap interval, low then high.
        estimate: The full-sample metric.
        units: Groups (else rows), and the rows per block of a series
            (None otherwise); `K` is the groups or rows, or for a series
            the blocks, `ceil(rows / block)`.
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
    count = units[0] if units[1] is None else -(-units[0] // units[1])
    tail = (100 - level) / 200
    width = (1 - tail ** (1 / max(count, 1))) * (ceiling - floor)
    if estimate == ceiling:
        return [float(ceiling - width), float(ceiling)]
    return [float(floor), float(floor + width)]


def separate(
    frame: pandas.DataFrame, column: str | None, units: numpy.ndarray
) -> pandas.DataFrame:
    """Gives each drawn copy of a query its own query label.

    A group bootstrap may draw a query twice; under its own label the two
    copies would merge into one query of twice the documents, which a
    ranking metric scores as another query altogether. Each pair of
    independent unit and query becomes its own label.

    Args:
        frame: The resampled rows.
        column: The query column, or None when the model has none.
        units: The independent unit of each row (`draw`).

    Returns:
        `frame` itself without a query column; else a copy whose query
        column numbers the distinct (unit, query) pairs.
    """
    if column is None:
        return frame
    pairs = pandas.MultiIndex.from_arrays([units, frame[column].to_numpy()])
    return frame.assign(**{column: pandas.factorize(pairs)[0]})


def attempt(
    inputs: diagnostics.Input,
    replay: models.Estimator,
    frame: pandas.DataFrame,
    target: pandas.Series,
) -> float | None:
    """The metric of some rows, or None when it cannot score them.

    Args:
        inputs: The evaluation data, with its metric and positive class.
        replay: The cached predictions.
        frame: The rows' features.
        target: Their labels.

    Returns:
        The score; None when the metric raises a `ValueError` (such as for
        rows missing a class), which the callers count or neutralize.
    """
    try:
        return float(
            inputs.metric.score(replay, frame, target, inputs.positive)
        )
    except ValueError:  # handled: the caller counts or neutralizes it
        return None


def choose(
    inputs: diagnostics.Input,
    replay: models.Estimator,
    features: pandas.DataFrame,
    target: pandas.Series,
) -> int | None:
    """The circular block length of a temporal bootstrap.

    Args:
        inputs: The evaluation data.
        replay: The cached predictions.
        features: The evaluation features, indexed from zero.
        target: The evaluation target, in time order.

    Returns:
        None for data that is not temporal or is grouped; else the
        larger of `fixed` and the Politis-White length (`length`) of the
        metric's influence series on its first `STRETCH` rows (`fixed`
        alone when fewer than two rows can be scored).

    The Politis-White length minimizes the error of the variance estimate,
    trading the O(1/l) truncation bias for less noise. Alone it was
    measured too short for coverage on the C3 AR(1) regression world
    (median 4 rows; 917 of 1,000 rmse intervals covered against 934 with
    the floor), where the squared errors are correlated 0.25 at lag one.
    The floor `fixed` keeps the earlier length; Politis-White lengthens it
    under strong dependence, and `widen` and `student` remove the
    variance cost of the longer block.
    """
    if not inputs.temporal or inputs.groups is not None:
        return None
    series = influence(
        lambda rows: attempt(
            inputs, replay, features.iloc[rows], target.iloc[rows]
        ),
        len(target),
    )
    if len(series) < LEAST:
        return fixed(len(target))
    return max(fixed(len(target)), length(series, len(target)))
