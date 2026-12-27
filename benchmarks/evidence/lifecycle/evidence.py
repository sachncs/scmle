"""Per-row losses and the tests every arm decides with.

The arms differ only in how evidence becomes a decision (c15.md, Arms), so
the evidence itself is computed once, here, from the same rows:

* `Losses`: the per-row loss of each registered metric (log loss, Brier
  score and error rate for classification; squared and absolute error for
  regression), and the dummy each metric's baseline is (the class prior,
  the majority class, the mean or the median, fitted on the same rows).
  Log loss and squared error are the primary metrics (c15.md, Arms).
* `Tests.flip`: the one-sided paired sign-flip permutation p-value of the
  mean per-row loss, tool minus dummy, with `holdout_permutations`
  permutations (the comparators' rule, also the p-value gate of scmle
  without e-values).
* `Tests.mixture`: an e-value for the same null, so that every arm tests
  one hypothesis and differs only in how it decides. Under the sign-flip
  null the signs of the per-row differences `d_i` are independent fair
  coins given their sizes, so for every `lambda` fixed given the sizes
  `E[exp(lambda S - lambda^2 V / 2)] <= 1`, with `S = sum d_i` and
  `V = sum d_i^2` (`cosh(x) <= exp(x^2 / 2)`; the self-normalised bound of
  de la Pena). Mixing over a half-normal prior on `lambda` of precision
  `rho` keeps the mean at most 1 and gives the closed form
  `2 sqrt(rho / (V + rho)) exp(S^2 / (2 (V + rho))) Phi(S / sqrt(V + rho))`
  (Howard, Ramdas, McAuliffe and Sekhon's one-sided normal mixture). The
  prior may depend on the sizes, so `rho = c V` with `c` from
  `precision`.
* `Tests.drift`: the drift monitor, a two-sample z test of each numeric
  feature's mean between a monitoring batch and the table, combined by
  Bonferroni (c15.md, `batch_rows`).
* `Tests.ranks`: the analyst's feature ranking, the absolute Spearman
  correlation of each feature with the target.

The losses are not clipped: a clipped log loss or squared error is no
longer a proper score, and a noisy model can then beat the dummy on a
null table (the first development run showed it).
"""

import logging
import math
from typing import Any

import numpy
import pandas
from scipy import stats

logger = logging.getLogger(__name__)

CLASSIFICATION = ("logloss", "brier", "error")
REGRESSION = ("squared", "absolute")
# Probabilities are kept this far from 0 so log loss stays finite; it
# only caps the loss of a confident wrong prediction.
FLOOR = 1e-15
# Rows the sign-flip draws are made in at a time, to bound memory.
CHUNK = 500
# Fewest finite values a sample variance (two) and a rank correlation
# (three, so that two ranks can differ from the third) are computed from.
SPREAD = 2
RANKED = 3


class Losses:
    """Per-row losses of each registered metric, and their dummies."""

    def metrics(self, kind: str) -> tuple[str, ...]:
        """The registered metrics of a task kind, primary first.

        Args:
            kind: `binary`, `multiclass` or `regression`.

        Returns:
            The metric names.
        """
        return REGRESSION if kind == "regression" else CLASSIFICATION

    def dummy(self, metric: str, truth: numpy.ndarray, classes: int) -> Any:
        """The baseline each metric is compared with, fitted on `truth`.

        Args:
            metric: The metric.
            truth: Target values (class codes for classification).
            classes: Number of classes (0 for regression).

        Returns:
            The class prior (a probability row), the majority class's
            prior as a one-hot row, the mean or the median.
        """
        if metric == "squared":
            return float(numpy.mean(truth))
        if metric == "absolute":
            return float(numpy.median(truth))
        counts = numpy.bincount(truth.astype(int), minlength=classes)
        prior = counts / counts.sum()
        if metric == "error":
            return numpy.eye(classes)[int(numpy.argmax(prior))]
        return prior

    def rows(
        self, metric: str, truth: numpy.ndarray, prediction: numpy.ndarray
    ) -> numpy.ndarray:
        """The per-row loss of one metric.

        Args:
            metric: The metric.
            truth: Target values, or class codes.
            prediction: Point predictions, or class probabilities (one
                row per case, one column per class).

        Returns:
            One loss per row.
        """
        if metric == "squared":
            return (truth - prediction) ** 2
        if metric == "absolute":
            return numpy.abs(truth - prediction)
        codes = truth.astype(int)
        picked = prediction[numpy.arange(len(codes)), codes]
        if metric == "logloss":
            return -numpy.log(numpy.clip(picked, FLOOR, 1.0))
        if metric == "brier":
            onehot = numpy.eye(prediction.shape[1])[codes]
            return ((prediction - onehot) ** 2).sum(axis=1)
        return (numpy.argmax(prediction, axis=1) != codes).astype(float)


class Tests:
    """The tests the arms decide with, each a function of given rows."""

    def flip(self, gaps: numpy.ndarray, permutations: int, seed: int) -> float:
        """One-sided paired sign-flip p-value that the mean gap is positive.

        Args:
            gaps: Per-row differences, dummy loss minus tool loss.
            permutations: Random sign flips drawn.
            seed: Seeds the flips.

        Returns:
            `(1 + #{flipped mean >= observed}) / (permutations + 1)`; 1 for
            no rows.
        """
        if gaps.size == 0:
            return 1.0
        observed = float(gaps.mean())
        rng = numpy.random.default_rng(seed)
        exceed = 0
        drawn = 0
        while drawn < permutations:
            size = min(CHUNK, permutations - drawn)
            signs = rng.choice((-1.0, 1.0), size=(size, gaps.size))
            means = signs @ gaps / gaps.size
            exceed += int(numpy.sum(means >= observed - 1e-12))
            drawn += size
        return (1 + exceed) / (permutations + 1)

    def precision(self, folds: int, level: float) -> float:
        """The prior precision of `mixture`, per unit of `V`.

        The mixture is close to the best fixed `lambda` when the prior's
        scale matches the `lambda` at which the evidence just reaches the
        bar of a promotion test under the full arm's alpha-spending,
        `1 / (lifecycle_alpha / promotion_folds)`, the largest bar an arm
        uses. At that bar the best `lambda` is `S / V` with
        `S^2 / (2 V) = ln(folds / level)`, so the prior's variance
        `1 / rho` matches `(S / V)^2` at `rho = V / (2 ln(folds / level))`.

        Args:
            folds: `promotion_folds`.
            level: `lifecycle_alpha`.

        Returns:
            `c` with `rho = c V`; 0.1669 at the registered values (one
            opening of `C`, c15.md, Amendment 3).
        """
        return 1.0 / (2.0 * math.log(folds / level))

    def mixture(self, gaps: numpy.ndarray, precision: float) -> float:
        """An e-value that the tool beats the dummy, valid under sign flips.

        Args:
            gaps: Per-row differences, dummy loss minus tool loss.
            precision: `c` of `rho = c V` (`precision`).

        Returns:
            The one-sided normal-mixture e-value; 1 for no rows or no
            spread.
        """
        values = gaps[numpy.isfinite(gaps)]
        spread = float(numpy.sum(values**2))
        if values.size == 0 or spread <= 0:
            return 1.0
        total = float(numpy.sum(values))
        score = total / math.sqrt(spread * (1.0 + precision))
        logged = (
            math.log(2.0)
            + 0.5 * math.log(precision / (1.0 + precision))
            + score**2 / 2.0
            + float(stats.norm.logcdf(score))
        )
        return math.exp(min(logged, 700.0))

    def bonferroni(self, values: list[float]) -> float:
        """The Bonferroni-adjusted smallest p-value of a family.

        Args:
            values: The family's p-values.

        Returns:
            `min(1, m x min p)`; 1 for an empty family.
        """
        if not values:
            return 1.0
        return min(1.0, len(values) * min(values))

    def drift(self, table: pandas.DataFrame, batch: pandas.DataFrame) -> float:
        """The drift monitor's p-value for one batch.

        Args:
            table: The rows the model was built on.
            batch: The monitoring batch.

        Returns:
            Bonferroni over the numeric columns of the two-sided two-sample
            z test of each column's mean.
        """
        values = []
        for column in batch.columns:
            if column not in table or not pandas.api.types.is_numeric_dtype(
                batch[column]
            ):
                continue
            left = table[column].to_numpy(float)
            right = batch[column].to_numpy(float)
            left = left[numpy.isfinite(left)]
            right = right[numpy.isfinite(right)]
            if left.size < SPREAD or right.size < SPREAD:
                continue
            spread = (
                left.var(ddof=1) / left.size + right.var(ddof=1) / right.size
            )
            if spread <= 0:
                continue
            score = (right.mean() - left.mean()) / math.sqrt(spread)
            values.append(float(2 * stats.norm.sf(abs(score))))
        return self.bonferroni(values)

    def ranks(
        self, features: pandas.DataFrame, codes: numpy.ndarray
    ) -> dict[str, float]:
        """Each feature's absolute Spearman correlation with the target.

        Args:
            features: Numeric features (categories already coded), NaN
                allowed.
            codes: The target, as numbers.

        Returns:
            Feature to `|rho|`, 0 for a constant or empty column.
        """
        target = pandas.Series(codes).rank().to_numpy()
        found: dict[str, float] = {}
        for column in features.columns:
            values = features[column].to_numpy(float)
            keep = numpy.isfinite(values)
            if keep.sum() < RANKED:
                found[str(column)] = 0.0
                continue
            ranked = pandas.Series(values[keep]).rank().to_numpy()
            other = target[keep]
            if ranked.std() == 0 or other.std() == 0:
                found[str(column)] = 0.0
                continue
            found[str(column)] = abs(float(numpy.corrcoef(ranked, other)[0, 1]))
        return found
