"""Uncertainty of a cross-validated score that respects fold dependence.

Fold scores are not independent observations: every pair of training sets
overlaps heavily. Treating them as independent makes the usual standard error
too small. The Nadeau-Bengio correction inflates the variance by the ratio of
validation to training size, which is the standard remedy for resampled
estimates; for temporal validation the windows are even more dependent, so
the interval is flagged as optimistic.

The winner of a search was picked because its mean score was the best of
several, so its mean flatters it, and the more candidates were tried, the
more it does. `Folds.inflation` estimates that flattery from the fold
scores already at hand, and `Folds.bound` moves the interval by it.

Nadeau and Bengio derived their factor for repeated random subsampling,
whose test sets overlap; disjoint K-fold test folds are far less
correlated, and the factor overstates the variance (the C3 calibration
measured 0.985 coverage at 0.95). When the model can be refit, `Nested` is
the interval for K-fold: nested cross-validation (Bates, Hastie and
Tibshirani 2023, "Cross-validation: what does it estimate and how well does
it do it?", JASA, Section 4.3 and Algorithm 1) estimates the mean squared
error of the cross-validation estimate directly from refits.
"""

from collections.abc import Callable
from collections.abc import Sequence
import dataclasses
import itertools
import logging
import math
from typing import Any

import numpy
from scipy import stats

from scmle.data.splitting.splitters import splitter

logger = logging.getLogger(__name__)

LEVEL = 0.95
MIN_FOLDS = 2
MIN_CANDIDATES = 2
# Nested cross-validation fits its inner models on all folds but two, so it
# needs a third fold to train on.
NESTED_FOLDS = 3
# Each fold needs two rows for the sample variance of its errors.
FOLD_ROWS = 2
# Repetitions of the nested split. The squared standard error is a mean of
# `repeats * folds` terms, each roughly a scaled chi-square on one degree of
# freedom (coefficient of variation sqrt 2), so the standard error's Monte
# Carlo relative error is about sqrt(2 / (repeats * folds)) / 2: 0.045 at
# 50 repeats of 5 folds. Coverage 2 Phi(z s) - 1 is smooth in that scale
# s, so symmetric noise costs only half its curvature, |2 z^3 phi(z)| = 0.88
# at z = 1.96, times its variance: 0.5 * 0.88 * 0.045^2 = 0.001.
REPEATS = 50


TIMED = (
    "; time-ordered windows are more dependent still, so the "
    "interval is optimistic"
)
CAVEATS = {
    **dict.fromkeys(splitter.TIMED, TIMED),
    "group": "; folds are group-disjoint, so entities are independent units",
}


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Folds:
    """Fold scores of a selected candidate and the candidates it beat.

    Attributes:
        scores: Per-fold scores of the selected candidate.
        training: Mean training rows per fold.
        validation: Mean validation rows per fold.
        strategy: Validation strategy name (stratified, random, group,
            temporal, rolling, grouped_temporal); the time-ordered ones
            (`splitter.TIMED`) and `group` add their own remark to the note.
        candidates: Per-fold scores of every finished candidate the winner
            was chosen among, including the winner; empty or a single
            candidate leaves the interval centred on the mean.
        greater: Whether a higher score is better; it sets the direction
            the selection optimism is removed in.
    """

    scores: Sequence[float]
    training: float
    validation: float
    strategy: str
    candidates: Sequence[Sequence[float]] = ()
    greater: bool = True

    def inflation(self) -> float:
        """Estimates how much choosing the best candidate flatters its mean.

        For each fold the candidate with the best mean over the other folds
        is picked, as the search would have picked it without that fold, and
        scored on the fold. The mean of those scores is what choosing a
        winner delivers on rows it did not choose on. The optimism is how
        far the selected candidate's own mean lies above it (below it for a
        loss), and never negative. The pick uses the plain best mean, not
        the run's tie-breaking rules, and the folds are not independent, so
        this is an estimate.

        Returns:
            The optimism in score units; 0 for a single candidate.
        """
        folds = len(self.scores)
        comparable = numpy.asarray(
            [scores for scores in self.candidates if len(scores) == folds],
            dtype=float,
        )
        if len(comparable) < MIN_CANDIDATES:
            return 0.0
        sign = 1.0 if self.greater else -1.0
        comparable = sign * comparable
        honest = [
            comparable[
                numpy.argmax(
                    numpy.delete(comparable, fold, axis=1).mean(axis=1)
                ),
                fold,
            ]
            for fold in range(folds)
        ]
        apparent = sign * float(numpy.mean(self.scores))
        return max(apparent - float(numpy.mean(honest)), 0.0)

    def bound(self) -> dict[str, Any]:
        """Confidence interval for the mean cross-validation score.

        Returns:
            With at least two folds, a mapping with `available` (True),
            `level` (0.95), the `mean`, the `candidates` compared, the
            `selection_optimism` removed, the `naive_standard_error`, the
            `corrected_standard_error`, the t-based `interval` (centred on
            the mean less the optimism) as a two-item list, `folds` and a
            `note` on how far to trust it. With fewer folds, only
            `available` (False) and a `reason`.
        """
        scores = numpy.asarray(self.scores, dtype=float)
        folds = len(scores)
        if folds < MIN_FOLDS:
            logger.info("no score interval: %d fold", folds)
            return {"available": False, "reason": "needs at least two folds"}
        mean = float(scores.mean())
        variance = float(scores.var(ddof=1))
        naive = math.sqrt(variance / folds)
        corrected = math.sqrt(
            (1.0 / folds + self.validation / max(self.training, 1.0)) * variance
        )
        margin = float(stats.t.ppf(0.5 + LEVEL / 2, folds - 1)) * corrected
        optimism = self.inflation()
        centre = mean - optimism if self.greater else mean + optimism
        note = (
            "overlapping training sets make fold scores dependent; the "
            "Nadeau-Bengio corrected error is reported, which overstates the "
            "variance for disjoint K-fold folds (see `Nested`)"
        )
        if optimism > 0:
            note += (
                f"; the winner was chosen among {len(self.candidates)} "
                f"candidates and the interval is moved by {optimism:.4f} for "
                "that, an estimate that assumes the winner is the best mean"
            )
        note += CAVEATS.get(self.strategy, "")
        return {
            "available": True,
            "level": LEVEL,
            "mean": mean,
            "candidates": len(self.candidates),
            "selection_optimism": optimism,
            "naive_standard_error": naive,
            "corrected_standard_error": corrected,
            "interval": [centre - margin, centre + margin],
            "folds": folds,
            "note": note,
        }


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Nested:
    """Nested cross-validation interval for a model's prediction error.

    Bates, Hastie and Tibshirani (2023). Their Algorithm 1: in each
    repetition the rows are split into `folds` folds; for each outer fold
    `k`, an inner cross-validation over the other folds (fits on all folds
    but `k` and `j`, errors on `j`) gives the errors `e_in`, and the fit on
    all folds but `k` gives the errors `e_out` on fold `k`. The mean squared
    error of the cross-validation estimate is the mean of
    `(mean(e_in) - mean(e_out))^2` less the mean of `var(e_out) / |I_k|`.
    The interval is `Err_NCV - bias +- z * SE` (their equation 10), with
    `Err_NCV` the mean of every `e_in` and
    `bias = (1 + (K - 2) / K) (Err_NCV - Err_CV)` (their Appendix C,
    equation 15), which carries the inner fits' smaller training size on
    to all `rows` under an `a + b / n` error curve. Their Section 4.3
    rescales the estimate to `SE = sqrt((K - 1) / K) * sqrt(MSE)` and keeps
    it between the naive standard error `se` and `sqrt(K) * se`; here `se`
    is that of the pooled outer errors. Its target is the error of the
    model fit on all `rows`.

    Attributes:
        folds: Folds `K` of each repetition, at least `NESTED_FOLDS`.
        repeats: Repetitions of the random fold split.
        level: Two-sided confidence level.
    """

    folds: int
    repeats: int = REPEATS
    level: float = LEVEL

    def assign(self, rows: int, rng: numpy.random.Generator) -> numpy.ndarray:
        """A shuffled fold index per row, folds as equal as they come.

        Args:
            rows: Rows to split.
            rng: Source of the shuffle.

        Returns:
            One fold index in `range(folds)` per row.
        """
        found = numpy.arange(rows) % self.folds
        rng.shuffle(found)
        return found

    def losses(
        self,
        fold: numpy.ndarray,
        outer: int,
        errors: Callable[[numpy.ndarray, numpy.ndarray], numpy.ndarray],
    ) -> tuple[numpy.ndarray, numpy.ndarray]:
        """The inner and outer errors of one outer fold.

        Args:
            fold: The fold index of each row in this repetition.
            outer: The outer fold `k`.
            errors: Given training and test row positions, fits the model on
                the training rows and returns one loss per test row.

        Returns:
            The errors `e_in` of the inner cross-validation over the other
            folds (fits on all folds but `k` and `j`, errors on `j`), and
            the errors `e_out` on fold `k` of the fit on all folds but `k`.
        """
        inside = numpy.concatenate(
            [
                numpy.asarray(
                    errors(
                        numpy.flatnonzero((fold != outer) & (fold != j)),
                        numpy.flatnonzero(fold == j),
                    ),
                    dtype=float,
                )
                for j in range(self.folds)
                if j != outer
            ]
        )
        outside = numpy.asarray(
            errors(
                numpy.flatnonzero(fold != outer),
                numpy.flatnonzero(fold == outer),
            ),
            dtype=float,
        )
        return inside, outside

    def interval(
        self,
        rows: int,
        errors: Callable[[numpy.ndarray, numpy.ndarray], numpy.ndarray],
        rng: numpy.random.Generator,
    ) -> dict[str, Any]:
        """The nested cross-validation interval of the prediction error.

        Args:
            rows: Rows of the data.
            errors: Given training and test row positions, fits the model on
                the training rows and returns one loss per test row.
            rng: Source of the fold splits.

        Returns:
            With at least `NESTED_FOLDS` folds of at least `FOLD_ROWS` rows,
            a mapping with `available` (True), `level`, `mean` (the plain
            cross-validation error `Err_CV`), `nested` (`Err_NCV`), `bias`,
            `naive_standard_error`, `standard_error`, `interval` (a
            two-item list), `folds` and `repeats`. Otherwise only
            `available` (False) and a `reason`.
        """
        if self.folds < NESTED_FOLDS:
            return {
                "available": False,
                "reason": f"needs at least {NESTED_FOLDS} folds",
            }
        if rows < self.folds * FOLD_ROWS:
            return {
                "available": False,
                "reason": f"needs at least {FOLD_ROWS} rows a fold",
            }
        gaps: list[float] = []
        spreads: list[float] = []
        inner: list[numpy.ndarray] = []
        outer: list[numpy.ndarray] = []
        naive: list[float] = []
        sizes = itertools.repeat(rows, self.repeats)
        for fold in map(self.assign, sizes, itertools.repeat(rng)):
            held: list[numpy.ndarray] = []
            for k in range(self.folds):
                inside, outside = self.losses(fold, k, errors)
                gaps.append(float((inside.mean() - outside.mean()) ** 2))
                spreads.append(float(outside.var(ddof=1) / outside.size))
                inner.append(inside)
                held.append(outside)
            pooled = numpy.concatenate(held)
            outer.append(pooled)
            naive.append(float(pooled.std(ddof=1) / math.sqrt(pooled.size)))
        squared = float(numpy.mean(gaps) - numpy.mean(spreads))
        nested = float(numpy.concatenate(inner).mean())
        mean = float(numpy.concatenate(outer).mean())
        bias = (1 + (self.folds - 2) / self.folds) * (nested - mean)
        plain = float(numpy.mean(naive))
        error = math.sqrt(max(squared, 0.0) * (self.folds - 1) / self.folds)
        clipped = min(max(error, plain), math.sqrt(self.folds) * plain)
        if clipped != error:
            logger.info(
                "nested CV standard error %.4g kept within [%.4g, %.4g]",
                error,
                plain,
                math.sqrt(self.folds) * plain,
            )
        margin = float(stats.norm.ppf(0.5 + self.level / 2)) * clipped
        centre = nested - bias
        return {
            "available": True,
            "level": self.level,
            "mean": mean,
            "nested": nested,
            "bias": bias,
            "naive_standard_error": plain,
            "standard_error": clipped,
            "interval": [centre - margin, centre + margin],
            "folds": self.folds,
            "repeats": self.repeats,
        }
