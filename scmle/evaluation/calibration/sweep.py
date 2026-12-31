"""Calibration error tests with a debiased estimator and a consistency p.

A classifier is calibrated when, among the rows it gives probability `p`,
a share `p` turn out positive (binary) or correct (top label). The tests
here measure the departure on held-out evaluation rows and decide it the
way plan/research/ml_testing.md section 2.10 asks:

* `Sweep` (J1): ECE_sweep, the expected calibration error at the largest
  equal-mass bin count whose bin accuracies stay monotone (Roelofs et al.
  [178]), with the debiased ECE squared of Kumar et al. beside it, a
  bootstrap interval and a consistency-resampling p-value (labels redrawn
  as Bernoulli(p), so the null is "these probabilities are calibrated").
* `Classwise` (J2): the mean ECE_sweep over the classes of a multiclass
  model, with the adaptive (ACE) and thresholded (TACE) top-label and
  classwise errors of Nixon et al. [179] reported beside it.
* `Bands` (J4): equal-mass reliability bins against consistency bands;
  the count of bins outside them is held to its binomial bound.
* `Decomposition` (J6): the CORP decomposition of the Brier score into
  miscalibration, discrimination and uncertainty with isotonic
  recalibration (Dimitriadis et al.; ml_testing.md [186]).
* `Kernel` (J3): the unbiased squared kernel calibration error of
  Widmann et al. [182] with a consistency-resampling p-value.

Every threshold is a named class variable with its derivation in the
class docstring. A probability gate fails only when the consistency test
rejects at `alpha` and the interval clears the practical floor, so a large
sample alone cannot fail a negligible miscalibration and a small one
cannot fail on noise.
"""

from collections.abc import Callable
from collections.abc import Mapping
import dataclasses
import logging
import math
from typing import Any
from typing import ClassVar
from typing import Self

import numpy
from scipy import spatial
from scipy import stats
from sklearn import isotonic

from scmle.contracts import tasks
from scmle.evaluation import diagnostics
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Confidence:
    """Predicted probabilities and outcomes, sorted by probability.

    Attributes:
        confidence: The probability of each row, ascending.
        correct: 1.0 where the row turned out positive (or its top label
            correct), aligned with `confidence`.
        least: Fewest rows per bin the sweep goes down to, 10. Derivation:
            a bin rate's standard deviation is then at most
            sqrt(0.25 / 10) = 0.16, beyond which monotonicity is noise;
            it also caps the sweep's cost at rows / 10 bin counts.
    """

    confidence: numpy.ndarray
    correct: numpy.ndarray
    least: ClassVar[int] = 10

    @classmethod
    def build(cls, confidence: Any, correct: Any) -> Self:
        """Sorts probabilities and outcomes by probability.

        Args:
            confidence: The probability of each row.
            correct: Whether each row turned out positive (or correct).

        Returns:
            The sorted record.
        """
        values = numpy.asarray(confidence, dtype=float)
        order = numpy.argsort(values, kind="stable")
        hits = numpy.asarray(correct, dtype=float)
        return cls(confidence=values[order], correct=hits[order])

    @classmethod
    def read(cls, inputs: diagnostics.Input) -> Self:
        """The top-label record of a classifier ([18]).

        Args:
            inputs: A classifier with `predict_proba` and `classes_`.

        Returns:
            The largest probability of each row and whether its class is
            the true one.
        """
        matrix = numpy.asarray(inputs.estimator.predict_proba(inputs.features))
        classes = numpy.asarray(inputs.estimator.classes_)
        top = matrix.argmax(axis=1)
        return cls.build(matrix.max(axis=1), classes[top] == inputs.target)

    @classmethod
    def positive(cls, inputs: diagnostics.Input) -> Self:
        """The positive-class record of a binary classifier.

        Args:
            inputs: A binary classifier with `predict_proba` and
                `classes_`.

        Returns:
            The probability of the second class and whether each row is
            of it.
        """
        matrix = numpy.asarray(inputs.estimator.predict_proba(inputs.features))
        classes = numpy.asarray(inputs.estimator.classes_)
        return cls.build(matrix[:, 1], inputs.target == classes[1])

    def pick(self, positions: numpy.ndarray) -> "Confidence":
        """The record of a resample.

        Args:
            positions: Row positions (with repeats) into the sorted rows.

        Returns:
            The resampled rows, sorted again.
        """
        return Confidence.build(
            self.confidence[positions], self.correct[positions]
        )

    def draw(self, rng: numpy.random.Generator) -> "Confidence":
        """Outcomes redrawn as Bernoulli(probability): the calibrated null.

        Args:
            rng: Source of randomness.

        Returns:
            The same probabilities with simulated outcomes (still sorted).
        """
        simulated = rng.random(len(self.confidence)) < self.confidence
        return Confidence(
            confidence=self.confidence, correct=simulated.astype(float)
        )

    def binned(
        self, bins: int
    ) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]:
        """Equal-mass bins of the sorted rows.

        Args:
            bins: Number of bins (capped at the row count).

        Returns:
            The rows, mean probability and mean outcome of each bin.
        """
        rows = len(self.confidence)
        count = max(1, min(bins, rows))
        starts = numpy.unique(
            numpy.linspace(0, rows, count + 1).round().astype(int)[:-1]
        )
        sizes = numpy.diff(numpy.r_[starts, rows])
        means = numpy.add.reduceat(self.confidence, starts) / sizes
        rates = numpy.add.reduceat(self.correct, starts) / sizes
        return sizes, means, rates

    def error(self, bins: int) -> float:
        """The expected calibration error with equal-mass bins.

        Args:
            bins: Number of bins.

        Returns:
            The row-weighted mean absolute gap between bin probability and
            bin outcome rate.
        """
        sizes, means, rates = self.binned(bins)
        return float(numpy.sum(sizes * numpy.abs(rates - means)) / sizes.sum())

    def debiased(self, bins: int) -> float:
        """The debiased squared calibration error of Kumar et al.

        Each bin's squared gap loses the variance of its outcome rate,
        `rate (1 - rate) / (size - 1)`, the part noise alone contributes.

        Args:
            bins: Number of bins.

        Returns:
            The row-weighted debiased squared error (may be negative).
        """
        sizes, means, rates = self.binned(bins)
        spread = rates * (1.0 - rates) / numpy.maximum(sizes - 1, 1)
        terms = (rates - means) ** 2 - spread
        return float(numpy.sum(sizes * terms) / sizes.sum())

    def sweep(self) -> tuple[int, float]:
        """ECE_sweep: the largest monotone equal-mass bin count and its ECE.

        Bins are added one at a time while the bin outcome rates stay
        non-decreasing in probability (Roelofs et al. [178]).

        Returns:
            The bin count and the calibration error at it.
        """
        best = 1
        for bins in range(2, len(self.confidence) // self.least + 1):
            rates = self.binned(bins)[2]
            if numpy.any(numpy.diff(rates) < 0):
                break
            best = bins
        return best, self.error(best)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Classes:
    """The probability matrix of a multiclass model and its one-hot truth.

    Attributes:
        matrix: Probabilities, one column per class.
        truth: One-hot true classes, aligned with `matrix`.
    """

    matrix: numpy.ndarray
    truth: numpy.ndarray

    @classmethod
    def read(cls, inputs: diagnostics.Input) -> Self:
        """Reads the model's probabilities and the one-hot labels.

        Args:
            inputs: A classifier with `predict_proba` and `classes_`.

        Returns:
            The record.
        """
        matrix = numpy.asarray(inputs.estimator.predict_proba(inputs.features))
        classes = numpy.asarray(inputs.estimator.classes_)
        truth = numpy.asarray(inputs.target)[:, None] == classes[None, :]
        return cls(matrix=matrix, truth=truth.astype(float))

    def pick(self, positions: numpy.ndarray) -> "Classes":
        """The record of a resample.

        Args:
            positions: Row positions, with repeats.

        Returns:
            The resampled rows.
        """
        return Classes(
            matrix=self.matrix[positions], truth=self.truth[positions]
        )

    def draw(self, rng: numpy.random.Generator) -> "Classes":
        """True classes redrawn from the predicted probabilities.

        Args:
            rng: Source of randomness.

        Returns:
            The same probabilities with simulated one-hot classes.
        """
        cumulative = numpy.cumsum(self.matrix, axis=1)
        uniform = rng.random((len(self.matrix), 1)) * cumulative[:, -1:]
        chosen = (uniform < cumulative).argmax(axis=1)
        truth = numpy.zeros_like(self.matrix)
        truth[numpy.arange(len(chosen)), chosen] = 1.0
        return Classes(matrix=self.matrix, truth=truth)

    def column(self, index: int, floor: float = 0.0) -> Confidence:
        """One class's probabilities and outcomes.

        Args:
            index: The class column.
            floor: Probabilities at or below it are left out (TACE).

        Returns:
            The class's record.
        """
        kept = self.matrix[:, index] > floor
        return Confidence.build(
            self.matrix[kept, index], self.truth[kept, index]
        )

    def classwise(self) -> float:
        """Mean ECE_sweep over the classes.

        Returns:
            The classwise calibration error.
        """
        return float(
            numpy.mean(
                [self.column(k).sweep()[1] for k in range(self.matrix.shape[1])]
            )
        )

    def thresholded(self, bins: int, floor: float) -> float:
        """TACE: classwise equal-mass error over probabilities above `floor`.

        Args:
            bins: Bins per class.
            floor: Probabilities at or below it are left out.

        Returns:
            The mean over classes with any probability above `floor`.
        """
        errors = [
            record.error(bins)
            for record in (
                self.column(k, floor) for k in range(self.matrix.shape[1])
            )
            if len(record.confidence)
        ]
        return float(numpy.mean(errors)) if errors else math.nan

    def top(self) -> Confidence:
        """The top-label record.

        Returns:
            The largest probability of each row and whether it is correct.
        """
        top = self.matrix.argmax(axis=1)
        rows = numpy.arange(len(top))
        return Confidence.build(self.matrix.max(axis=1), self.truth[rows, top])


class Consistency(probe.Probabilistic):
    """A calibration probe decided by a consistency test and a floor.

    The consistency p-value redraws the outcomes from the model's own
    probabilities `draws` times and counts how often the simulated error
    reaches the observed one (Bröcker and Smith's consistency resampling,
    as used by [178]). The verdict fails only when that p is below `alpha`
    and the bootstrap interval clears the practical floor. Both read the
    calibration gate's `assurance.gates.ece` and `alpha` (`variables`).

    Attributes:
        alpha: Size of the consistency test, 0.05 (ml_testing.md section
            0, the per-test size of every detector).
        ece: Practical floor on a calibration error, 0.02 (ml_testing.md
            section 3.2: above the estimator bias at n >= 1000 per [178]).
        draws: Consistency redraws, 200. Derivation: the smallest
            attainable p is 1/201 = 0.005, a tenth of `alpha`, and the
            Monte Carlo standard deviation of a p near `alpha` is
            sqrt(0.05 * 0.95 / 200) = 0.015.
    """

    axis = verdict.Axis.CALIBRATION
    cost = verdict.Cost.CHEAP
    variables = ("ece", "alpha")
    alpha: ClassVar[float] = 0.05
    ece: ClassVar[float] = 0.02
    draws: ClassVar[int] = 200

    def consistency(
        self,
        inputs: diagnostics.Input,
        observed: float,
        simulate: Callable[[numpy.random.Generator], float],
    ) -> tuple[float, int, float]:
        """The consistency-resampling p-value of an observed error.

        Args:
            inputs: The evaluation data, for its seed and deadline.
            observed: The error on the real outcomes.
            simulate: The error on outcomes redrawn with a generator.

        Returns:
            `(1 + #{simulated >= observed}) / (1 + done)`, the redraws done
            before the deadline, and the mean simulated error (the
            estimator's bias under calibration; NaN with no redraws).
        """
        rng = numpy.random.default_rng([inputs.seed, 1])
        simulated: list[float] = []
        while len(simulated) < self.draws and not inputs.expired():
            simulated.append(simulate(rng))
        reached = sum(value >= observed for value in simulated)
        centre = float(numpy.mean(simulated)) if simulated else math.nan
        return (1 + reached) / (1 + len(simulated)), len(simulated), centre

    def judge(
        self,
        interval: probe.Interval,
        found: tuple[float, int, float],
        threshold: verdict.Threshold,
        detail: Mapping[str, object],
    ) -> verdict.Verdict:
        """Combines the interval against the floor with the consistency p.

        Args:
            interval: The error and its bootstrap interval.
            found: The consistency p-value, the redraws done and the mean
                simulated error.
            threshold: The practical floor, as a ceiling on the error.
            detail: Test-specific numbers.

        Returns:
            Truncated when the deadline cut the redraws; otherwise the
            interval's verdict, turned to pass when it fails the floor
            but the consistency test does not reject at `alpha`.
        """
        pvalue, done, centre = found
        merged = {
            **detail,
            "pvalue": pvalue,
            "draws": done,
            "alpha": self.alpha,
            "null": centre,
        }
        if done < self.draws:
            return self.truncate(
                done=done,
                planned=self.draws,
                statistic=interval.estimate,
                low=interval.low,
                high=interval.high,
                threshold=threshold,
                detail={**merged, **interval.counts()},
            )
        decided = self.decide(interval, threshold, merged)
        if decided.status is verdict.Status.FAIL and pvalue >= self.alpha:
            logger.debug(
                "consistency p %.3f keeps %s a pass", pvalue, self.name
            )
            return dataclasses.replace(decided, status=verdict.Status.PASS)
        return decided


class Sweep(Consistency):
    """J1: ECE_sweep with a bootstrap interval and a consistency p-value.

    Every classifier is read on its top label (the confidence it acts on,
    as in [18]). The default probability gate of ml_testing.md section 3.2:
    fail when the consistency p is below `alpha` and the interval's lower
    bound is above `ece`. Cites [178] (ECE_sweep) and [18] (calibration of
    modern networks); the debiased squared error is reported beside it.

    Attributes:
        bins: Fixed equal-mass bin count reported for comparison, 15
            (the customary count of [18]).
    """

    name = "calibration_sweep"
    ids = ("J1",)
    citations = ("[178]", "[18]")
    tasks = diagnostics.CLASSIFICATION
    rowcost = 1.5e-5
    units = 4
    bins: ClassVar[int] = 15

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Measures ECE_sweep and decides it.

        Args:
            inputs: A fitted classifier and its evaluation rows.

        Returns:
            The verdict against `ece` and `alpha`.
        """
        scores = Confidence.read(inputs)
        count, error = scores.sweep()
        threshold = verdict.Ceiling(name="ece", value=self.ece)
        detail = {
            "bins": count,
            "debiased": scores.debiased(count),
            "fixed": scores.error(self.bins),
            "rows": len(scores.confidence),
        }
        interval = probe.Interval.resample(
            inputs, lambda positions: scores.pick(positions).sweep()[1]
        )
        if interval.truncated:
            return self.decide(interval, threshold, detail)
        found = self.consistency(
            inputs, error, lambda rng: scores.draw(rng).sweep()[1]
        )
        return self.judge(interval, found, threshold, detail)


class Classwise(Consistency):
    """J2: classwise ECE_sweep of a multiclass model, with ACE and TACE.

    The deciding statistic is the mean over classes of each class's
    ECE_sweep, which sees a minority class whose probabilities are off
    even when the top label looks calibrated (Kull et al. [180]); ACE
    (adaptive top-label error) and TACE (classwise, probabilities below
    `floor` left out) of Nixon et al. [179] are reported. Decided as J1.

    Attributes:
        bins: Equal-mass bins for ACE and TACE, 15 ([179]).
        floor: TACE's probability threshold, 0.001 ([179]: drops the
            near-zero probabilities that dominate classwise bins).
    """

    name = "calibration_classwise"
    ids = ("J2",)
    citations = ("[179]", "[180]")
    tasks = frozenset({tasks.Task.MULTICLASS})
    rowcost = 4e-5
    units = 4
    bins: ClassVar[int] = 15
    floor: ClassVar[float] = 0.001

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Measures the classwise error and decides it.

        Args:
            inputs: A fitted multiclass model and its evaluation rows.

        Returns:
            The verdict against `ece` and `alpha`.
        """
        record = Classes.read(inputs)
        threshold = verdict.Ceiling(name="ece", value=self.ece)
        detail = {
            "ace": record.top().error(self.bins),
            "tace": record.thresholded(self.bins, self.floor),
            "classes": record.matrix.shape[1],
        }
        interval = probe.Interval.resample(
            inputs, lambda positions: record.pick(positions).classwise()
        )
        if interval.truncated:
            return self.decide(interval, threshold, detail)
        found = self.consistency(
            inputs,
            record.classwise(),
            lambda rng: record.draw(rng).classwise(),
        )
        return self.judge(interval, found, threshold, detail)


class Bands(probe.Probabilistic):
    """J4: equal-mass reliability bins against consistency bands.

    Each bin's outcome rate is compared with the central `level` band of
    its rate under outcomes redrawn as Bernoulli(probability). Under
    calibration a bin falls outside with chance 1 - `level`, so the count
    outside is about binomial; the verdict fails when the count exceeds
    `allowed()`, the largest count that binomial reaches with chance at
    least `alpha`. Cites [181].

    Attributes:
        bins: Reliability bins, 10 (the diagram's customary count).
        level: Band level, 0.95 (one minus `alpha`).
        alpha: Size of the count test, 0.05 (ml_testing.md section 0).
        draws: Redraws behind the bands, 200 (each 2.5% tail then holds
            five redraws).
    """

    name = "calibration_bands"
    ids = ("J4",)
    axis = verdict.Axis.CALIBRATION
    cost = verdict.Cost.CHEAP
    citations = ("[181]",)
    tasks = diagnostics.CLASSIFICATION
    rowcost = 2e-6
    units = 2
    bins: ClassVar[int] = 10
    level: ClassVar[float] = 0.95
    alpha: ClassVar[float] = 0.05
    draws: ClassVar[int] = 200

    def allowed(self) -> int:
        """The largest count of bins outside that does not fail.

        Returns:
            The smallest k with P(Binomial(bins, 1 - level) > k) < alpha;
            2 at the defaults (P(> 1) = 0.086, P(> 2) = 0.0115).
        """
        share = 1.0 - self.level
        allowed = 0
        while stats.binom.sf(allowed, self.bins, share) >= self.alpha:
            allowed += 1
        return allowed

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Counts the reliability bins outside their consistency bands.

        Args:
            inputs: A fitted classifier and its evaluation rows.

        Returns:
            The verdict against `allowed()`.
        """
        scores = Confidence.read(inputs)
        rates = scores.binned(self.bins)[2]
        rng = numpy.random.default_rng([inputs.seed, 2])
        simulated = []
        for done in range(self.draws):
            cut = self.cutoff(inputs, done=done, planned=self.draws)
            if cut is not None:
                return cut
            simulated.append(scores.draw(rng).binned(self.bins)[2])
        tail = (1.0 - self.level) / 2.0
        low, high = numpy.quantile(simulated, [tail, 1.0 - tail], axis=0)
        outside = int(numpy.sum((rates < low) | (rates > high)))
        detail = {"bins": len(rates), "outside": outside, "level": self.level}
        return self.decide(
            probe.Interval(estimate=outside, low=outside, high=outside),
            verdict.Ceiling(name="outside", value=self.allowed()),
            detail,
        )


class Decomposition(Consistency):
    """J6: CORP decomposition of the Brier score (miscalibration term).

    Isotonic regression of the outcome on the probability recalibrates
    it; miscalibration MCB is the Brier score minus the recalibrated
    score, discrimination DSC the climatological score minus the
    recalibrated one, uncertainty UNC the climatological score
    ([186]). Decided as J1, on MCB against `reliability`.

    Attributes:
        reliability: Practical floor on MCB, 0.0004. Derivation: a
            forecast off by a constant gap g has MCB g squared, so the
            ECE floor `ece` = 0.02 gives 0.02 ** 2.
    """

    name = "calibration_decomposition"
    ids = ("J6",)
    citations = ("[186]",)
    tasks = diagnostics.BINARY_ONLY
    rowcost = 4e-5
    units = 4
    reliability: ClassVar[float] = 0.0004

    @staticmethod
    def murphy(scores: Confidence) -> tuple[float, float, float]:
        """The CORP terms of the Brier score.

        Args:
            scores: Probabilities and 0/1 outcomes.

        Returns:
            Miscalibration, discrimination and uncertainty.
        """
        fitted = isotonic.IsotonicRegression(
            y_min=0.0, y_max=1.0, out_of_bounds="clip"
        ).fit_transform(scores.confidence, scores.correct)
        brier = float(numpy.mean((scores.confidence - scores.correct) ** 2))
        recalibrated = float(numpy.mean((fitted - scores.correct) ** 2))
        base = float(numpy.mean(scores.correct))
        uncertainty = base * (1.0 - base)
        return brier - recalibrated, uncertainty - recalibrated, uncertainty

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Decomposes the Brier score and decides the miscalibration term.

        Args:
            inputs: A fitted binary classifier and its evaluation rows.

        Returns:
            The verdict against `reliability` and `alpha`.
        """
        scores = Confidence.positive(inputs)
        miscalibration, discrimination, uncertainty = self.murphy(scores)
        threshold = verdict.Ceiling(name="reliability", value=self.reliability)
        detail = {"discrimination": discrimination, "uncertainty": uncertainty}
        interval = probe.Interval.resample(
            inputs, lambda positions: self.murphy(scores.pick(positions))[0]
        )
        if interval.truncated:
            return self.decide(interval, threshold, detail)
        found = self.consistency(
            inputs,
            miscalibration,
            lambda rng: self.murphy(scores.draw(rng))[0],
        )
        return self.judge(
            self.debias(interval, found[2]), found, threshold, detail
        )

    @staticmethod
    def debias(interval: probe.Interval, bias: float) -> probe.Interval:
        """Removes the isotonic fit's own share of MCB from the interval.

        In-sample isotonic recalibration lowers the recalibrated score even
        for calibrated probabilities, so MCB is biased upward (about 0.004
        at 400 rows, ten times `reliability`); the mean MCB under the
        consistency null estimates that bias.

        Args:
            interval: MCB and its bootstrap interval.
            bias: Mean MCB under the consistency null.

        Returns:
            The interval shifted down by `bias` (unchanged when it is NaN).
        """
        estimate, low, high = interval.estimate, interval.low, interval.high
        if (
            not math.isfinite(bias)
            or estimate is None
            or low is None
            or high is None
        ):
            return interval
        return dataclasses.replace(
            interval,
            estimate=estimate - bias,
            low=low - bias,
            high=high - bias,
        )


class Kernel(Consistency):
    """J3: the squared kernel calibration error (SKCE) and its p-value.

    The unbiased quadratic estimator of Widmann et al. [182] sums, over
    pairs of rows, the inner product of their residuals (one-hot truth
    less the probability vector) weighted by an exponential kernel on the
    probability vectors, whose bandwidth is the median pairwise distance.
    It needs no bins, so it sees miscalibration that equal-mass bins
    average away. The p-value comes from consistency resampling (the
    `Consistency` redraws); the verdict fails when it is below `alpha`.
    SmoothECE is not computed here. Cites [182] and [181].

    Attributes:
        most: Rows read, 1000 (seeded subsample beyond it). Derivation:
            the estimator is quadratic, so 200 redraws of 10^6 pairs stay
            within a cheap budget.
    """

    name = "calibration_kernel"
    ids = ("J3",)
    citations = ("[182]", "[181]")
    tasks = diagnostics.CLASSIFICATION
    rowcost = 2e-4
    units = 2
    most: ClassVar[int] = 1000

    @staticmethod
    def statistic(record: Classes, kernel: numpy.ndarray) -> float:
        """The unbiased SKCE of a record.

        Args:
            record: Probabilities and one-hot truth.
            kernel: The kernel matrix of the probability vectors.

        Returns:
            The mean kernel-weighted residual product over distinct pairs.
        """
        residual = record.truth - record.matrix
        products = kernel * (residual @ residual.T)
        rows = len(residual)
        total = products.sum() - numpy.trace(products)
        return float(total / (rows * (rows - 1)))

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Measures the SKCE and tests it by consistency resampling.

        Args:
            inputs: A fitted classifier and its evaluation rows.

        Returns:
            The verdict on the consistency p-value against `alpha`.
        """
        record = Classes.read(inputs)
        rows = numpy.random.default_rng(inputs.seed).permutation(
            len(record.matrix)
        )[: self.most]
        record = record.pick(rows)
        distance = spatial.distance.cdist(record.matrix, record.matrix)
        width = (
            float(numpy.median(distance[distance > 0]))
            if distance.any()
            else 1.0
        )
        kernel = numpy.exp(-distance / width)
        observed = self.statistic(record, kernel)
        pvalue, done, centre = self.consistency(
            inputs,
            observed,
            lambda rng: self.statistic(record.draw(rng), kernel),
        )
        detail = {"skce": observed, "bandwidth": width, "rows": len(rows)}
        threshold = verdict.Floor(name="alpha", value=self.alpha)
        if done < self.draws:
            return self.truncate(
                done=done,
                planned=self.draws,
                statistic=pvalue,
                threshold=threshold,
                detail={**detail, "null": centre},
            )
        return self.decide(
            probe.Interval(estimate=pvalue, low=pvalue, high=pvalue),
            threshold,
            {**detail, "null": centre},
        )
