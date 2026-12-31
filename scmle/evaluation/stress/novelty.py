"""Novel inputs, shifted labels and label-free performance under shift.

Three tests of plan/research/ml_testing.md section 2.9:

* `Outliers` (I8): a per-row out-of-distribution flag calibrated at fit.
  `Detector` scores a row by its mean distance to the nearest development
  rows, turns the score into a conformal p-value against held-out
  development rows, and flags rows by Benjamini-Hochberg at `rate`. The
  test fails when any evaluation row is flagged.
* `Prior` (I2): black-box shift estimation (BBSE, Lipton et al.; [169]):
  the target class prior from the confusion matrix of cross-fitted
  development predictions and the predicted class shares of the
  evaluation rows, with a bootstrap interval per class.
* `Estimate` (I10): confidence-based performance estimation (expected
  accuracy as the mean top-label probability) against the realised
  accuracy. It assumes calibrated probabilities and no concept shift; a
  model whose probabilities overstate its accuracy fails, and the caveat
  is carried in every verdict.
* `Drifting` (J5): the rise of the calibration error from clean rows to
  rows under severe input noise, with a paired bootstrap interval.
"""

import dataclasses
import logging
from typing import Any
from typing import cast
from typing import ClassVar
from typing import Self

import numpy
import pandas
from scipy import stats
from sklearn import base
from sklearn import model_selection
from sklearn import neighbors

from scmle.contracts import errors
from scmle.contracts import models
from scmle.evaluation import conformal
from scmle.evaluation import diagnostics
from scmle.evaluation.calibration import sweep
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict
from scmle.evaluation.stress import corruption
from scmle.evaluation.stress import drift

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Detector:
    """A k-nearest-neighbour novelty score with conformal p-values.

    Attributes:
        columns: The numeric columns read, in order.
        centre: Each column's development median (fills missing values).
        scale: Each column's development standard deviation (1 when 0).
        index: Nearest-neighbour index over the fitting half.
        calibration: Scores of the held-out development half, ascending.
    """

    columns: tuple[str, ...]
    centre: numpy.ndarray
    scale: numpy.ndarray
    index: Any
    calibration: numpy.ndarray

    @classmethod
    def fit(
        cls,
        reference: pandas.DataFrame,
        columns: tuple[str, ...],
        neighbours: int,
        seed: int,
    ) -> Self:
        """Fits on half the development rows and calibrates on the rest.

        Args:
            reference: The development rows.
            columns: Numeric columns to read.
            neighbours: Neighbours averaged in a score.
            seed: Seed of the split.

        Returns:
            The fitted detector.
        """
        values = (
            reference[list(columns)].apply(pandas.to_numeric).to_numpy(float)
        )
        centre = numpy.nanmedian(values, axis=0)
        spread = numpy.nanstd(values, axis=0)
        scale = numpy.where(spread > 0, spread, 1.0)
        filled = numpy.where(numpy.isnan(values), centre, values)
        matrix = (filled - centre) / scale
        order = numpy.random.default_rng(seed).permutation(len(matrix))
        half = len(order) // 2
        index = neighbors.NearestNeighbors(n_neighbors=neighbours).fit(
            matrix[order[:half]]
        )
        found = cls(
            columns=columns,
            centre=centre,
            scale=scale,
            index=index,
            calibration=numpy.zeros(0),
        )
        held = numpy.sort(found.distances(matrix[order[half:]]))
        return dataclasses.replace(found, calibration=held)

    def distances(self, matrix: numpy.ndarray) -> numpy.ndarray:
        """Mean distance of standardised rows to their nearest neighbours.

        Args:
            matrix: Standardised rows.

        Returns:
            One score per row (larger is more novel).
        """
        return self.index.kneighbors(matrix)[0].mean(axis=1)

    def scores(self, frame: pandas.DataFrame) -> numpy.ndarray:
        """Novelty scores of new rows.

        Args:
            frame: Rows holding `columns`.

        Returns:
            One score per row.
        """
        values = (
            frame[list(self.columns)].apply(pandas.to_numeric).to_numpy(float)
        )
        filled = numpy.where(numpy.isnan(values), self.centre, values)
        return self.distances((filled - self.centre) / self.scale)

    def pvalues(self, frame: pandas.DataFrame) -> numpy.ndarray:
        """Conformal p-values: how many held-out scores reach each row's.

        Args:
            frame: Rows holding `columns`.

        Returns:
            `(1 + #{calibration >= score}) / (1 + calibration rows)`.
        """
        scores = self.scores(frame)
        count = len(self.calibration)
        reached = count - numpy.searchsorted(self.calibration, scores, "left")
        return (1.0 + reached) / (1.0 + count)

    def flags(self, frame: pandas.DataFrame, rate: float) -> numpy.ndarray:
        """Rows flagged as novel at false discovery rate `rate`.

        Args:
            frame: Rows holding `columns`.
            rate: The Benjamini-Hochberg level.

        Returns:
            One flag per row.
        """
        return drift.Family(pvalues=self.pvalues(frame)).bh() <= rate


class Outliers(probe.Probe):
    """I8: the out-of-distribution flag, calibrated at fit, on new rows.

    The detector (`Detector`) reads the numeric input columns; novel
    categories are I1's and I6's concern. Under exchangeable evaluation
    rows the Benjamini-Hochberg flags at `rate` hold the false discovery
    rate, which with no true novelty is the chance of any flag, so the
    test fails when any evaluation row is flagged. Cites [194], [195] and
    [196].

    Attributes:
        rate: The flag's false discovery rate, 0.10 (the `alarm` bar of
            ml_testing.md section 0: at most one clean run in ten flags).
        neighbours: Neighbours averaged in a score, 5 (a common k-NN
            novelty default; one neighbour makes duplicates look normal
            and noise look novel).
        outliers: Ceiling on the flagged share, 0.0 (any flag fails).
    """

    name = "novelty_outliers"
    ids = ("I8",)
    axis = verdict.Axis.SHIFT
    cost = verdict.Cost.CHEAP
    citations = ("[194]", "[195]", "[196]")
    passes = 0.0
    rowcost = 2e-5
    rate: ClassVar[float] = 0.10
    neighbours: ClassVar[int] = 5
    outliers: ClassVar[float] = 0.0

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Fits the flag on the development rows and applies it.

        Args:
            inputs: The evaluation data, with the development rows.

        Returns:
            The verdict on the flagged share against `outliers`, or
            unassessable without development rows or numeric columns.
        """
        reference = inputs.reference
        if reference is None:
            return self.refuse("no development rows to calibrate the flag on")
        columns = tuple(
            c for c in inputs.plan.numeric if c in inputs.plan.sourced
        )
        if not columns:
            return self.refuse("no numeric input column to score")
        if len(reference) < 2 * max(
            conformal.MIN_CALIBRATION_ROWS, self.neighbours
        ):
            return self.refuse(
                f"{len(reference)} development rows are too few to fit and "
                "calibrate the flag"
            )
        detector = Detector.fit(
            reference, columns, self.neighbours, inputs.seed
        )
        cut = self.cutoff(inputs, done=1, planned=2)
        if cut is not None:
            return cut
        flags = detector.flags(inputs.features, self.rate)
        count = int(flags.sum())
        detail = {
            "flagged": count,
            "rows": len(flags),
            "calibration": len(detector.calibration),
            "rate": self.rate,
        }
        return self.decide(
            probe.Interval.exact(count, len(flags)),
            verdict.Ceiling(name="outliers", value=self.outliers),
            detail,
        )


class Prior(probe.Probe):
    """I2: label shift detected and estimated from predictions (BBSE).

    Under label shift P(x | y) is fixed, so the model's predicted class
    shares move only if the class prior moves (Lipton et al.; [169]).
    Detection: the chi-square test of the predicted class counts of the
    evaluation rows against the cross-fitted predicted counts of the
    development rows (`folds` refits of a clone of the model), which has
    its nominal size whatever the model's accuracy; the verdict fails when
    its p-value is below `alpha`. Estimation: the confusion matrix C of
    the cross-fitted predictions (joint shares) and the evaluation
    predicted shares mu give w = C^-1 mu and the target prior w times the
    development prior; every class's change is reported, and the largest
    with a bootstrap interval that redraws both the evaluation rows and,
    independently, the development rows behind C. The realised
    evaluation prior is reported as a check. (A percentile interval of
    the inverse is too narrow for a decision: on clean 400-row problems
    it excluded zero in 2 to 3 of 20 seeds.)

    Attributes:
        alpha: Size of the detection test, 0.05 (ml_testing.md section 0).
        folds: Cross-fitting folds for C, 5 (as `shift.FOLDS`).
    """

    name = "shift_labels"
    ids = ("I2",)
    axis = verdict.Axis.SHIFT
    cost = verdict.Cost.CHEAP
    citations = ("[169]",)
    tasks = diagnostics.CLASSIFICATION
    passes = 6.0
    units = 6
    alpha: ClassVar[float] = 0.05
    folds: ClassVar[int] = 5

    def crossfit(
        self, inputs: diagnostics.Input
    ) -> tuple[numpy.ndarray, None] | tuple[None, verdict.Verdict]:
        """Cross-fitted predictions of the development rows.

        Args:
            inputs: The model and its development rows and labels.

        Returns:
            The predicted class of each development row and None, or None
            and a truncated verdict when the deadline came between folds.
        """
        reference = inputs.reference
        if reference is None:
            raise errors.ScmleError("cross-fitting needs development rows")
        labels = numpy.asarray(inputs.labels)
        predicted = numpy.empty(len(labels), dtype=labels.dtype)
        splitter = model_selection.StratifiedKFold(
            self.folds, shuffle=True, random_state=inputs.seed
        )
        for done, (train, test) in enumerate(splitter.split(reference, labels)):
            cut = self.cutoff(inputs, done=done, planned=self.folds)
            if cut is not None:
                return None, cut
            model = cast("models.Estimator", base.clone(inputs.estimator)).fit(
                reference.iloc[train], labels[train]
            )
            predicted[test] = model.predict(reference.iloc[test])
        return predicted, None

    @staticmethod
    def change(joint: numpy.ndarray, hits: numpy.ndarray, column: int) -> float:
        """One class's prior change: estimated target less development.

        Args:
            joint: Per development row, the outer product of its predicted
                and true class indicators (rows x classes x classes).
            hits: Per evaluation row, its predicted class indicators.
            column: The class.

        Returns:
            The target prior C^-1 mu times the development prior (made
            non-negative and summing to one), less the development prior,
            at `column`.
        """
        matrix = joint.mean(axis=0)
        prior = matrix.sum(axis=0)
        ratio = numpy.linalg.lstsq(matrix, hits.mean(axis=0), rcond=None)[0]
        target = numpy.clip(ratio, 0.0, None) * prior
        total = target.sum()
        target = target / total if total > 0 else prior
        return float(target[column] - prior[column])

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Tests for label shift and estimates the target prior.

        Args:
            inputs: The model, its development rows and labels, and the
                evaluation rows.

        Returns:
            The verdict on the detection p-value against `alpha`, or
            unassessable without development labels or a refittable model.
        """
        if inputs.reference is None or inputs.labels is None:
            return self.refuse("no development rows and labels to fit C on")
        try:
            base.clone(inputs.estimator)
        except (TypeError, RuntimeError) as error:
            # handled: returned as an unassessable verdict naming the error
            return self.refuse(f"the model cannot be refitted: {error}")
        fitted = self.crossfit(inputs)
        if fitted[1] is not None:
            return fitted[1]
        predicted = fitted[0]
        classes = numpy.asarray(inputs.estimator.classes_)
        labels = numpy.asarray(inputs.labels)
        joint = (predicted[:, None] == classes)[:, :, None] & (
            labels[:, None] == classes
        )[:, None, :]
        served = numpy.asarray(inputs.estimator.predict(inputs.features))
        hits = served[:, None] == classes[None, :]
        table = numpy.stack([joint.sum(axis=(0, 2)), hits.sum(axis=0)], 1)
        table = table[table.sum(axis=1) > 0]
        pvalue = 1.0
        if len(table) > 1:
            pvalue = float(stats.chi2_contingency(table).pvalue)  # pyright: ignore[reportAttributeAccessIssue]  # scipy.stats result types are untyped tuples
        changes = [self.change(joint, hits, k) for k in range(len(classes))]
        column = int(numpy.argmax(numpy.abs(changes)))
        rng = numpy.random.default_rng([inputs.seed, 3])
        interval = probe.Interval.resample(
            inputs,
            lambda positions: self.change(
                joint[rng.integers(0, len(joint), len(joint))],
                hits[positions],
                column,
            ),
        )
        detail = {
            "source": joint.mean(axis=0).sum(axis=0).tolist(),
            "changes": changes,
            "realised": self.shares(inputs.target, classes),
            "largest": {
                "column": column,
                "change": changes[column],
                "low": interval.low,
                "high": interval.high,
            },
            **interval.counts(),
        }
        if interval.truncated:
            return self.truncate(
                done=interval.attempted,
                planned=interval.planned,
                statistic=pvalue,
                low=pvalue,
                high=pvalue,
                threshold=verdict.Floor(name="alpha", value=self.alpha),
                detail=detail,
            )
        return self.decide(
            probe.Interval(estimate=pvalue, low=pvalue, high=pvalue),
            verdict.Floor(name="alpha", value=self.alpha),
            detail,
        )

    @staticmethod
    def shares(values: Any, classes: numpy.ndarray) -> list[float]:
        """The share of each class among values.

        Args:
            values: Class labels.
            classes: The classes, in order.

        Returns:
            One share per class.
        """
        return (numpy.asarray(values)[:, None] == classes).mean(axis=0).tolist()


class Estimate(probe.Probabilistic):
    """I10: label-free expected accuracy against the realised accuracy.

    Confidence-based performance estimation (CBPE; [200]) predicts the
    accuracy on unlabelled rows as their mean top-label probability. On
    the evaluation rows the realised accuracy is known, so the estimate's
    optimism (estimate minus realised) has a bootstrap interval; the test
    fails when it lies above `optimism`: a monitor relying on the label-
    free estimate would overstate this model's accuracy. Every verdict
    carries the caveat: the estimate assumes calibrated probabilities and
    an unchanged P(y | x), and under concept shift it fails silently.

    Attributes:
        optimism: Ceiling on estimate minus realised accuracy, 0.05.
            Derivation: ml_testing.md 2.9 plants an 8-point true drop
            that the estimate must cover; an estimate optimistic by more
            than about half of that would hide such a drop.
    """

    name = "shift_estimate"
    ids = ("I10",)
    axis = verdict.Axis.SHIFT
    cost = verdict.Cost.CHEAP
    citations = ("[200]",)
    tasks = diagnostics.CLASSIFICATION
    rowcost = 1e-6
    optimism: ClassVar[float] = 0.05
    caveat: ClassVar[str] = (
        "label-free estimate: assumes calibrated probabilities and no "
        "concept shift; under concept shift it fails silently"
    )

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Compares expected and realised accuracy.

        Args:
            inputs: A fitted classifier and its evaluation rows.

        Returns:
            The verdict on the optimism against `optimism`.
        """
        matrix = numpy.asarray(inputs.estimator.predict_proba(inputs.features))
        classes = numpy.asarray(inputs.estimator.classes_)
        expected = matrix.max(axis=1)
        correct = (classes[matrix.argmax(axis=1)] == inputs.target).to_numpy()
        interval = probe.Interval.resample(
            inputs,
            lambda positions: float(
                expected[positions].mean() - correct[positions].mean()
            ),
        )
        detail = {
            "estimated": float(expected.mean()),
            "realised": float(correct.mean()),
            "caveat": self.caveat,
        }
        return self.decide(
            interval,
            verdict.Ceiling(name="optimism", value=self.optimism),
            detail,
        )


class Drifting(probe.Probabilistic):
    """J5: calibration error as input noise grows (calibration under shift).

    The top-label ECE_sweep (`sweep.Confidence`) is measured on the clean
    evaluation rows and under Gaussian noise of 0.1 s standard deviations
    (`corruption.Gaussian`) at each of `severities`. The deciding
    statistic is the rise from clean to the most severe grid point, with
    a paired bootstrap interval (the same resampled rows at both); the
    verdict fails when its lower bound is above `worsening`: probabilities
    tuned on in-distribution rows grow overconfident off it ([185]).

    Attributes:
        severities: Noise severities, (1, 3, 5) (the I6 grid).
        worsening: Ceiling on the rise of ECE_sweep, 0.02 (the practical
            calibration floor `ece` of ml_testing.md section 3.2).
    """

    name = "calibration_shift"
    ids = ("J5",)
    axis = verdict.Axis.CALIBRATION
    cost = verdict.Cost.MID
    citations = ("[185]",)
    tasks = diagnostics.CLASSIFICATION
    passes = 4.0
    rowcost = 3e-5
    units = 4
    severities: ClassVar[tuple[int, ...]] = (1, 3, 5)
    worsening: ClassVar[float] = 0.02

    @staticmethod
    def top(
        inputs: diagnostics.Input, frame: pandas.DataFrame
    ) -> tuple[numpy.ndarray, numpy.ndarray]:
        """Top-label probability and correctness of rows.

        Args:
            inputs: The fitted classifier and the evaluation target.
            frame: The (possibly corrupted) evaluation features.

        Returns:
            The confidence and whether each top label is right.
        """
        matrix = numpy.asarray(inputs.estimator.predict_proba(frame))
        classes = numpy.asarray(inputs.estimator.classes_)
        right = (classes[matrix.argmax(axis=1)] == inputs.target).to_numpy()
        return matrix.max(axis=1), right

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Measures ECE_sweep along the noise grid and decides the rise.

        Args:
            inputs: A fitted classifier and its evaluation rows.

        Returns:
            The verdict on the rise against `worsening`.
        """
        rng = numpy.random.default_rng(inputs.seed)
        clean = self.top(inputs, inputs.features)
        errors = {"0": sweep.Confidence.build(*clean).sweep()[1]}
        noisy = clean
        for done, severity in enumerate(self.severities):
            cut = self.cutoff(
                inputs,
                done=done,
                planned=len(self.severities),
                detail={"errors": errors},
            )
            if cut is not None:
                return cut
            stressor = corruption.Gaussian.grade(severity)
            noisy = self.top(
                inputs, stressor.corrupt(inputs.features, inputs, rng)
            )
            errors[str(severity)] = sweep.Confidence.build(*noisy).sweep()[1]
        interval = probe.Interval.resample(
            inputs,
            lambda positions: (
                sweep.Confidence.build(
                    noisy[0][positions], noisy[1][positions]
                ).sweep()[1]
                - sweep.Confidence.build(
                    clean[0][positions], clean[1][positions]
                ).sweep()[1]
            ),
        )
        return self.decide(
            interval,
            verdict.Ceiling(name="worsening", value=self.worsening),
            {"errors": errors},
        )
