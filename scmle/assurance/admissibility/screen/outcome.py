"""The encoded outcome of a screen: its kinds, folds and skill statistics.

`Problem` is the outcome and folds every column's test shares. Its kinds,
`Classes` (scored by within-fold AUC) and `Values` (scored by out-of-fold
R^2), own what differs between a classification and a regression, so no
test of the screen branches on the task name.
"""

import abc
from collections.abc import Callable
from collections.abc import Hashable
from collections.abc import Sequence
import dataclasses
import logging
import math
from typing import ClassVar
from typing import TypeVar

import numpy
import pandas

from scmle.assurance.admissibility import leakage
from scmle.assurance.admissibility.screen.fitting import Folds
from scmle.assurance.admissibility.screen.settings import BINARY_CLASSES
from scmle.assurance.admissibility.screen.settings import HELD
from scmle.assurance.admissibility.screen.settings import MIN_CLASSES
from scmle.assurance.admissibility.screen.settings import Statistic
from scmle.assurance.admissibility.screen.spelling import Spelling
from scmle.contracts import errors

logger = logging.getLogger(__name__)

Answer = TypeVar("Answer")
"""What the rest of a scan returns (`Problem.follow`)."""


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Problem(abc.ABC):
    """The outcome and folds shared by every column's test.

    Attributes:
        task: The task name the kind answers to.
        kinds: Every kind, by task name, filled in as subclasses are defined.
        y: Class codes or floats.
        classes: Number of classes (0 for regression).
        splits: Cross-fitting folds.
        total: Total sum of squares of a continuous outcome (0.0 for
            a classification).
    """

    task: ClassVar[str]
    kinds: ClassVar[dict[str, type["Problem"]]] = {}

    y: numpy.ndarray
    classes: int
    splits: leakage.Splits
    total: float

    def __init_subclass__(cls, **kwargs: object) -> None:
        """Registers a kind under its task name.

        `Problem` is a slotted dataclass, whose zero-argument `super()` does
        not resolve before Python 3.14, so `object.__init_subclass__` is
        called directly.

        Args:
            **kwargs: Passed on to `object.__init_subclass__`.
        """
        object.__init_subclass__(**kwargs)
        Problem.kinds[cls.task] = cls

    @classmethod
    def form(
        cls,
        target: pandas.Series,
        task: str,
        cfg: leakage.Config,
        groups: numpy.ndarray | None,
        block: int | None,
    ) -> "Problem":
        """Encodes the outcome and fixes the folds.

        The folds do not depend on the outcome: fixed before permuting, they
        keep the observed statistic and the permuted ones the same function
        of the data, which the exact p-value needs.

        Args:
            target: The outcome.
            task: `classification` or `regression`.
            cfg: Settings (`folds`, `seed`).
            groups: Group label per row, or None.
            block: Consecutive rows per time block, or None.

        Returns:
            The encoded outcome with its folds, of the task's kind.

        Raises:
            ValueError: If a regression target is constant, or the outcome
                is rejected by `leakage.Target.vectorize` (missing values,
                fewer than two classes, or an unknown task).
        """
        y = leakage.Target.named(task).vectorize(target)
        splits = leakage.Blocks(groups=groups, block=block).carve(
            numpy.zeros(len(y)), leakage.Continuous(), cfg.folds, cfg.seed
        )
        return cls.kinds[task].encode(y, splits)

    @classmethod
    @abc.abstractmethod
    def encode(cls, y: numpy.ndarray, splits: leakage.Splits) -> "Problem":
        """Builds the outcome of this kind from its encoded values.

        Args:
            y: The encoded target (`leakage.Target.vectorize`).
            splits: Cross-fitting folds.

        Returns:
            The outcome.
        """

    @classmethod
    def enough(cls, y: numpy.ndarray) -> bool:
        """Decides whether the screen's tests can be formed at all.

        Few rows lower power, not size: each permutation p-value stays exact
        and the probe states which plants such rows hide, so a small table is
        screened, and `scan` notes the low power, rather than left unchecked.

        Args:
            y: The encoded target.

        Returns:
            True: a continuous outcome has no classes to fall short.
        """
        del y
        return True

    @property
    def folds(self) -> Folds:
        """The held-out rows of each fold."""
        return Folds(tests=[split[1] for split in self.splits])

    def follow(self, then: Callable[["Problem"], Answer]) -> Answer:
        """Goes on with a scan whose outcome could be encoded.

        `report.Screen.follow` answers the same call for a scan that was
        refused, so the caller of `report.Refusal.pose` need not tell the
        two apart.

        Args:
            then: The rest of the scan, given this outcome.

        Returns:
            What `then` returns.
        """
        return then(self)

    @abc.abstractmethod
    def targets(self) -> list[numpy.ndarray]:
        """The scored targets, as floats.

        Returns:
            The outcome for a regression; the indicator of each scored class
            (`Classes.wanted`) for a classification.
        """

    @abc.abstractmethod
    def outcomes(self) -> list[numpy.ndarray]:
        """The outcomes a target mean can encode.

        Returns:
            The target for a regression; the indicator of each class otherwise
            (both classes of a binary target, since an encoding may count
            either).
        """

    @abc.abstractmethod
    def admits(self, ends: bool) -> bool:
        """Decides whether a column on the outcomes' range may be a mean.

        Args:
            ends: Whether every recorded value is one of the outcomes' two
                ends.

        Returns:
            Whether the column is tested as a target mean.
        """

    @abc.abstractmethod
    def bounded(self, names: Sequence[Hashable]) -> int:
        """Counts the columns whose skill is bounded by their ties.

        Args:
            names: Columns.

        Returns:
            Their number for classes, 0 for a regression.
        """

    @abc.abstractmethod
    def scored(self) -> numpy.ndarray:
        """Rows of each scored class, for the pairing bound (`pairing.Orbit`).

        Returns:
            The rows of class 1 when binary, of every class otherwise; none
            for a regression.
        """

    @abc.abstractmethod
    def quantify(self, phi: numpy.ndarray) -> Statistic:
        """Builds the skill statistic of a column for permuted outcomes.

        Args:
            phi: Design of the column, of shape (n, p).

        Returns:
            A function mapping an array of shape (B, n) of outcome versions
            to a length-B array of skills.
        """

    @abc.abstractmethod
    def reach(self, series: pandas.Series) -> float:
        """Bounds from above the skill of any score of a column by its ties.

        Args:
            series: One candidate column (or a pair spelled as one).

        Returns:
            The bound.
        """

    @abc.abstractmethod
    def rate(self, row: numpy.ndarray, fitted: numpy.ndarray) -> float:
        """Scores out-of-fold predictions of one scored target.

        Args:
            row: The scored target, of shape (1, n).
            fitted: Its out-of-fold predictions, of shape (1, n).

        Returns:
            The skill.
        """

    def predict(self, phi: numpy.ndarray) -> list[numpy.ndarray]:
        """Out-of-fold predictions of the observed outcome.

        One array per scored target (`targets`).

        Args:
            phi: Design of the column, of shape (n, p).

        Returns:
            A list of arrays of length n, one per scored target.
        """
        folds = self.folds
        return [folds.fit(t[None, :], phi)[0] for t in self.targets()]

    @abc.abstractmethod
    def replicate(
        self,
        predictions: Sequence[numpy.ndarray],
        index: numpy.ndarray,
        owner: numpy.ndarray,
    ) -> float | None:
        """Computes the skill on a bootstrap sample of rows.

        Args:
            predictions: Output of `predict`.
            index: Positions of the sampled rows, with repeats.
            owner: Fold number of each row.

        Returns:
            The skill on the sample, or None when it cannot be computed.
        """

    @abc.abstractmethod
    def spell(
        self, series: pandas.Series, outcome: pandas.Series, ceiling: float
    ) -> numpy.ndarray | None:
        """Reads a column as the target itself (`mechanisms.Echo.forecast`).

        Args:
            series: The column.
            outcome: The target column.
            ceiling: The echo ceiling.

        Returns:
            The column as the target; None when it cannot echo the target
            above `ceiling`.
        """

    @abc.abstractmethod
    def echo(self, labels: numpy.ndarray, data: numpy.ndarray) -> numpy.ndarray:
        """Measures a column read as the target against target versions.

        Args:
            labels: Target versions, of shape (B, n).
            data: The column as the target, from `spell`.

        Returns:
            A length-B array of echo statistics.
        """

    @abc.abstractmethod
    def agree(self, index: numpy.ndarray, data: numpy.ndarray) -> float | None:
        """Measures the echo statistic on a bootstrap sample of rows.

        Args:
            index: Positions of the sampled rows, with repeats.
            data: The column as the target, from `spell`.

        Returns:
            The statistic on the sample, or None when it cannot be computed.
        """

    def owners(self) -> numpy.ndarray:
        """The fold number of each row.

        Returns:
            An int64 array: row `i` is held out in fold `owners()[i]`.
        """
        owner = numpy.empty(len(self.y), dtype="int64")
        for number, split in enumerate(self.splits):
            owner[split[1]] = number
        return owner


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Classes(Problem):
    """An outcome of classes, scored by within-fold AUC."""

    task = "classification"

    @classmethod
    def encode(cls, y: numpy.ndarray, splits: leakage.Splits) -> "Classes":
        """Builds the outcome of class codes.

        Args:
            y: The class codes 0..k-1.
            splits: Cross-fitting folds.

        Returns:
            The outcome, with its number of classes.
        """
        return cls(y=y, classes=int(y.max()) + 1, splits=splits, total=0.0)

    @classmethod
    def enough(cls, y: numpy.ndarray) -> bool:
        """Decides whether every class has the rows a cross-fitted skill needs.

        A cross-fitted skill needs, for every class, one row held out while
        another of its class is in the training folds: two rows a class.
        Fewer rows per class than folds (a fraud table with a handful of
        positives) lowers power, not size (`Problem.enough`).

        Args:
            y: The class codes.

        Returns:
            False with a class of fewer than `HELD` rows; True otherwise.
        """
        return int(numpy.min(numpy.bincount(y))) >= HELD

    @property
    def wanted(self) -> Sequence[int]:
        """The scored classes: class 1 when binary, otherwise every class."""
        if self.classes == BINARY_CLASSES:
            return [1]
        return range(self.classes)

    def targets(self) -> list[numpy.ndarray]:
        """The indicator of each scored class, as floats.

        Returns:
            One array per class of `wanted`.
        """
        return [(self.y == k).astype("float64") for k in self.wanted]

    def outcomes(self) -> list[numpy.ndarray]:
        """The indicator of each class, both classes of a binary target too.

        Returns:
            One array per class.
        """
        return [(self.y == k).astype("float64") for k in range(self.classes)]

    def admits(self, ends: bool) -> bool:
        """Leaves out a column of the two ends alone: a class code, not a mean.

        Args:
            ends: Whether every recorded value is 0 or 1.

        Returns:
            True when some value lies between the ends.
        """
        return not ends

    def bounded(self, names: Sequence[Hashable]) -> int:
        """Counts every column: each has a tie bound.

        Args:
            names: Columns.

        Returns:
            Their number.
        """
        return len(names)

    def scored(self) -> numpy.ndarray:
        """Rows of class 1 when binary, of every class otherwise.

        Returns:
            The class counts of the scored classes.
        """
        totals = numpy.bincount(self.y.astype("int64"), minlength=self.classes)
        return totals if self.classes > BINARY_CLASSES else totals[1:2]

    def quantify(self, phi: numpy.ndarray) -> Statistic:
        """Builds the within-fold AUC statistic of a column.

        Args:
            phi: Design of the column, of shape (n, p).

        Returns:
            A function mapping an array of shape (B, n) of outcome versions
            to a length-B array: the within-fold AUC of class 1 when binary,
            or its macro one-vs-rest average.
        """
        folds = self.folds
        wanted = self.wanted

        def compute(labels: numpy.ndarray) -> numpy.ndarray:
            scores = []
            for k in wanted:
                positive = labels == k
                pred = folds.fit(positive.astype("float64"), phi)
                scores.append(folds.aucs(pred, positive))
            return numpy.mean(scores, axis=0)  # type: ignore[no-any-return, unused-ignore]  # Any on older NumPy stubs

        return compute

    def reach(self, series: pandas.Series) -> float:
        """Bounds from above the classification skill of any score of a column.

        Inside a held-out fold every row of one value gets one prediction
        from any fit of the column (its basis row, and so the fold's fitted
        score, is the same), so a positive and a negative row sharing a
        value can only tie, which counts one half (`Folds.concordance`). The
        fold's AUC is at most the share of its pairs that are not tied plus
        half the tied ones, whatever the fit; pooled over folds and averaged
        over the scored classes as `quantify` averages them, that bounds the
        skill. Values are compared as given (a missing value is a value of
        its own), so levels the basis pools only add ties and the bound
        stays above. No threshold is involved: the bound is exact arithmetic
        on the fold counts.

        Args:
            series: One candidate column (or a pair spelled as one).

        Returns:
            The bound; NaN when some scored class has no pair in any fold, as
            `Folds.aucs`.
        """
        codes = pandas.factorize(series, use_na_sentinel=False)[0]
        levels = int(codes.max()) + 1 if len(codes) else 0
        classes = self.classes
        labels = self.y.astype("int64")
        wanted = list(self.wanted)
        wins = numpy.zeros(len(wanted))
        pairs = numpy.zeros(len(wanted))
        for test in self.folds.tests:
            cells = codes[test] * classes + labels[test]
            counts = numpy.bincount(cells, minlength=levels * classes)
            counts = counts.reshape(levels, classes)[:, wanted].astype(
                "float64"
            )
            sizes = numpy.bincount(codes[test], minlength=levels).astype(
                "float64"
            )
            positives = counts.sum(axis=0)
            formed = positives * (len(test) - positives)
            ties = (counts * (sizes[:, None] - counts)).sum(axis=0)
            wins += formed - ties / 2.0
            pairs += formed
        with numpy.errstate(invalid="ignore", divide="ignore"):
            shares = wins / pairs
        return float(numpy.mean(shares))

    def rate(self, row: numpy.ndarray, fitted: numpy.ndarray) -> float:
        """Scores out-of-fold predictions of one class by within-fold AUC.

        Args:
            row: The class indicator, of shape (1, n).
            fitted: Its out-of-fold predictions, of shape (1, n).

        Returns:
            The AUC.
        """
        return float(self.folds.aucs(fitted, row > 0)[0])

    def replicate(
        self,
        predictions: Sequence[numpy.ndarray],
        index: numpy.ndarray,
        owner: numpy.ndarray,
    ) -> float | None:
        """Computes the within-fold AUC on a bootstrap sample of rows.

        Args:
            predictions: Output of `predict`.
            index: Positions of the sampled rows, with repeats.
            owner: Fold number of each row.

        Returns:
            The skill on the sample, or None when, for some scored class, no
            fold of the sample holds both a positive and a negative row.
        """
        y = self.y[index]
        folds = owner[index]
        held = Folds(
            tests=[numpy.flatnonzero(folds == f) for f in numpy.unique(folds)]
        )
        scores = []
        for pred, k in zip(predictions, self.wanted, strict=True):
            wins, pairs = held.concordance(
                pred[index][None, :], (y == k)[None, :]
            )
            if pairs[0] == 0:
                return None
            scores.append(wins[0] / pairs[0])
        return float(numpy.mean(scores))

    def spell(
        self, series: pandas.Series, outcome: pandas.Series, ceiling: float
    ) -> numpy.ndarray | None:
        """Reads each value of a column as the class it spells.

        Agreement is at most `sum_k min(x_k, y_k) / n`, `x_k` and `y_k`
        counting the rows where the column and the target hold class `k`, so
        that must exceed `ceiling`; a column spelling fewer than two classes
        agrees equally under every pairing and has no test.

        Args:
            series: The column.
            outcome: The target column.
            ceiling: The echo ceiling.

        Returns:
            The class code each value spells (-1 for no class); None when the
            column spells fewer than two classes or cannot agree with the
            target above `ceiling`.
        """
        labels = pandas.factorize(outcome, sort=True)[1]
        codes = Spelling.classes(labels).recode(series)
        spelled = numpy.bincount(codes[codes >= 0], minlength=len(labels))
        held = numpy.bincount(self.y, minlength=len(labels))
        reach = float(numpy.minimum(spelled, held).sum()) / len(codes)
        if numpy.count_nonzero(spelled) < MIN_CLASSES or reach <= ceiling:
            return None
        return codes

    def echo(self, labels: numpy.ndarray, data: numpy.ndarray) -> numpy.ndarray:
        """Measures the share of rows where the column spells the class.

        Args:
            labels: Target versions, of shape (B, n).
            data: The class codes the column spells.

        Returns:
            A length-B array of shares.
        """
        share: numpy.ndarray = (labels == data[None, :]).mean(axis=1)
        return share

    def agree(self, index: numpy.ndarray, data: numpy.ndarray) -> float | None:
        """Measures the share of sampled rows where the column spells the class.

        Args:
            index: Positions of the sampled rows, with repeats.
            data: The class codes the column spells.

        Returns:
            The share.
        """
        return float((self.y[index] == data[index]).mean())


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Values(Problem):
    """A continuous outcome, scored by out-of-fold R^2."""

    task = "regression"

    @classmethod
    def encode(cls, y: numpy.ndarray, splits: leakage.Splits) -> "Values":
        """Builds the continuous outcome with its total sum of squares.

        Args:
            y: The target as float64.
            splits: Cross-fitting folds.

        Returns:
            The outcome.

        Raises:
            ValueError: If the target is constant.
        """
        total = float(((y - y.mean()) ** 2).sum())
        if total == 0.0:
            logger.debug("a constant regression target is refused")
            raise errors.InputError("a constant target has no R^2")
        return cls(y=y, classes=0, splits=splits, total=total)

    def targets(self) -> list[numpy.ndarray]:
        """The outcome, as floats.

        Returns:
            One array: the outcome.
        """
        return [self.y.astype("float64")]

    def outcomes(self) -> list[numpy.ndarray]:
        """The outcome, as floats.

        Returns:
            One array: the outcome.
        """
        return [self.y.astype("float64")]

    def admits(self, ends: bool) -> bool:
        """Admits every column on the outcome's range.

        Args:
            ends: Whether every recorded value is the outcome's least or
                greatest; a number at its ends is still a mean.

        Returns:
            True.
        """
        del ends
        return True

    def bounded(self, names: Sequence[Hashable]) -> int:
        """Counts no column: a regression forms no tie bound.

        Args:
            names: Columns.

        Returns:
            0.
        """
        del names
        return 0

    def scored(self) -> numpy.ndarray:
        """No class is scored.

        Returns:
            An empty int64 array.
        """
        return numpy.zeros(0, dtype="int64")

    def quantify(self, phi: numpy.ndarray) -> Statistic:
        """Builds the out-of-fold R^2 statistic of a column.

        Args:
            phi: Design of the column, of shape (n, p).

        Returns:
            A function mapping an array of shape (B, n) of outcome versions
            to a length-B array of R^2.
        """
        folds = self.folds
        total = self.total

        def compute(labels: numpy.ndarray) -> numpy.ndarray:
            pred = folds.fit(labels, phi)
            squares = ((labels - pred) ** 2).sum(axis=1)
            skill: numpy.ndarray = 1.0 - squares / total
            return skill

        return compute

    def reach(self, series: pandas.Series) -> float:
        """Forms no tie bound: ties do not bound an R^2.

        Args:
            series: One candidate column.

        Returns:
            Infinity.
        """
        del series
        return math.inf

    def rate(self, row: numpy.ndarray, fitted: numpy.ndarray) -> float:
        """Scores out-of-fold predictions of the outcome by R^2.

        Args:
            row: The outcome, of shape (1, n).
            fitted: Its out-of-fold predictions, of shape (1, n).

        Returns:
            R^2.
        """
        squares = float(((row[0] - fitted[0]) ** 2).sum())
        return 1.0 - squares / self.total

    def replicate(
        self,
        predictions: Sequence[numpy.ndarray],
        index: numpy.ndarray,
        owner: numpy.ndarray,
    ) -> float | None:
        """Computes R^2 on a bootstrap sample of rows.

        Args:
            predictions: Output of `predict`.
            index: Positions of the sampled rows, with repeats.
            owner: Fold number of each row; unused.

        Returns:
            R^2 on the sample, or None for a constant sample.
        """
        del owner
        y = self.y[index]
        total = float(((y - y.mean()) ** 2).sum())
        if total == 0.0:
            return None
        return 1.0 - float(((y - predictions[0][index]) ** 2).sum()) / total

    def spell(
        self, series: pandas.Series, outcome: pandas.Series, ceiling: float
    ) -> numpy.ndarray | None:
        """Reads a numeric column as the target, when its moments allow it.

        R^2 is `1 - mean((y - x)^2) / var(y)`, and `mean((y - x)^2)` is at least
        both `(mean(y) - mean(x))^2` and `(sd(y) - sd(x))^2`; with
        `slack = sqrt(1 - ceiling)` the means and the standard deviations must
        each lie within `slack * sd(y)` of the target's.

        Args:
            series: The column.
            outcome: The target column; its encoding is `y`.
            ceiling: The echo ceiling.

        Returns:
            The values of a number with no missing values; None when the
            column cannot echo the target above `ceiling`.
        """
        del outcome
        numeric = pandas.api.types.is_numeric_dtype(
            series
        ) and not pandas.api.types.is_bool_dtype(series)
        if not numeric or series.isna().any():
            return None
        values = series.to_numpy(dtype="float64")
        spread = float(self.y.std())
        slack = math.sqrt(1.0 - ceiling) * spread
        if abs(float(values.mean() - self.y.mean())) > slack:
            return None
        if abs(float(values.std()) - spread) > slack:
            return None
        return values

    def echo(self, labels: numpy.ndarray, data: numpy.ndarray) -> numpy.ndarray:
        """Measures the unfitted R^2 of the column read as the target.

        Args:
            labels: Target versions, of shape (B, n).
            data: The column's values.

        Returns:
            A length-B array of `1 - sum((y - x)^2) / sum((y - mean(y))^2)`.
        """
        squares = ((labels - data[None, :]) ** 2).sum(axis=1)
        efficiency: numpy.ndarray = 1.0 - squares / self.total
        return efficiency

    def agree(self, index: numpy.ndarray, data: numpy.ndarray) -> float | None:
        """Measures the unfitted R^2 on a bootstrap sample of rows.

        Args:
            index: Positions of the sampled rows, with repeats.
            data: The column's values.

        Returns:
            The R^2 on the sample, or None for a constant sample.
        """
        y = self.y[index]
        total = float(((y - y.mean()) ** 2).sum())
        if total <= 0.0:
            return None
        return 1.0 - float(((y - data[index]) ** 2).sum()) / total
