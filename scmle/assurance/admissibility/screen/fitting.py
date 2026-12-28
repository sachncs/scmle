"""Cross-fitted single-column skill: the basis, the folds and the bounds.

A ridge smoother of the outcome on one column's basis is fitted out of fold;
its held-out AUC or R^2 is the skill statistic the permutations re-evaluate.
"""

import collections
from collections.abc import Iterator
from collections.abc import Sequence
import dataclasses
import logging
import math
from typing import Self

import numpy
import pandas
from scipy import stats

from scmle.assurance.admissibility import leakage
from scmle.assurance.admissibility.screen.settings import BINARY_CLASSES
from scmle.assurance.admissibility.screen.settings import HELD
from scmle.assurance.admissibility.screen.settings import KNOTS
from scmle.assurance.admissibility.screen.settings import RIDGE
from scmle.assurance.admissibility.screen.settings import Statistic
from scmle.assurance.admissibility.screen.settings import WORD
from scmle.contracts import errors

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Column:
    """One candidate column and the designs the smoother reads from it.

    Attributes:
        series: The column (or a pair spelled as one).
    """

    series: pandas.Series

    def basis(self, knots: int = KNOTS) -> numpy.ndarray:
        """Builds the design matrix of one column for the cross-fitted smoother.

        A numeric column with more than `knots` distinct values becomes a
        continuous piecewise-linear basis (hat functions) on its distinct
        quantiles, so a smooth or linear dependence is representable, plus an
        indicator for missing values. A column with few values, or any other
        column, gets one indicator per level (the `leakage.MAX_LEVELS` most
        frequent, the rest pooled) and one for missing values. Empty indicator
        columns are dropped, so the result may have a single column (a constant
        column), which carries no information.

        Args:
            knots: Number of quantile intervals of the piecewise-linear basis; a
                numeric column with at most this many distinct values gets
                indicators instead.

        Returns:
            A float64 array with one row per entry of `series` and one column
            per retained basis function or indicator.
        """
        series = self.series
        if pandas.api.types.is_datetime64_any_dtype(series):
            series = (series - series.min()) / pandas.Timedelta(days=1)
        numeric = pandas.api.types.is_numeric_dtype(
            series
        ) and not pandas.api.types.is_bool_dtype(series)
        direct = Column(series=series).spelled() if knots == KNOTS else None
        if direct is not None:
            return direct
        if numeric:
            values = series.to_numpy(dtype="float64")
            absent = numpy.isnan(values)
            finite = values[~absent]
            if len(numpy.unique(finite)) > knots:
                cuts = numpy.unique(
                    numpy.quantile(finite, numpy.linspace(0, 1, knots + 1))
                )
                where = numpy.clip(
                    numpy.searchsorted(cuts, values, "right") - 1, 0, None
                )
                where = numpy.minimum(where, len(cuts) - 2)
                width = cuts[where + 1] - cuts[where]
                weight = numpy.where(
                    absent, 0.0, (values - cuts[where]) / width
                )
                weight = numpy.clip(weight, 0.0, 1.0)
                phi = numpy.zeros((len(values), len(cuts) + 1))
                rows = numpy.arange(len(values))
                live = ~absent
                phi[rows[live], where[live]] = 1.0 - weight[live]
                phi[rows[live], where[live] + 1] = weight[live]
                phi[absent, -1] = 1.0
                return phi[:, phi.any(axis=0)]
            raw = numpy.where(absent, numpy.nan, values)
            labels = pandas.Series(raw).astype("object")
        else:
            labels = series.reset_index(drop=True).astype("object")
        labels = labels.where(labels.notna(), "<missing>").astype(str)
        top = labels.value_counts().index[: leakage.MAX_LEVELS]
        pooled = labels.where(labels.isin(top), "<other>")
        levels = pandas.get_dummies(pooled).to_numpy(dtype="float64")
        if labels.nunique() <= leakage.MAX_LEVELS:
            return levels
        return numpy.hstack([levels, Column(series=labels).words()])

    @staticmethod
    def indicators(words: Sequence[str], where: numpy.ndarray) -> numpy.ndarray:
        """One indicator per level of a column, in the levels' sorted order.

        What `basis` builds through the text when no level is pooled: one
        column per distinct text, in sorted order. Built from each row's level
        directly, without writing every row as text.

        Args:
            words: The distinct text of each level, all different.
            where: Each row's level, an index into `words`.

        Returns:
            A float64 array of shape (n, levels).
        """
        rank = numpy.empty(len(words), dtype="int64")
        rank[sorted(range(len(words)), key=words.__getitem__)] = numpy.arange(
            len(words)
        )
        phi = numpy.zeros((len(where), len(words)))
        phi[numpy.arange(len(where)), rank[where]] = 1.0
        return phi

    def spelled(self) -> numpy.ndarray | None:
        """The indicators of a numeric column with few values, or of text.

        A numeric column with at most `KNOTS` values gets one column per value
        written as a float, and `<missing>` for a gap; a negative zero, whose
        text differs from zero's, is left to `basis`. A text column whose
        values are all strings, with no gap, gets one per value while there are
        at most `leakage.MAX_LEVELS` of them. Either is what `basis` builds
        through the text, since no level is pooled.

        Returns:
            The indicators, or None when `basis` must build them itself.
        """
        series = self.series
        numeric = pandas.api.types.is_numeric_dtype(
            series
        ) and not pandas.api.types.is_bool_dtype(series)
        if numeric:
            values = series.to_numpy(dtype="float64")
            absent = numpy.isnan(values)
            finite = values[~absent]
            if numpy.any((finite == 0.0) & numpy.signbit(finite)):
                return None
            uniques, codes = numpy.unique(finite, return_inverse=True)
            if len(uniques) > KNOTS:
                return None
            words = [str(float(value)) for value in uniques]
            where = numpy.full(len(values), len(words), dtype="int64")
            where[~absent] = codes
            if absent.any():
                words.append("<missing>")
            return Column.indicators(words, where)
        if series.dtype != object and not isinstance(
            series.dtype, pandas.StringDtype
        ):
            return None
        codes, uniques = pandas.factorize(series, use_na_sentinel=False)
        if len(uniques) > leakage.MAX_LEVELS or not all(
            isinstance(value, str) for value in uniques
        ):
            return None
        return Column.indicators(list(uniques), codes)

    def line(self, knots: int = KNOTS) -> numpy.ndarray | None:
        """Builds the linear design of an ordered column: its value, its gaps.

        The reading any model of one ordered column can make, ranking rows
        by the value, with none of the smoother's knots to fit
        (`hypotheses.reading` gives it to a skill suspect when it scores
        higher). A gap is filled with the mean of the recorded values and
        marked by an indicator column.

        Args:
            knots: As for `basis`: a column with at most this many distinct
                values gets indicators there, so it has no line here.

        Returns:
            A float64 array of shape (n, 1), or (n, 2) with gaps; None for a
            column that is not numeric or a date, or has few distinct values.
        """
        series = self.series
        if pandas.api.types.is_datetime64_any_dtype(series):
            series = (series - series.min()) / pandas.Timedelta(days=1)
        numeric = pandas.api.types.is_numeric_dtype(
            series
        ) and not pandas.api.types.is_bool_dtype(series)
        if not numeric:
            return None
        values = series.to_numpy(dtype="float64")
        absent = numpy.isnan(values)
        if len(numpy.unique(values[~absent])) <= knots:
            return None
        filled = numpy.where(absent, values[~absent].mean(), values)
        if not absent.any():
            return filled[:, None]
        return numpy.column_stack([filled, absent.astype("float64")])

    def words(self) -> numpy.ndarray:
        """Marks the commonest words of free text, one indicator per word.

        Text with more distinct values than `leakage.MAX_LEVELS` pools most
        rows into one level, so a target written into a sentence ("customer
        closed the account") is invisible to level indicators; the words carry
        it.

        Returns:
            A float64 array with one row per entry and one column for each of
            the `leakage.MAX_LEVELS` words found in the most rows (case folded),
            1.0 where the row holds the word.
        """
        held = [set(WORD.findall(text.lower())) for text in self.series]
        counts = collections.Counter(w for row in held for w in row)
        top = [pair[0] for pair in counts.most_common(leakage.MAX_LEVELS)]
        return numpy.array([[w in row for w in top] for row in held], "float64")


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Strata:
    """The permutation stratum of each row.

    Attributes:
        labels: An int64 stratum label per row.
    """

    labels: numpy.ndarray

    @classmethod
    def assign(
        cls, n: int, groups: numpy.ndarray | None, block: int | None
    ) -> Self:
        """Assigns each row its permutation stratum: group, time block, or one.

        Args:
            n: Number of rows.
            groups: Group label per row, or None. Takes precedence.
            block: Consecutive rows per time block, or None.

        Returns:
            The strata. All zeros when neither `groups` nor `block` is
            given.
        """
        if groups is not None:
            codes = pandas.factorize(pandas.Series(groups).astype(str))[0]
            return cls(labels=codes.astype("int64"))
        if block is not None:
            return cls(labels=(numpy.arange(n) // block).astype("int64"))
        return cls(labels=numpy.zeros(n, dtype="int64"))

    def permute(self, count: int, rng: numpy.random.Generator) -> numpy.ndarray:
        """Draws `count` permutations of the rows, each within its stratum.

        Entry `p[b, i]` of the result is the position whose outcome row `i`
        receives in permutation `b`, so `y[p[b]]` is the outcome permuted
        within strata.

        Args:
            count: Number of permutations to draw.
            rng: Random generator.

        Returns:
            An integer array of shape (count, n), one permutation per row.
        """
        strata = self.labels
        n = len(strata)
        base = numpy.argsort(strata, kind="stable")
        keys = rng.random((count, n)) + strata[None, :]
        order = numpy.argsort(keys, axis=1)
        out = numpy.empty_like(order)
        out[:, base] = order
        return out


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Folds:
    """The held-out rows of each cross-fitting fold.

    Attributes:
        tests: Held-out row positions of each fold; together they cover
            every row once.
    """

    tests: Sequence[numpy.ndarray]

    def fit(self, values: numpy.ndarray, phi: numpy.ndarray) -> numpy.ndarray:
        """Out-of-fold ridge fits of each row of `values` on the design `phi`.

        The fit is linear in `values` for fixed `phi` and folds, so a batch
        of permuted outcomes is fitted with matrix products. It is centred
        at the training mean and ridge-penalised by `RIDGE`, which keeps a
        level seen in few training rows near the mean.

        Args:
            values: Array of shape (B, n): B versions of a 0/1 indicator or
                of a continuous outcome.
            phi: Design of shape (n, p).

        Returns:
            Array of shape (B, n) of predictions for rows of each held-out
            fold; a row in no test fold is left uninitialised, so the folds
            must cover every row.
        """
        n, p = phi.shape
        cross = values @ phi
        sums = values.sum(axis=1)
        gram = phi.T @ phi
        cols = phi.sum(axis=0)
        out = numpy.empty_like(values)
        for test in self.tests:
            part = values[:, test]
            design = phi[test]
            size = n - len(test)
            mean = (sums - part.sum(axis=1)) / size
            inner = gram - design.T @ design + RIDGE * numpy.eye(p)
            kept = cols - design.sum(axis=0)
            moment = cross - part @ design - mean[:, None] * kept[None, :]
            beta = numpy.linalg.solve(inner, moment.T).T
            out[:, test] = mean[:, None] + beta @ design.T
        return out

    def concordance(
        self, score: numpy.ndarray, positive: numpy.ndarray
    ) -> tuple[numpy.ndarray, numpy.ndarray]:
        """Counts concordant pairs and pairs, per row, within folds only.

        Pairs are formed inside each held-out fold, never across folds.
        Across folds a row's prediction was made without its own label but
        with the labels of the rows of the other fold, which orders
        same-level rows of different folds against their labels and biases
        a pooled AUC downward. Ties count one half.

        Args:
            score: Array of shape (B, n): B versions of the out-of-fold
                scores.
            positive: Boolean array of shape (B, n) marking the positive
                class in each version.

        Returns:
            A pair of float arrays of length B: for each version, the number
            of concordant (positive, negative) pairs, ties counting one
            half, and the number of such pairs, summed over the folds.
        """
        wins = numpy.zeros(score.shape[0])
        pairs = numpy.zeros(score.shape[0])
        for test in self.tests:
            flags = positive[:, test]
            ones = flags.sum(axis=1)
            zeros = len(test) - ones
            ranks = stats.rankdata(score[:, test], axis=1)
            wins += (ranks * flags).sum(axis=1) - ones * (ones + 1) / 2.0
            pairs += ones * zeros
        return wins, pairs

    def aucs(
        self, score: numpy.ndarray, positive: numpy.ndarray
    ) -> numpy.ndarray:
        """Computes the within-fold ROC AUC of each version of the scores.

        Args:
            score: Array of shape (B, n) of out-of-fold scores.
            positive: Boolean array of shape (B, n) marking the positive
                class.

        Returns:
            A length-B array of AUC values; NaN where no fold has both
            classes.
        """
        wins, pairs = self.concordance(score, positive)
        with numpy.errstate(invalid="ignore", divide="ignore"):
            auc: numpy.ndarray = wins / pairs
        return auc


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Bootstrap:
    """Resampled rows, or whole groups when the rows have groups.

    Attributes:
        rows: Number of rows.
        groups: Group label per row, or None.
    """

    rows: int
    groups: numpy.ndarray | None = None

    def draws(
        self, count: int, rng: numpy.random.Generator
    ) -> Iterator[numpy.ndarray]:
        """Yields the row positions of each bootstrap draw, with repeats.

        Args:
            count: Number of draws.
            rng: Random generator.

        Yields:
            The sampled positions of one draw: `rows` rows with replacement,
            or as many groups as there are, each with all its rows.
        """
        groups = self.groups
        members = (
            [numpy.flatnonzero(groups == g) for g in pandas.unique(groups)]
            if groups is not None
            else None
        )
        for draw in range(count):
            del draw
            if members is not None:
                picks = rng.integers(0, len(members), size=len(members))
                yield numpy.concatenate([members[i] for i in picks])
            else:
                yield rng.integers(0, self.rows, size=self.rows)

    def temper(
        self,
        problem: "Problem",
        phi: numpy.ndarray,
        cfg: leakage.Config,
        rng: numpy.random.Generator,
    ) -> float:
        """One-sided lower confidence bound of the skill by bootstrap.

        Rows are resampled, or whole groups when `groups` is given, and the
        out-of-fold predictions stay attached to their rows and folds. Draws
        whose skill cannot be computed (see `Problem.replicate`) are skipped;
        with none left the bound is -inf.

        Args:
            problem: The outcome and folds.
            phi: Design of the column, of shape (n, p).
            cfg: Settings (`bootstrap`, `confidence`).
            rng: Random generator.

        Returns:
            The `1 - confidence` quantile of the bootstrap skills, or -inf.
        """
        predictions = problem.predict(phi)
        owner = problem.owners()
        values = []
        for index in self.draws(cfg.bootstrap, rng):
            value = problem.replicate(predictions, index, owner)
            if value is not None:
                values.append(value)
        if not values:
            return -math.inf
        return float(numpy.quantile(values, 1.0 - cfg.confidence))

    def margin(
        self,
        problem: "Problem",
        mine: Sequence[numpy.ndarray],
        theirs: Sequence[numpy.ndarray],
        cfg: leakage.Config,
        rng: numpy.random.Generator,
    ) -> float:
        """One-sided lower confidence bound of one skill over another, paired.

        Both sets of out-of-fold predictions are scored on the same
        bootstrap rows (whole groups when given), so the noise the two share
        cancels: a column and its companion measured on a small table (iris
        petal width and length) differ by less than either's own bound.

        Args:
            problem: The outcome and folds.
            mine: Output of `Problem.predict` for one design.
            theirs: Output of `Problem.predict` (or a stack of the same form)
                for the other.
            cfg: Settings (`bootstrap`, `confidence`).
            rng: Random generator.

        Returns:
            The `1 - confidence` quantile of the skill differences, or -inf
            when no draw can be scored.
        """
        owner = problem.owners()
        values = []
        for index in self.draws(cfg.bootstrap, rng):
            one = problem.replicate(mine, index, owner)
            other = problem.replicate(theirs, index, owner)
            if one is not None and other is not None:
                values.append(one - other)
        if not values:
            return -math.inf
        return float(numpy.quantile(values, 1.0 - cfg.confidence))


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Problem:
    """The outcome, task and folds shared by every column's test.

    Attributes:
        y: Class codes or floats.
        task: `classification` or `regression`.
        classes: Number of classes (0 for regression).
        splits: Cross-fitting folds.
        total: Total sum of squares of a continuous outcome (0.0 for
            a classification).
    """

    y: numpy.ndarray
    task: str
    classes: int
    splits: leakage.Splits
    total: float

    @classmethod
    def form(
        cls,
        target: pandas.Series,
        task: str,
        cfg: leakage.Config,
        groups: numpy.ndarray | None,
        block: int | None,
    ) -> Self:
        """Encodes the outcome and fixes the folds.

        The folds do not depend on the outcome: fixed before permuting, they
        keep the observed statistic and the permuted ones the same function
        of the data, which the exact p-value needs.

        Args:
            target: The outcome.
            task: `classification` or `regression`.
            cfg: Settings (`folds`, `run_seed`).
            groups: Group label per row, or None.
            block: Consecutive rows per time block, or None.

        Returns:
            The encoded outcome with its folds.

        Raises:
            ValueError: If a regression target is constant, or the outcome
                is rejected by `leakage.Target.vectorize` (missing values,
                fewer than two classes, or an unknown task).
        """
        y = leakage.Target.named(task).vectorize(target)
        splits = leakage.Blocks(groups=groups, block=block).carve(
            numpy.zeros(len(y)), leakage.Continuous(), cfg.folds, cfg.seed
        )
        total = (
            float(((y - y.mean()) ** 2).sum()) if task == "regression" else 0.0
        )
        if task == "regression" and total == 0.0:
            logger.debug("a constant regression target is refused")
            raise errors.InputError("a constant target has no R^2")
        classes = int(y.max()) + 1 if task == "classification" else 0
        return cls(y=y, task=task, classes=classes, splits=splits, total=total)

    @staticmethod
    def enough(y: numpy.ndarray, task: str) -> bool:
        """Decides whether the screen's tests can be formed at all.

        A cross-fitted skill needs, for every class, one row held out while
        another of its class is in the training folds: two rows a class.
        Fewer rows per class than folds (a fraud table with a handful of
        positives), or fewer rows than `min_rows` (a wide table of a hundred
        samples), lowers power, not size: each permutation p-value stays
        exact, a column below its ceiling cannot be a suspect however many
        rows there are, and the probe states which plants such rows hide.
        So a small table is screened, and `scan` notes the low power, rather
        than left unchecked.

        Args:
            y: The encoded target.
            task: `classification` or `regression`.

        Returns:
            False for classification with a class of fewer than two rows;
            True otherwise.
        """
        if task == "classification":
            return int(numpy.min(numpy.bincount(y))) >= HELD
        return True

    @property
    def folds(self) -> Folds:
        """The held-out rows of each fold."""
        return Folds(tests=[split[1] for split in self.splits])

    @property
    def wanted(self) -> Sequence[int]:
        """The scored classes: class 1 when binary, otherwise every class."""
        if self.classes == BINARY_CLASSES:
            return [1]
        return range(self.classes)

    def quantify(self, phi: numpy.ndarray) -> Statistic:
        """Builds the skill statistic of a column for permuted outcomes.

        Args:
            phi: Design of the column, of shape (n, p).

        Returns:
            A function mapping an array of shape (B, n) of outcome versions
            to a length-B array of skills: R^2 for regression, otherwise the
            within-fold AUC of class 1 when binary or its macro one-vs-rest
            average.
        """
        folds = self.folds

        def compute(labels: numpy.ndarray) -> numpy.ndarray:
            if self.task == "regression":
                pred = folds.fit(labels, phi)
                squares = ((labels - pred) ** 2).sum(axis=1)
                skill: numpy.ndarray = 1.0 - squares / self.total
                return skill
            scores = []
            for k in self.wanted:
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
            The bound; infinity for a regression (no tie bound is formed)
            and NaN when some scored class has no pair in any fold, as
            `Folds.aucs`.
        """
        if self.task == "regression":
            return math.inf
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

    def predict(self, phi: numpy.ndarray) -> list[numpy.ndarray]:
        """Out-of-fold predictions of the observed outcome.

        One array per scored target: the outcome for a regression, the
        indicator of each class for a classification (class 1 only when
        binary).

        Args:
            phi: Design of the column, of shape (n, p).

        Returns:
            A list of arrays of length n, one per scored target.
        """
        y, folds = self.y, self.folds
        if self.task == "regression":
            return [folds.fit(y[None, :], phi)[0]]
        return [
            folds.fit((y == k)[None, :].astype("float64"), phi)[0]
            for k in self.wanted
        ]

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
            The skill on the sample, or None when it cannot be computed: a
            constant regression sample, or a classification sample in which,
            for some scored class, no fold holds both a positive and a
            negative row.
        """
        y = self.y[index]
        if self.task == "regression":
            total = float(((y - y.mean()) ** 2).sum())
            if total == 0.0:
                return None
            return 1.0 - float(((y - predictions[0][index]) ** 2).sum()) / total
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

    def owners(self) -> numpy.ndarray:
        """The fold number of each row.

        Returns:
            An int64 array: row `i` is held out in fold `owners()[i]`.
        """
        owner = numpy.empty(len(self.y), dtype="int64")
        for number, split in enumerate(self.splits):
            owner[split[1]] = number
        return owner
