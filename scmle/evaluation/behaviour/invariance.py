"""Invariance of a model's predictions (B1) and of its scoring paths (A7).

`Invariance` permutes what should not matter, one perturbation per column
kind: the values of an ID-like column (a numeric column of distinct whole
numbers, or a categorical column of distinct levels) or of a declared
irrelevant field among the rows, the order of the rows, and the order of
the columns. A row whose prediction moves under any of them is a flip; the
flip rate's Clopper-Pearson interval is held to `flips`
(plan/research/ml_testing.md section 2.2, B1).

`Differential` scores the evaluation rows through the native model, through
the model read back from its stored bytes, and one row at a time as a
server does; any row on which the paths disagree is a mismatch (section
2.1, A7).

`Change` says when two predictions of one row differ, by task: labels must
be equal, values must agree within a share of their spread. `Tally` holds
a count of failures to a bar the way the research's B1 and B3 rules read.
"""

import abc
from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
import logging
from typing import Any
from typing import ClassVar

import numpy
import pandas

from scmle.contracts import errors
from scmle.contracts import tasks
from scmle.evaluation import diagnostics
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Reading:
    """What one scoring path predicted for a set of rows.

    Attributes:
        labels: The predicted label or value of each row.
        scores: Class probabilities or values, one row each, None when the
            model gives no scores.
    """

    labels: numpy.ndarray
    scores: numpy.ndarray | None


class Change(abc.ABC):
    """When two predictions of the same row differ, for a task type.

    Every subclass names its tasks in `kinds` and registers under each;
    `Change.build` picks the subclass of a task.

    Attributes:
        kinds: The tasks the subclass compares.
        registry: Every subclass, by task.
        spread: The share of the base predictions' standard deviation two
            values may differ by and still agree (values only).
    """

    kinds: ClassVar[frozenset[tasks.Task]]
    registry: ClassVar[dict[tasks.Task, type["Change"]]] = {}

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Registers a subclass under each of its tasks.

        Args:
            **kwargs: Passed on to `object.__init_subclass__`.
        """
        super().__init_subclass__(**kwargs)
        for kind in cls.kinds:
            Change.registry[kind] = cls

    def __init__(self, spread: float) -> None:
        """Stores the tolerance on values.

        Args:
            spread: Share of the base predictions' standard deviation.
        """
        self.spread = spread

    @classmethod
    def covered(cls) -> frozenset[tasks.Task]:
        """The tasks some subclass compares.

        Returns:
            Every registered task.
        """
        return frozenset(Change.registry)

    @classmethod
    def build(cls, task: tasks.Task, spread: float) -> "Change":
        """The comparison of a task.

        Args:
            task: The task type (one of `covered`).
            spread: Share of the base predictions' standard deviation.

        Returns:
            An instance of the subclass registered for the task.
        """
        return Change.registry[task](spread)

    def read(self, estimator: Any, frame: pandas.DataFrame) -> Reading:
        """Scores rows.

        Args:
            estimator: The fitted model.
            frame: Rows to score.

        Returns:
            The predictions and, when the model gives them, the scores.
        """
        return Reading(
            labels=numpy.asarray(estimator.predict(frame)),
            scores=self.scores(estimator, frame),
        )

    @abc.abstractmethod
    def scores(
        self, estimator: Any, frame: pandas.DataFrame
    ) -> numpy.ndarray | None:
        """The model's continuous output for rows.

        Args:
            estimator: The fitted model.
            frame: Rows to score.

        Returns:
            One row of scores per input row, or None when there are none.
        """

    @abc.abstractmethod
    def differs(
        self, base: numpy.ndarray, other: numpy.ndarray
    ) -> numpy.ndarray:
        """Which rows' predictions differ.

        Args:
            base: Predictions of the unchanged path, one per row.
            other: Predictions of the changed path, aligned with `base`.

        Returns:
            A boolean per row.
        """


class Labels(Change):
    """Classification: a row differs when its predicted class changes."""

    kinds = diagnostics.CLASSIFICATION

    def scores(
        self, estimator: Any, frame: pandas.DataFrame
    ) -> numpy.ndarray | None:
        """The class probabilities, when the model gives them.

        Args:
            estimator: The fitted classifier.
            frame: Rows to score.

        Returns:
            The probabilities, or None without `predict_proba`.
        """
        if not hasattr(estimator, "predict_proba"):
            return None
        return numpy.asarray(estimator.predict_proba(frame), dtype=float)

    def differs(
        self, base: numpy.ndarray, other: numpy.ndarray
    ) -> numpy.ndarray:
        """Rows whose predicted class changed.

        Args:
            base: Unchanged predicted classes.
            other: Changed predicted classes.

        Returns:
            True where the classes are unequal.
        """
        return numpy.asarray(base != other, dtype=bool)


class Values(Change):
    """Regression: a row differs when its value moves beyond `spread`."""

    kinds = diagnostics.REGRESSION_ONLY

    def scores(
        self, estimator: Any, frame: pandas.DataFrame
    ) -> numpy.ndarray | None:
        """The predicted values as one column.

        Args:
            estimator: The fitted regressor.
            frame: Rows to score.

        Returns:
            The values, one row each.
        """
        values = numpy.asarray(estimator.predict(frame), dtype=float)
        return values.reshape(len(values), -1)

    def differs(
        self, base: numpy.ndarray, other: numpy.ndarray
    ) -> numpy.ndarray:
        """Rows whose value moved by more than `spread` deviations.

        Args:
            base: Unchanged predicted values.
            other: Changed predicted values.

        Returns:
            True where the move exceeds `spread` times the standard
            deviation of `base` (1 when `base` is constant).
        """
        first = numpy.asarray(base, dtype=float)
        scale = float(numpy.std(first)) or 1.0
        moved = numpy.abs(first - numpy.asarray(other, dtype=float))
        return moved > self.spread * scale


class Tally(probe.Probe):
    """A test that counts failing cases and holds the share to a bar.

    The research's B1 and B3 rules fail a model unless its interval clears
    the bar, while the shared `verdict.Ceiling` and `verdict.Floor` fail
    only when the interval lies wholly past it. `judge` keeps both: fail
    when the interval lies past the bar, pass only when it lies wholly on
    the passing side, and unassessable (never pass) when it straddles it.
    An intermediate base: it declares no ids, so it is not registered.
    """

    def judge(
        self,
        count: int,
        trials: int,
        threshold: verdict.Threshold,
        detail: Mapping[str, object],
        level: float = probe.LEVEL,
    ) -> verdict.Verdict:
        """Holds a count's Clopper-Pearson interval to a bar.

        Args:
            count: Cases counted (failures for a ceiling, passes for a
                floor).
            trials: Cases in all.
            threshold: The named bar.
            detail: Test-specific numbers.
            level: Confidence level of the interval.

        Returns:
            Fail when the interval lies past the bar, pass when it lies
            wholly on the passing side, else unassessable; unassessable
            when there are no cases.
        """
        if trials == 0:
            return self.refuse("no cases to count", detail)
        interval = probe.Interval.exact(count, trials, level)
        if interval.low is None or interval.high is None:
            raise errors.ScmleError("an exact interval came without bounds")
        low, high = float(interval.low), float(interval.high)
        if threshold.breached(low, high):
            status = verdict.Status.FAIL
        elif threshold.breached(low, low) or threshold.breached(high, high):
            return self.issue(
                verdict.Status.UNASSESSABLE,
                statistic=interval.estimate,
                low=low,
                high=high,
                threshold=threshold,
                reason=f"the interval ({low:.4f}, {high:.4f}) straddles "
                f"{threshold.name} = {threshold.value}; more cases decide it",
                detail=detail,
            )
        else:
            status = verdict.Status.PASS
        return self.issue(
            status,
            statistic=interval.estimate,
            low=low,
            high=high,
            threshold=threshold,
            detail=detail,
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Perturbed:
    """A perturbed copy of the evaluation rows.

    Attributes:
        frame: The perturbed rows.
        order: Position in the original rows of each perturbed row.
    """

    frame: pandas.DataFrame
    order: numpy.ndarray


class Perturbation(abc.ABC):
    """One label-preserving change of the evaluation rows.

    Attributes:
        label: Its key in a verdict's detail.
    """

    label: str

    @abc.abstractmethod
    def apply(
        self, features: pandas.DataFrame, rng: numpy.random.Generator
    ) -> Perturbed:
        """Builds the perturbed copy.

        Args:
            features: The evaluation rows (not modified).
            rng: Source of randomness.

        Returns:
            The copy and where each of its rows came from.
        """


class Rows(Perturbation):
    """Reorders the rows at random: a row's prediction is its own."""

    label = "rows"

    def apply(
        self, features: pandas.DataFrame, rng: numpy.random.Generator
    ) -> Perturbed:
        """Shuffles the rows.

        Args:
            features: The evaluation rows.
            rng: Source of randomness.

        Returns:
            The shuffled rows and the permutation.
        """
        order = rng.permutation(len(features))
        frame = features.iloc[order].reset_index(drop=True)
        return Perturbed(frame=frame, order=order)


class Columns(Perturbation):
    """Reverses the column order: columns are read by name, not place."""

    label = "columns"

    def apply(
        self,
        features: pandas.DataFrame,
        rng: numpy.random.Generator,  # noqa: ARG002 -- Perturbation.apply
    ) -> Perturbed:
        """Reverses the columns.

        Args:
            features: The evaluation rows.
            rng: Unused; the reversal is fixed.

        Returns:
            The rows with their columns reversed.
        """
        frame = features[list(reversed(features.columns))]
        return Perturbed(frame=frame, order=numpy.arange(len(features)))


class Shuffle(Perturbation):
    """Permutes one column's values among the rows.

    Attributes:
        column: The ID-like or declared irrelevant column.
        label: "shuffle" and the column name.
    """

    def __init__(self, column: str) -> None:
        """Stores the column.

        Args:
            column: The column to permute.
        """
        self.column = column
        self.label = f"shuffle {column}"

    def apply(
        self, features: pandas.DataFrame, rng: numpy.random.Generator
    ) -> Perturbed:
        """Permutes the column.

        Args:
            features: The evaluation rows.
            rng: Source of randomness.

        Returns:
            The rows with the column's values permuted.
        """
        frame = features.copy()
        values = frame[self.column].to_numpy()
        frame[self.column] = values[rng.permutation(len(values))]
        return Perturbed(frame=frame, order=numpy.arange(len(features)))


class Invariance(Tally):
    """B1: predictions must not move under label-preserving perturbations.

    Catalogue id B1 of plan/research/ml_testing.md section 2.2, after
    CheckList's invariance tests [5] and the ML testing survey [1]. The
    perturbations are the row order, the column order, and `copies`
    permutations of each ID-like column (numeric distinct whole numbers or
    categorical distinct levels over at least `unique` of the rows) and of
    each declared irrelevant field. A model that refuses a perturbed copy
    (raises, as scikit-learn does on reordered named columns) is listed in
    `refused`, not counted as a flip: refusing is not mispredicting.

    Attributes:
        flips: Ceiling on the share of rows whose prediction moves, 0.01
            (the research's default for B1). The research fails a model
            whose Clopper-Pearson upper bound exceeds it; here that bound
            must clear it to pass, a lower bound above it fails, and the
            zone between is unassessable. With no flip, 369 evaluation rows
            are the fewest whose upper bound clears 0.01.
        unique: Share of rows a column's distinct values must cover to be
            ID-like, 0.95: a primary key repeats no value, while a genuine
            integer feature (a count, an age) repeats values once the rows
            outnumber its range; one repeat in twenty rows is allowed for
            keys of rows joined from several sources.
        span: Most a numeric ID-like column's range may exceed its number
            of distinct values, 10 times: an evaluation split holding at
            least a tenth of the rows keyed by consecutive whole numbers
            spans at most ten times its row count, while n whole-number
            measurements drawn from a range R repeat about n^2 / (2R) times
            (the birthday bound), so a measured quantity (an amount, a
            timestamp in seconds) distinct on 95% of rows needs R >= 10n
            and is not taken for a key.
        copies: Permutations per permuted column, 2: one permutation misses
            a reliant row only when it swaps in a value giving the same
            prediction, and two independent permutations square that
            chance.
        spread: For regression, a value moves when it changes by more than
            0.05 standard deviations of the predictions, which moves a row
            about 2 percentile points at the median of a normal spread.
        irrelevant: Declared non-causal fields to permute as well.
    """

    name = "invariance"
    ids = ("B1",)
    axis = verdict.Axis.BEHAVIOUR
    cost = verdict.Cost.CHEAP
    citations = ("[5]", "[1]")
    tasks = Change.covered()
    passes = 4.0
    units = 4
    flips: ClassVar[float] = 0.01
    unique: ClassVar[float] = 0.95
    span: ClassVar[float] = 10.0
    copies: ClassVar[int] = 2
    spread: ClassVar[float] = 0.05

    def __init__(self, irrelevant: Sequence[str] = ()) -> None:
        """Stores the declared irrelevant fields.

        Args:
            irrelevant: Columns the outcome does not depend on.
        """
        self.irrelevant = tuple(irrelevant)

    def identifiers(self, inputs: diagnostics.Input) -> tuple[str, ...]:
        """The ID-like feature columns of the evaluation rows.

        Args:
            inputs: The evaluation rows and their feature plan.

        Returns:
            Numeric columns of distinct whole numbers whose range is at
            most `span` times their distinct count, and categorical
            columns of distinct levels, each over `unique` of the rows.
        """
        features = inputs.features
        found = []
        for column in (*inputs.plan.numeric, *inputs.plan.categorical):
            if column not in features.columns:
                continue
            values = features[column].dropna()
            distinct = values.nunique()
            if distinct == 0 or distinct < self.unique * len(features):
                continue
            if column in inputs.plan.numeric and not self.keyed(
                values, distinct
            ):
                continue
            found.append(column)
        return tuple(found)

    def keyed(self, values: pandas.Series, distinct: int) -> bool:
        """Whether a numeric column's values read as a row key.

        Args:
            values: The column's non-missing values.
            distinct: Their number of distinct values.

        Returns:
            True for whole numbers whose range is at most `span` times
            `distinct`.
        """
        if not pandas.api.types.is_numeric_dtype(values):
            return False
        numbers = values.to_numpy(dtype=float)
        if not bool(numpy.all(numpy.mod(numbers, 1) == 0)):
            return False
        width = float(numbers.max() - numbers.min()) + 1.0
        return width <= self.span * distinct

    def perturbations(
        self, inputs: diagnostics.Input
    ) -> tuple[Perturbation, ...]:
        """Every perturbation this run applies.

        Args:
            inputs: The evaluation rows and their feature plan.

        Returns:
            Row order, column order (with two or more columns), then
            `copies` permutations of each ID-like and irrelevant column.
        """
        columns = inputs.features.columns
        permuted = dict.fromkeys([*self.identifiers(inputs), *self.irrelevant])
        shuffles = [
            Shuffle(column) for column in permuted if column in columns
        ] * self.copies
        fixed: list[Perturbation] = [Rows()]
        if len(columns) > 1:
            fixed.append(Columns())
        return (*fixed, *shuffles)

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Applies every perturbation and counts the rows that flip.

        Args:
            inputs: The fitted model and evaluation rows.

        Returns:
            The verdict on the flip rate against `flips`; truncated when
            the deadline cuts the perturbations short.
        """
        missing = [c for c in self.irrelevant if c not in inputs.features]
        if missing:
            return self.refuse(f"declared irrelevant columns absent: {missing}")
        change = Change.build(inputs.task, self.spread)
        rng = numpy.random.default_rng(inputs.seed)
        base = numpy.asarray(inputs.estimator.predict(inputs.features))
        flipped = numpy.zeros(len(base), dtype=bool)
        planned = self.perturbations(inputs)
        counts: dict[str, int] = {}
        refused: list[str] = []
        for done, perturbation in enumerate(planned):
            detail = {"flips": counts, "refused": refused}
            share = float(flipped.mean()) if len(base) else None
            cut = self.cutoff(
                inputs,
                done=done,
                planned=len(planned),
                statistic=share,
                detail=detail,
            )
            if cut is not None:
                return cut
            shown = perturbation.apply(inputs.features, rng)
            try:
                other = numpy.asarray(inputs.estimator.predict(shown.frame))
            except Exception:  # noqa: BLE001 # handled: a refused copy is listed
                logger.debug("model refused the %s copy", perturbation.label)
                refused.append(perturbation.label)
                continue
            restored = numpy.empty_like(other)
            restored[shown.order] = other
            moved = change.differs(base, restored)
            flipped |= moved
            counts[perturbation.label] = counts.get(
                perturbation.label, 0
            ) + int(moved.sum())
        detail = {
            "flips": counts,
            "refused": refused,
            "perturbations": len(planned),
            "rows": len(base),
        }
        if len(refused) == len(planned):
            return self.refuse("the model refused every perturbed copy", detail)
        return self.judge(
            int(flipped.sum()),
            len(base),
            verdict.Ceiling(name="flips", value=self.flips),
            detail,
        )


class Differential(probe.Probe):
    """A7: every scoring path must predict what the native model predicts.

    Catalogue id A7 of plan/research/ml_testing.md section 2.1, after the
    differential testing of DeepXplore [34] and the ML testing survey [1].
    Two paths are compared with the native model on the evaluation rows:
    the model read back from the bytes a bundle stores (a joblib round
    trip) on every row, and scoring one row at a time, as a server does, on
    `served` of them. A row mismatches when its predicted label changes or
    any score moves by more than `tolerance` relative. The check is
    deterministic, so its bar is exact: no mismatch passes (section 0).

    Attributes:
        mismatches: Ceiling on the share of mismatched rows, 0 (an exact
            check: every planted path difference must be caught).
        tolerance: Relative difference two scores may show and still agree,
            1e-6 (the research's value): a path in float32 (unit roundoff
            6e-8) agrees, a path in float16 (unit roundoff 5e-4) does not.
        served: Rows scored one at a time, 50: each is one call, so the
            cost stays within a cheap budget, and a fault on a share p of
            rows escapes all 50 with chance (1 - p)^50, 0.08 at p = 0.05.
    """

    name = "differential"
    ids = ("A7",)
    axis = verdict.Axis.CORRECTNESS
    cost = verdict.Cost.CHEAP
    citations = ("[34]", "[1]")
    tasks = Change.covered()
    passes = 3.0
    units = 2
    mismatches: ClassVar[float] = 0.0
    tolerance: ClassVar[float] = 1e-6
    served: ClassVar[int] = 50

    def compare(
        self, change: Change, native: Reading, other: Reading
    ) -> tuple[numpy.ndarray, float]:
        """Which rows two scoring paths disagree on.

        Args:
            change: The task's comparison.
            native: The native model's reading.
            other: The other path's reading of the same rows.

        Returns:
            A boolean per row, and the largest relative score difference.
        """
        found = change.differs(native.labels, other.labels)
        largest = 0.0
        if native.scores is not None and other.scores is not None:
            gap = numpy.abs(native.scores - other.scores)
            relative = gap / numpy.maximum(numpy.abs(native.scores), 1.0)
            found |= (relative > self.tolerance).any(axis=1)
            largest = float(relative.max()) if relative.size else 0.0
        return found, largest

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Scores the rows through every path and counts mismatches.

        Args:
            inputs: The fitted model and evaluation rows.

        Returns:
            The exact verdict against `mismatches`; truncated when the
            deadline cuts the one-row scoring short.
        """
        change = Change.build(inputs.task, self.tolerance)
        estimator, features = inputs.estimator, inputs.features
        native = change.read(estimator, features)
        try:
            copy = probe.Stored(estimator=estimator).reload()
        except Exception as error:  # noqa: BLE001 # handled: unassessable
            return self.refuse(
                f"the model cannot be stored ({type(error).__name__})"
            )
        stored, largest = self.compare(
            change, native, change.read(copy, features)
        )
        rng = numpy.random.default_rng(inputs.seed)
        count = min(self.served, len(features))
        picked = numpy.sort(rng.choice(len(features), count, replace=False))
        served = numpy.zeros(count, dtype=bool)
        for done, position in enumerate(picked):
            detail = {"stored": int(stored.sum()), "largest": largest}
            cut = self.cutoff(
                inputs, done=done + 1, planned=count + 1, detail=detail
            )
            if cut is not None:
                return cut
            row = features.iloc[[int(position)]]
            single = Reading(
                labels=native.labels[[position]],
                scores=None
                if native.scores is None
                else native.scores[[position]],
            )
            moved, gap = self.compare(change, single, change.read(copy, row))
            served[done] = bool(moved[0])
            largest = max(largest, gap)
        failures = int(stored.sum()) + int(served.sum())
        trials = len(stored) + count
        share = failures / trials if trials else 0.0
        bound = probe.Interval.exact(failures, trials)
        detail = {
            "stored": int(stored.sum()),
            "served": int(served.sum()),
            "rows": len(stored),
            "single": count,
            "largest": largest,
            "upper": bound.high,
        }
        logger.info("differential: %d of %d rows mismatched", failures, trials)
        return self.decide(
            probe.Interval(estimate=share, low=share, high=share),
            verdict.Ceiling(name="mismatches", value=self.mismatches),
            detail,
        )
