"""Decision-threshold optimization for binary classifiers.

The threshold is chosen on out-of-fold validation probabilities against an
explicit objective, then frozen into `Classifier`; the test set is
never consulted.
"""

import abc
from collections.abc import Callable
from collections.abc import Sequence
import dataclasses
import logging
from typing import Any
from typing import cast
from typing import ClassVar
from typing import Self

import numpy
import pandas
from sklearn import base

logger = logging.getLogger(__name__)

GRID = tuple(round(0.01 * step, 2) for step in range(1, 100))


class Objective(abc.ABC):
    """A score to maximize when choosing the decision threshold.

    Each subclass is registered under its `name` when it is defined.

    Attributes:
        name: Name used in `Threshold.objective`.
        kinds: Objective class registered under each name.
    """

    name: ClassVar[str]
    kinds: ClassVar[dict[str, type["Objective"]]] = {}

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Registers the subclass under its name.

        Args:
            **kwargs: Passed on to the parent hook.
        """
        super().__init_subclass__(**kwargs)
        Objective.kinds[cls.name] = cls

    @classmethod
    def named(
        cls, name: str, *, alarm: float = 1.0, miss: float = 1.0
    ) -> "Objective":
        """Creates the objective registered under `name`.

        Args:
            name: Registered objective name.
            alarm: Cost of flagging a negative, for objectives that price
                errors.
            miss: Cost of missing a positive, for objectives that price
                errors.

        Returns:
            The objective; only a cost objective uses `alarm` and `miss`.

        Raises:
            KeyError: If no objective is registered under `name`.
        """
        return cls.kinds[name].priced(alarm=alarm, miss=miss)

    @classmethod
    def priced(cls, *, alarm: float, miss: float) -> Self:  # noqa: ARG003 -- override point: only priced objectives read the costs
        """Creates this objective, given the error costs.

        Args:
            alarm: Cost of flagging a negative; unused here.
            miss: Cost of missing a positive; unused here.

        Returns:
            A new objective of this class.
        """
        return cls()

    def argmax(
        self,
        probabilities: numpy.ndarray,
        actual: numpy.ndarray,
        grid: Sequence[float] = GRID,
    ) -> tuple[float, float]:
        """Finds the threshold that maximizes this objective.

        Ties go to the threshold closest to 0.5 for stability.

        Args:
            probabilities: Positive-class probabilities (out-of-fold).
            actual: True where the label is the positive class.
            grid: Candidate thresholds.

        Returns:
            The best threshold and its objective score.
        """
        scored = [
            (self.score(actual, probabilities >= threshold), threshold)
            for threshold in grid
        ]
        best = max(
            scored, key=lambda pair: (round(pair[0], 12), -abs(pair[1] - 0.5))
        )
        return best[1], best[0]

    @abc.abstractmethod
    def score(self, actual: numpy.ndarray, flagged: numpy.ndarray) -> float:
        """Scores a set of positive decisions (larger is better).

        Args:
            actual: True where the real label is the positive class.
            flagged: True where the model predicts the positive class.

        Returns:
            The objective value for these decisions; larger is better.
        """


class F1(Objective):
    """Harmonic mean of precision and recall for the positive class."""

    name = "f1"

    def score(self, actual: numpy.ndarray, flagged: numpy.ndarray) -> float:
        """Scores decisions by precision and recall of the positive class.

        Args:
            actual: True where the real label is the positive class.
            flagged: True where the model predicts the positive class.

        Returns:
            2 * true positives / (actual positives + flagged positives), or
            0.0 if both counts are zero.
        """
        hits = float((actual & flagged).sum())
        denominator = float(actual.sum() + flagged.sum())
        return 2 * hits / denominator if denominator else 0.0


class Accuracy(Objective):
    """Plain accuracy."""

    name = "accuracy"

    def score(self, actual: numpy.ndarray, flagged: numpy.ndarray) -> float:
        """Scores decisions by the share that are correct.

        Args:
            actual: True where the real label is the positive class.
            flagged: True where the model predicts the positive class.

        Returns:
            The fraction of rows where `flagged` equals `actual`.
        """
        return float((actual == flagged).mean())


class Balance(Objective):
    """Mean of sensitivity and specificity."""

    name = "balanced_accuracy"

    def score(self, actual: numpy.ndarray, flagged: numpy.ndarray) -> float:
        """Scores decisions by the mean of recall and specificity.

        Args:
            actual: True where the real label is the positive class.
            flagged: True where the model predicts the positive class.

        Returns:
            (recall + specificity) / 2; a term is 0.0 if its class is absent.
        """
        positives, negatives = actual.sum(), (~actual).sum()
        recall = (actual & flagged).sum() / positives if positives else 0.0
        specificity = (
            (~actual & ~flagged).sum() / negatives if negatives else 0.0
        )
        return float((recall + specificity) / 2)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Costs(Objective):
    """Negative expected cost of errors (explicit operational costs).

    Attributes:
        alarm: Cost of flagging a negative.
        miss: Cost of missing a positive.
    """

    alarm: float = 1.0
    miss: float = 1.0
    name: ClassVar[str] = "cost"

    @classmethod
    def priced(cls, *, alarm: float, miss: float) -> Self:
        """Creates the cost objective with the given error costs.

        Args:
            alarm: Cost of flagging a negative.
            miss: Cost of missing a positive.

        Returns:
            A cost objective pricing errors at `alarm` and `miss`.
        """
        return cls(alarm=alarm, miss=miss)

    def score(self, actual: numpy.ndarray, flagged: numpy.ndarray) -> float:
        """Scores decisions by their negative mean cost.

        Args:
            actual: True where the real label is the positive class.
            flagged: True where the model predicts the positive class.

        Returns:
            Minus the total error cost divided by the number of rows (at
            least 1); closer to zero is better.
        """
        alarms = float((~actual & flagged).sum())
        misses = float((actual & ~flagged).sum())
        total = self.alarm * alarms
        total += self.miss * misses
        return -total / max(len(actual), 1)


class Wrapper(base.ClassifierMixin, base.BaseEstimator, abc.ABC):  # type: ignore[misc]  # scikit-learn ships no type information
    """A binary classifier wrapped with a decision threshold rule."""

    @property
    def optional(self) -> tuple[str, ...]:  # handled: subclass overrides
        """Input columns the wrapper reads when present but does not require.

        Returns:
            No columns; a wrapper that reads an optional column overrides it.
        """
        return ()

    @abc.abstractmethod
    def rewrap(self, fitted: Any) -> "Wrapper":
        """Puts a refit classifier inside this wrapper and those it wraps.

        Args:
            fitted: The refit model to put at the core.

        Returns:
            `fitted` inside the same wrappers, with the same thresholds and
            group assigner.
        """

    @staticmethod
    def transplant(wrapped: Any, fitted: Any) -> Any:
        """Puts a refit classifier inside the threshold wrappers of another.

        Args:
            wrapped: A fitted model, possibly inside `Classifier` and
                `Segmenter` wrappers.
            fitted: The refit model to put at the core.

        Returns:
            `fitted` inside the same wrappers as `wrapped`; `fitted` itself
            when `wrapped` has no wrapper.
        """
        if isinstance(wrapped, Wrapper):
            return wrapped.rewrap(fitted)
        return fitted


class Classifier(Wrapper):
    """Applies a fixed decision threshold to a probabilistic classifier.

    Attributes:
        estimator: Classifier with `predict_proba`.
        threshold: Probability at or above which the positive class is chosen.
        estimator_: Fitted classifier.
        classes_: The two class labels; the second one is positive.
    """

    def __init__(
        self, estimator: base.BaseEstimator, threshold: float = 0.5
    ) -> None:
        """Initializes the wrapper.

        Args:
            estimator: Binary classifier with `predict_proba`.
            threshold: Decision threshold for the positive class.
        """
        self.estimator = estimator
        self.threshold = threshold

    @classmethod
    def around(cls, fitted: Any, threshold: float) -> Self:
        """Wraps an already fitted classifier without refitting it.

        Args:
            fitted: Fitted binary classifier with `predict_proba` and
                `classes_`.
            threshold: Decision threshold for the positive class.

        Returns:
            A wrapper that uses `fitted` as its fitted classifier.
        """
        wrapper = cls(fitted, threshold)
        wrapper.estimator_ = fitted
        wrapper.classes_ = fitted.classes_
        return wrapper

    def rewrap(self, fitted: Any) -> Self:
        """Puts a refit classifier inside this threshold.

        Args:
            fitted: The refit model to put at the core.

        Returns:
            A wrapper around `fitted` (inside any wrappers this one holds)
            with the same threshold.
        """
        core = Wrapper.transplant(self.estimator_, fitted)
        return type(self).around(core, self.threshold)

    def fit(self, features: Any, target: Any) -> Self:
        """Fits a clone of the wrapped classifier.

        Args:
            features: Training features.
            target: Training labels.

        Returns:
            This wrapper, fitted.
        """
        self.estimator_ = cast("Any", base.clone(self.estimator)).fit(
            features, target
        )
        self.classes_ = self.estimator_.classes_
        return self

    def predict_proba(self, features: Any) -> numpy.ndarray:
        """Predicts class probabilities with the wrapped classifier.

        Args:
            features: Rows to predict.

        Returns:
            Array with one row per input row and one column per class, in
            `classes_` order.
        """
        probabilities: numpy.ndarray = self.estimator_.predict_proba(features)
        return probabilities

    def predict(self, features: Any) -> numpy.ndarray:
        """Predicts the positive class where probability >= threshold.

        Args:
            features: Rows to predict.

        Returns:
            Array of class labels, one per row: the second class where its
            probability is at or above the threshold, else the first.
        """
        positive = self.predict_proba(features)[:, 1] >= self.threshold
        labels: numpy.ndarray = numpy.where(
            positive, self.classes_[1], self.classes_[0]
        )
        return labels


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Folds:
    """Validation folds whose rows are predicted by models that never saw them.

    Works for any fold scheme (including expanding-window temporal folds
    that do not cover every row).

    Attributes:
        pairs: `(train positions, validation positions)` pairs.
    """

    pairs: Sequence[tuple[Sequence[int], Sequence[int]]]

    def heldout(
        self,
        build: Callable[[], Any],
        features: pandas.DataFrame,
        target: pandas.Series,
    ) -> tuple[numpy.ndarray, numpy.ndarray]:
        """Predicts every validation row with a model that never saw it.

        Args:
            build: Factory of an unfitted candidate.
            features: Development features.
            target: Development labels.

        Returns:
            Positive-class probabilities and the matching row positions.
        """
        probabilities, positions = [], []
        for train, validation in self.pairs:
            model = build().fit(
                features.iloc[numpy.asarray(train)],
                target.iloc[numpy.asarray(train)],
            )
            rows = features.iloc[numpy.asarray(validation)]
            probabilities.append(model.predict_proba(rows)[:, 1])
            positions.append(numpy.asarray(validation))
        return numpy.concatenate(probabilities), numpy.concatenate(positions)


QUORUM = 30
LEVELS = 12
BANDS = 4


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Grouper:
    """Maps a sensitive column to group names, fixed at training time.

    Categories keep their own name; numbers with many distinct values are cut
    into bands at the quantiles seen in training, so the same value lands in
    the same group at inference.

    Attributes:
        edges: Interior band edges for a numeric column, else empty.
    """

    edges: tuple[float, ...] = ()

    @classmethod
    def fit(cls, values: pandas.Series) -> Self:
        """Learns the grouping from training values.

        Args:
            values: Training values of the sensitive column.

        Returns:
            An assigner with quartile band edges if the column is numeric
            with more than 12 distinct values, otherwise one that keeps
            categories as they are.
        """
        numeric = pandas.api.types.is_numeric_dtype(values) and (
            values.nunique() > LEVELS
        )
        if not numeric:
            return cls()
        cuts = numpy.quantile(
            values.dropna(), numpy.linspace(0, 1, BANDS + 1)[1:-1]
        )
        return cls(edges=tuple(float(c) for c in numpy.unique(cuts)))

    def assign(self, values: pandas.Series) -> pandas.Series:
        """Names the group of each row.

        Args:
            values: Values of the sensitive column.

        Returns:
            Series with the index of `values` holding the group name per row
            ("band_<n>" for numeric bands, else the value as text); missing
            values stay missing.
        """
        if self.edges:
            bands = numpy.searchsorted(self.edges, values.to_numpy(float))
            named = pandas.Series(
                [f"band_{band}" for band in bands], index=values.index
            )
            return named.where(values.notna())
        return values.astype(object).where(values.notna()).astype(str)


class Segmenter(Wrapper):
    """Decides with a separate probability threshold for each group.

    The wrapped classifier is untouched; only the cut between the two classes
    moves by group. Without the sensitive column in the rows (or for a group
    never seen) the default threshold applies.

    Attributes:
        estimator: Fitted binary classifier with `predict_proba`.
        column: Sensitive column the thresholds are keyed by.
        assigner: How values of that column become group names.
        thresholds: Group name to threshold.
        fallback: Threshold when the group is unknown.
        classes_: The two class labels; the second one is positive.
    """

    def __init__(
        self,
        estimator: Any,
        column: str,
        assigner: Grouper,
        thresholds: dict[str, float],
        fallback: float = 0.5,
    ) -> None:
        """Wraps an already fitted classifier.

        Args:
            estimator: Fitted binary classifier with `predict_proba`.
            column: Sensitive column the thresholds are keyed by.
            assigner: How values of that column become group names.
            thresholds: Group name to threshold.
            fallback: Threshold for unknown or missing groups.
        """
        self.estimator = estimator
        self.column = column
        self.assigner = assigner
        self.thresholds = thresholds
        self.fallback = fallback
        self.classes_ = estimator.classes_

    @property
    def optional(self) -> tuple[str, ...]:
        """Input columns the wrapper reads when present but does not require.

        Returns:
            The sensitive column: without it every row takes the fallback.
        """
        return (self.column,)

    def fit(self, features: Any, target: Any) -> Self:
        """Refits the classifier; the group thresholds are kept as given.

        Args:
            features: Training features.
            target: Training labels.

        Returns:
            This wrapper, with a refitted clone of the classifier.
        """
        self.estimator = cast("Any", base.clone(self.estimator)).fit(
            features, target
        )
        self.classes_ = self.estimator.classes_
        return self

    def predict_proba(self, features: Any) -> numpy.ndarray:
        """Predicts class probabilities with the wrapped classifier.

        Args:
            features: Rows to predict.

        Returns:
            Array with one row per input row and one column per class, in
            `classes_` order.
        """
        probabilities: numpy.ndarray = self.estimator.predict_proba(features)
        return probabilities

    def cuts(self, features: Any) -> numpy.ndarray:
        """Looks up the threshold that applies to each row.

        Args:
            features: Rows to predict, ideally with the sensitive column.

        Returns:
            Float array with one threshold per row: that of the row's group,
            or the default if the column is absent or the group is unknown.
        """
        frame = pandas.DataFrame(features)
        if self.column not in frame.columns:
            return numpy.full(len(frame), self.fallback)
        groups = self.assigner.assign(frame[self.column])
        return groups.map(self.thresholds).fillna(self.fallback).to_numpy(float)

    def predict(self, features: Any) -> numpy.ndarray:
        """Predicts the positive class where probability reaches the threshold.

        Args:
            features: Rows to predict.

        Returns:
            Array of class labels, one per row: the second class where its
            probability is at or above the row's group threshold, else the
            first.
        """
        positive = self.predict_proba(features)[:, 1] >= self.cuts(features)
        labels: numpy.ndarray = numpy.where(
            positive, self.classes_[1], self.classes_[0]
        )
        return labels

    def rewrap(self, fitted: Any) -> Self:
        """Puts a refit classifier inside these group thresholds.

        Args:
            fitted: The refit model to put at the core.

        Returns:
            A wrapper around `fitted` (inside any wrappers this one holds)
            with the same column, group assigner and thresholds.
        """
        return type(self)(
            Wrapper.transplant(self.estimator, fitted),
            self.column,
            self.assigner,
            self.thresholds,
            self.fallback,
        )
