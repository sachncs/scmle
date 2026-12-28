"""The kinds of target a leakage test reads: classes or a continuous value.

Each kind owns what differs between the two: how the target is encoded and
binned, how shuffled folds are drawn, which small tree predicts it, how
skill is scored and when there are enough rows. A test resolves the task
name once, with `Target.named`, and calls the kind's methods; no test
branches on the task name.
"""

import abc
import logging
from typing import ClassVar

import numpy
import pandas
from scipy import stats
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeClassifier
from sklearn.tree import DecisionTreeRegressor

from scmle.assurance.admissibility.leakage.settings import BINARY_CLASSES
from scmle.assurance.admissibility.leakage.settings import Config
from scmle.assurance.admissibility.leakage.settings import MIN_CLASSES
from scmle.assurance.admissibility.leakage.settings import Splits
from scmle.assurance.admissibility.leakage.settings import TARGET_BINS
from scmle.assurance.admissibility.leakage.settings import TASKS
from scmle.contracts import errors

logger = logging.getLogger(__name__)


class Target(abc.ABC):
    """The kind of outcome a leakage test reads.

    Attributes:
        name: The task name the kind answers to.
        continuous: Whether the outcome is a number rather than classes (the
            plants a probe draws follow it, `plants.Plants`).
        kinds: Every kind, by task name, filled in as subclasses are defined.
    """

    name: ClassVar[str]
    continuous: ClassVar[bool]
    kinds: ClassVar[dict[str, type["Target"]]] = {}

    def __init_subclass__(cls, **kwargs: object) -> None:
        """Registers a kind under its task name.

        Args:
            **kwargs: Passed on to `object.__init_subclass__`.
        """
        super().__init_subclass__(**kwargs)
        Target.kinds[cls.name] = cls

    @classmethod
    def named(cls, task: str) -> "Target":
        """Finds the kind of a task.

        Args:
            task: `classification` or `regression`.

        Returns:
            The kind.

        Raises:
            ValueError: If `task` is neither.
        """
        kind = cls.kinds.get(task)
        if kind is None:
            logger.debug("refused task %r", task)
            raise errors.InputError(f"task must be one of {TASKS}")
        return kind()

    def vectorize(self, y: pandas.Series) -> numpy.ndarray:
        """Encodes the target as class codes or floats.

        Args:
            y: The target.

        Returns:
            For classes, int64 codes 0..k-1 of the sorted classes; for a
            continuous target, the target as float64.

        Raises:
            ValueError: On missing values, or fewer than 2 classes.
        """
        if y.isna().any():
            raise errors.InputError("the target must not have missing values")
        return self.cast(y)

    @abc.abstractmethod
    def cast(self, y: pandas.Series) -> numpy.ndarray:
        """Encodes a complete target.

        Args:
            y: The target, without missing values.

        Returns:
            The encoded target (see `vectorize`).
        """

    @abc.abstractmethod
    def bucket(self, target: pandas.Series) -> pandas.Series:
        """Bins the target for the missingness test.

        Args:
            target: The outcome.

        Returns:
            The bins of the target, as objects.
        """

    @abc.abstractmethod
    def shuffle(self, y: numpy.ndarray, folds: int, seed: int) -> Splits:
        """Makes shuffled cross-fitting folds.

        Args:
            y: The encoded target.
            folds: Number of folds.
            seed: Seed of the shuffling.

        Returns:
            A list of (train positions, test positions) pairs, one per fold.
        """

    @abc.abstractmethod
    def predict(
        self,
        x: numpy.ndarray,
        y: numpy.ndarray,
        splits: Splits,
        cfg: Config,
        seed: int,
    ) -> numpy.ndarray:
        """Predicts every row from a small tree fitted on the other folds.

        Args:
            x: Feature design, one row per entry of `y`.
            y: The encoded target.
            splits: Cross-fitting folds.
            cfg: Settings (`max_leaf_nodes`, `min_samples_leaf`).
            seed: Seed of the tree.

        Returns:
            The out-of-fold predictions; each row is predicted only by a
            tree that did not see it.
        """

    @abc.abstractmethod
    def skill(self, pred: numpy.ndarray, y: numpy.ndarray) -> float:
        """Measures the skill of out-of-fold predictions.

        Args:
            pred: Output of `predict`.
            y: The encoded target.

        Returns:
            The skill.
        """

    @abc.abstractmethod
    def family(self, classes: int, most: int) -> str | None:
        """Names the kind of target, as the screen's certificates are keyed.

        Args:
            classes: Number of classes of the target.
            most: The most classes a multiclass certificate covers.

        Returns:
            `binary`, `multiclass` (up to `most` classes) or `regression`;
            None for a kind no certificate covers.
        """

    def sufficient(self, y: numpy.ndarray, cfg: Config) -> bool:
        """Decides whether there are enough rows for the tests to have power.

        Args:
            y: The encoded target.
            cfg: Settings (`minimum`, `folds`).

        Returns:
            False when there are fewer than `minimum` rows; True otherwise.
        """
        return len(y) >= cfg.minimum


class Categorical(Target):
    """A target of classes."""

    name = "classification"
    continuous = False

    def family(self, classes: int, most: int) -> str | None:
        """Names a target of classes by how many it has.

        Args:
            classes: Number of classes of the target.
            most: The most classes a multiclass certificate covers.

        Returns:
            `binary` for two classes, `multiclass` for three up to `most`;
            None otherwise.
        """
        if classes == BINARY_CLASSES:
            return "binary"
        if BINARY_CLASSES < classes <= most:
            return "multiclass"
        return None

    def cast(self, y: pandas.Series) -> numpy.ndarray:
        """Encodes the classes as int64 codes of the sorted classes.

        Args:
            y: The target, without missing values.

        Returns:
            The codes 0..k-1.

        Raises:
            ValueError: With fewer than 2 classes.
        """
        codes, uniques = pandas.factorize(y, sort=True)
        if len(uniques) < MIN_CLASSES:
            raise errors.InputError("a classification target needs two classes")
        return codes.astype("int64")

    def bucket(self, target: pandas.Series) -> pandas.Series:
        """Keeps the classes as bins.

        Args:
            target: The outcome.

        Returns:
            The classes as objects.
        """
        return target.astype("object")

    def shuffle(self, y: numpy.ndarray, folds: int, seed: int) -> Splits:
        """Makes shuffled folds stratified by class.

        Args:
            y: The encoded target.
            folds: Number of folds.
            seed: Seed of the shuffling.

        Returns:
            A list of (train positions, test positions) pairs, one per fold.
        """
        rows = numpy.arange(len(y))
        return list(
            StratifiedKFold(folds, shuffle=True, random_state=seed).split(
                rows, y
            )
        )

    def predict(
        self,
        x: numpy.ndarray,
        y: numpy.ndarray,
        splits: Splits,
        cfg: Config,
        seed: int,
    ) -> numpy.ndarray:
        """Predicts class probabilities from a small classification tree.

        Args:
            x: Feature design, one row per entry of `y`.
            y: The encoded target.
            splits: Cross-fitting folds.
            cfg: Settings (`max_leaf_nodes`, `min_samples_leaf`).
            seed: Seed of the tree.

        Returns:
            An array of shape (rows, classes) of predicted class
            probabilities, with 0 for a class absent from a training fold.
        """
        out = numpy.zeros((len(y), int(y.max()) + 1))
        for train, test in splits:
            clf = DecisionTreeClassifier(
                max_leaf_nodes=cfg.max_leaf_nodes,
                min_samples_leaf=cfg.min_samples_leaf,
                random_state=seed,
            ).fit(x[train], y[train])
            out[numpy.ix_(test, clf.classes_)] = clf.predict_proba(x[test])
        return out

    def skill(self, pred: numpy.ndarray, y: numpy.ndarray) -> float:
        """Measures the ROC AUC of the out-of-fold probabilities.

        Args:
            pred: Output of `predict`.
            y: The encoded target.

        Returns:
            The ROC AUC of the second column when there are two classes,
            otherwise the macro one-vs-rest AUC.

        Raises:
            ValueError: If the sample lacks a class.
        """
        if pred.shape[1] == BINARY_CLASSES:
            return self.auc(y, pred[:, 1])
        return float(
            roc_auc_score(
                y,
                pred,
                multi_class="ovr",
                average="macro",
                labels=list(range(pred.shape[1])),
            )
        )

    @staticmethod
    def auc(truth: numpy.ndarray, score: numpy.ndarray) -> float:
        """Computes the ROC AUC by the rank-sum formula, with ties averaged.

        Args:
            truth: Labels, 1 for the positive class and 0 otherwise.
            score: Score per row; higher means more likely positive.

        Returns:
            The area under the ROC curve, in [0, 1].

        Raises:
            ValueError: If `truth` does not hold both classes (0 and 1).
        """
        positive = truth == 1
        n1 = int(positive.sum())
        n0 = len(truth) - n1
        if n1 == 0 or n0 == 0:
            raise errors.InputError("both classes are needed for an AUC")
        ranks = stats.rankdata(score)
        return float((ranks[positive].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))

    def sufficient(self, y: numpy.ndarray, cfg: Config) -> bool:
        """Decides whether there are enough rows, and per class, for power.

        Args:
            y: The encoded target.
            cfg: Settings (`minimum`, `folds`).

        Returns:
            False when there are fewer than `minimum` rows or the smallest
            class has fewer than `folds` rows; True otherwise.
        """
        if not super().sufficient(y, cfg):
            return False
        return min(numpy.bincount(y).tolist()) >= cfg.folds  # type: ignore[no-any-return, unused-ignore]  # Any on older NumPy stubs


class Continuous(Target):
    """A continuous target."""

    name = "regression"
    continuous = True

    def family(self, classes: int, most: int) -> str | None:
        """Names a continuous target, whatever its count of values.

        Args:
            classes: Number of distinct values; unused.
            most: The most classes a multiclass certificate covers; unused.

        Returns:
            `regression`.
        """
        del classes, most
        return "regression"

    def cast(self, y: pandas.Series) -> numpy.ndarray:
        """Encodes the target as float64.

        Args:
            y: The target, without missing values.

        Returns:
            The target as float64.
        """
        return y.to_numpy(dtype="float64")

    def bucket(self, target: pandas.Series) -> pandas.Series:
        """Bins the target to quartiles.

        Args:
            target: The outcome.

        Returns:
            Quartile bins (duplicate edges dropped), as objects.
        """
        return pandas.qcut(target, TARGET_BINS, duplicates="drop").astype(
            "object"
        )

    def shuffle(self, y: numpy.ndarray, folds: int, seed: int) -> Splits:
        """Makes shuffled folds.

        Args:
            y: The encoded target; only its length is used.
            folds: Number of folds.
            seed: Seed of the shuffling.

        Returns:
            A list of (train positions, test positions) pairs, one per fold.
        """
        rows = numpy.arange(len(y))
        return list(KFold(folds, shuffle=True, random_state=seed).split(rows))

    def predict(
        self,
        x: numpy.ndarray,
        y: numpy.ndarray,
        splits: Splits,
        cfg: Config,
        seed: int,
    ) -> numpy.ndarray:
        """Predicts the value from a small regression tree.

        Args:
            x: Feature design, one row per entry of `y`.
            y: The encoded target.
            splits: Cross-fitting folds.
            cfg: Settings (`max_leaf_nodes`, `min_samples_leaf`).
            seed: Seed of the tree.

        Returns:
            One predicted value per row.
        """
        out = numpy.zeros((len(y),))
        for train, test in splits:
            reg = DecisionTreeRegressor(
                max_leaf_nodes=cfg.max_leaf_nodes,
                min_samples_leaf=cfg.min_samples_leaf,
                random_state=seed,
            ).fit(x[train], y[train])
            out[test] = reg.predict(x[test])
        return out

    def skill(self, pred: numpy.ndarray, y: numpy.ndarray) -> float:
        """Measures R^2 of the out-of-fold predictions.

        Args:
            pred: Output of `predict`.
            y: The encoded target.

        Returns:
            R^2.

        Raises:
            ValueError: If the target is constant.
        """
        total = float(((y - y.mean()) ** 2).sum())
        if total == 0.0:
            raise errors.InputError("a constant target has no R^2")
        return 1.0 - float(((y - pred) ** 2).sum()) / total
