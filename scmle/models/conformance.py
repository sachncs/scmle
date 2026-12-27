"""Shared contract checks every model adapter must pass."""

import abc
import io
import logging
import random
from typing import Any
from typing import ClassVar

import joblib
import numpy
import pandas
from scipy import sparse

from scmle.contracts import errors
from scmle.contracts import models
from scmle.contracts import tasks

logger = logging.getLogger(__name__)

ROWS = 120


class Toy(abc.ABC):
    """A small learnable problem shaped for one family of tasks.

    Each subclass names the tasks it serves in `serves` and is registered
    for them when it is defined; a task no subclass serves gets the
    three-class problem.

    Attributes:
        kinds: Toy class registered for each task.
        serves: Tasks this toy builds the target for.
        rng: Random generator the target is drawn from.
    """

    kinds: ClassVar[dict[tasks.Task, type["Toy"]]] = {}
    serves: ClassVar[frozenset[tasks.Task]] = frozenset()

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Registers the subclass for every task it serves.

        Args:
            **kwargs: Passed on to the parent hook.
        """
        super().__init_subclass__(**kwargs)
        for task in cls.serves:
            Toy.kinds[task] = cls

    def __init__(self, rng: numpy.random.Generator) -> None:
        """Stores the generator the target is drawn from.

        Args:
            rng: Random generator, already used to draw the features.
        """
        self.rng = rng

    @classmethod
    def draw(
        cls, task: tasks.Task, seed: int = 0
    ) -> tuple[pandas.DataFrame, pandas.Series | pandas.DataFrame]:
        """Builds a small learnable problem for `task`.

        Args:
            task: Task type the problem is shaped for.
            seed: Seed for the random generator.

        Returns:
            A pair of 120 rows of two numeric features ("a", "b") and a
            target suited to `task`: a series for single-target tasks, or a
            two-column frame ("first", "second") for multilabel, multioutput
            and forecast.
        """
        rng = numpy.random.default_rng(seed)
        features = pandas.DataFrame(
            {"a": rng.normal(size=ROWS), "b": rng.normal(size=ROWS)}
        )
        toy = Toy.kinds.get(task, Multiclass)(rng)
        return features, toy.target(features)

    @abc.abstractmethod
    def target(
        self, features: pandas.DataFrame
    ) -> pandas.Series | pandas.DataFrame:
        """Draws the target for the toy features.

        Args:
            features: The toy features, columns "a" and "b".

        Returns:
            The target, one entry per feature row.
        """


class Survival(Toy):
    """Positive survival times."""

    serves = frozenset({tasks.Task.SURVIVAL})

    def target(self, features: pandas.DataFrame) -> pandas.Series:
        """Draws exponential times shifted away from zero.

        Args:
            features: The toy features; only their count is used.

        Returns:
            One positive time per row.
        """
        return pandas.Series(self.rng.exponential(1.0, len(features)) + 0.01)


class Multitarget(Toy):
    """Two binary columns, for tasks with several targets."""

    serves = frozenset(
        {tasks.Task.MULTILABEL, tasks.Task.MULTIOUTPUT, tasks.Task.FORECAST}
    )

    def target(self, features: pandas.DataFrame) -> pandas.DataFrame:
        """Draws two independent binary columns.

        Args:
            features: The toy features; only their count is used.

        Returns:
            A float frame with columns "first" and "second".
        """
        rows = len(features)
        return pandas.DataFrame(
            {
                "first": self.rng.integers(0, 2, rows),
                "second": self.rng.integers(0, 2, rows),
            }
        ).astype(float)


class Uplift(Toy):
    """A binary outcome for uplift models."""

    serves = frozenset({tasks.Task.UPLIFT})

    def target(self, features: pandas.DataFrame) -> pandas.Series:
        """Draws a binary outcome.

        Args:
            features: The toy features; only their count is used.

        Returns:
            One 0 or 1 per row.
        """
        return pandas.Series(self.rng.integers(0, 2, len(features)))


class Ranking(Toy):
    """Relevance grades 0 to 2 that follow feature "a"."""

    serves = frozenset({tasks.Task.RANKING})

    def target(self, features: pandas.DataFrame) -> pandas.Series:
        """Draws noisy grades from feature "a".

        Args:
            features: The toy features.

        Returns:
            One float grade in {0, 1, 2} per row.
        """
        noisy = features["a"] + self.rng.normal(size=len(features))
        return pandas.Series(numpy.clip(numpy.round(noisy), 0, 2)).astype(float)


class Ordinal(Toy):
    """Ordered levels 0 to 2 that follow feature "a"."""

    serves = frozenset({tasks.Task.ORDINAL})

    def target(self, features: pandas.DataFrame) -> pandas.Series:
        """Draws noisy ordered levels from feature "a".

        Args:
            features: The toy features.

        Returns:
            One float level in {0, 1, 2} per row.
        """
        noisy = features["a"] + self.rng.normal(size=len(features))
        return pandas.Series(numpy.clip(numpy.round(noisy), -1, 1) + 1).astype(
            float
        )


class Regression(Toy):
    """A linear response in feature "a"."""

    serves = frozenset({tasks.Task.REGRESSION})

    def target(self, features: pandas.DataFrame) -> pandas.Series:
        """Draws twice feature "a" plus small noise.

        Args:
            features: The toy features.

        Returns:
            One real value per row.
        """
        noise = self.rng.normal(scale=0.1, size=len(features))
        return features["a"] * 2 + noise


class Multiclass(Toy):
    """Uniform labels over three classes; the default toy.

    Attributes:
        classes: Number of class labels.
    """

    serves = frozenset({tasks.Task.MULTICLASS})
    classes: ClassVar[int] = 3

    def target(self, features: pandas.DataFrame) -> pandas.Series:
        """Draws uniform class labels.

        Args:
            features: The toy features; only their count is used.

        Returns:
            One label in 0 to `classes` - 1 per row.
        """
        return pandas.Series(self.rng.integers(0, self.classes, len(features)))


class Binary(Multiclass):
    """Uniform labels over two classes."""

    serves = frozenset({tasks.Task.BINARY})
    classes = 2


class Audit:
    """Shared contract checks one model adapter must pass.

    Attributes:
        adapter: Adapter under test.
    """

    def __init__(self, adapter: models.Model) -> None:
        """Stores the adapter under test.

        Args:
            adapter: Adapter under test.
        """
        self.adapter = adapter

    def smoke(
        self,
        task: tasks.Task,
        features: pandas.DataFrame,
        target: pandas.Series | pandas.DataFrame,
    ) -> None:
        """Verifies the capabilities the pipeline relies on actually work.

        The pipeline skips imputation for models declaring `missing`, emits
        sparse matrices for `sparse`, marks columns categorical for
        `categorical` and persists with joblib for `serializable`, so each
        declaration is exercised here.

        Args:
            task: Task type to build the estimator for.
            features: Toy features from `Toy.draw`.
            target: Toy target from `Toy.draw`.

        Raises:
            ConfigError: If a declared capability is not honoured.
        """
        adapter = self.adapter
        name, caps = adapter.name, adapter.capabilities
        if caps.missing:
            holes = features.copy()
            holes.iloc[::7, 0] = numpy.nan
            fitted = adapter.build(task, 0, adapter.params).fit(holes, target)
            if len(numpy.asarray(fitted.predict(holes))) != len(holes):
                raise errors.ConfigError(f"{name}: failed on missing values")
        if caps.sparse:
            matrix = sparse.csr_matrix(features.to_numpy())
            fitted = adapter.build(task, 0, adapter.params).fit(matrix, target)
            if len(numpy.asarray(fitted.predict(matrix))) != len(features):
                raise errors.ConfigError(f"{name}: failed on sparse input")
        if caps.categorical:
            extra = adapter.nominals([0])
            if not extra:
                raise errors.ConfigError(
                    f"{name}: declares native_categorical but nominals "
                    "returns nothing"
                )
            codes = features.copy()
            codes["a"] = numpy.arange(len(codes)) % 5
            params = {**(adapter.params or {}), **extra}
            fitted = adapter.build(task, 0, params).fit(codes, target)
            if len(numpy.asarray(fitted.predict(codes))) != len(codes):
                raise errors.ConfigError(
                    f"{name}: failed with native categoricals"
                )
        if caps.serializable:
            fitted = adapter.build(task, 0, adapter.params).fit(
                features, target
            )
            buffer = io.BytesIO()
            joblib.dump(fitted, buffer)
            buffer.seek(0)
            restored = joblib.load(buffer)
            if not numpy.array_equal(
                numpy.asarray(restored.predict(features)),
                numpy.asarray(fitted.predict(features)),
            ):
                raise errors.ConfigError(
                    f"{name}: declares serializable but predictions changed "
                    "after a save / load round trip"
                )

    def searchable(self, task: tasks.Task, features: Any, target: Any) -> None:
        """Verifies a sampled search point is applied by `build` and trains.

        Args:
            task: Task to build for.
            features: Toy feature matrix.
            target: Toy target.

        Raises:
            ConfigError: If a sampled parameter is not applied by `build`.
        """
        adapter = self.adapter
        space = adapter.space
        if space is None:
            return
        sampled = space.sample(random.Random(0))  # noqa: S311 -- seeded, not security  # nosec B311
        tuned = adapter.build(task, 0, sampled)
        applied = tuned.get_params(deep=True)
        for key, value in sampled.items():
            nested = [v for k, v in applied.items() if k.endswith(f"__{key}")]
            if applied.get(key, *nested[:1]) != value:
                raise errors.ConfigError(
                    f"{adapter.name}: search parameter '{key}' not applied "
                    "by build"
                )
        tuned.fit(features, target)

    def comply(self) -> None:
        """Verifies the adapter honours its declared capabilities.

        Raises:
            ConfigError: On the first violated expectation.
        """
        adapter = self.adapter
        name = adapter.name
        logger.debug("auditing model adapter %s", name)
        if not adapter.capabilities.tasks:
            raise errors.ConfigError(f"{name}: declares no supported tasks")
        for task in adapter.capabilities.tasks:
            features, target = Toy.draw(task)
            estimator: Any = adapter.build(task, 0, adapter.params)
            for method in ("fit", "predict", "get_params", "set_params"):
                if not hasattr(estimator, method):
                    raise errors.ConfigError(
                        f"{name}: estimator lacks '{method}'"
                    )
            estimator.fit(features, target)
            if len(numpy.asarray(estimator.predict(features))) != len(features):
                raise errors.ConfigError(
                    f"{name}: predict returned wrong length"
                )
            if task.classification and adapter.capabilities.probabilities:
                if not hasattr(estimator, "predict_proba"):
                    raise errors.ConfigError(
                        f"{name}: declares probabilities but lacks "
                        "predict_proba"
                    )
                proba = numpy.asarray(estimator.predict_proba(features))
                if not numpy.allclose(proba.sum(axis=1), 1.0, atol=1e-6):
                    raise errors.ConfigError(
                        f"{name}: predict_proba rows must sum to 1"
                    )
            self.searchable(task, features, target)
            self.smoke(task, features, target)
            first = adapter.build(task, 7, adapter.params)
            second = adapter.build(task, 7, adapter.params)
            if first.get_params().keys() != second.get_params().keys():
                raise errors.ConfigError(f"{name}: build is not deterministic")
