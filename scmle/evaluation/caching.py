"""Cached predictions a bootstrap re-scores without predicting again.

`Cache` predicts the evaluation rows once and hands the stored predictions
back by row label, so thousands of resamples are scored by lookups.
`Replay` and `Regressor` are the cache as scikit-learn sees a classifier
and a regressor; `Cache.of` picks the one registered for a task.
"""

import logging
from typing import Any
from typing import ClassVar

import numpy
import pandas
from sklearn import base

from scmle.contracts import errors
from scmle.contracts import tasks

logger = logging.getLogger(__name__)

# The role attributes the scorers of the non-tabular tasks read from the
# model: the survival event, the ranking query, the uplift treatment, the
# multi-target and forecast target columns and the forecast's current
# value. The cache copies those its model has, so a resample is scored by
# the same columns as the full evaluation set.
ROLES = (
    "event_column",
    "query_column",
    "treatment_column",
    "target_columns",
    "value_column",
)


class Cache(base.BaseEstimator):  # type: ignore[misc]  # scikit-learn is untyped
    """Replays a fitted model's predictions by row label.

    Lets a bootstrap re-score thousands of resamples without re-predicting:
    the wrapped estimator runs once, and every later call is a lookup on the
    (unique) index of the rows it is handed. Survival curves are the one
    exception: the times they are asked at depend on each resample's event
    times, so `predict_survival` asks the wrapped model, once per distinct
    row.

    Attributes:
        predictions: Predicted labels / values by row label; a frame, one
            column per output, for a model with several outputs
            (multilabel, multioutput, forecast).
        probabilities: Class probabilities by row label (classifiers).
        classes_: Class labels of the wrapped model, if any.
        estimator: The wrapped model when it has `predict_survival`, else
            None.

    `probabilities` is None unless the wrapped model has both `classes_` and
    `predict_proba`. Each of the wrapped model's `ROLES` attributes is
    copied, so the scorers that read them score the replay as the model.

    A subclass names the tasks it replays in `kinds`, and defining it
    registers it under each of them in `registry`.
    """

    kinds: ClassVar[tuple[tasks.Task, ...]] = ()
    registry: ClassVar[dict[tasks.Task, type["Cache"]]] = {}

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Registers the subclass under each of its tasks.

        Args:
            **kwargs: Passed on to scikit-learn's `__init_subclass__`.
        """
        super().__init_subclass__(**kwargs)
        for task in cls.kinds:
            Cache.registry[task] = cls

    @classmethod
    def of(cls, task: tasks.Task) -> type["Cache"]:
        """The cache scikit-learn scores a task's model as.

        Args:
            task: The task of the cached model.

        Returns:
            The subclass registered for `task`, else `Replay`: every task
            but regression is scored as a classifier.
        """
        return Cache.registry.get(task, Replay)

    def __init__(self, estimator: Any, features: pandas.DataFrame) -> None:
        """Predicts every row once.

        Args:
            estimator: Fitted model.
            features: Rows with a unique index.
        """
        self.classes_ = getattr(estimator, "classes_", None)
        for role in ROLES:
            if hasattr(estimator, role):
                setattr(self, role, getattr(estimator, role))
        found = numpy.asarray(estimator.predict(features))
        self.predictions: pandas.Series | pandas.DataFrame = (
            pandas.DataFrame(found, index=features.index)
            if found.ndim > 1
            else pandas.Series(found, index=features.index)
        )
        self.probabilities = (
            pandas.DataFrame(
                estimator.predict_proba(features), index=features.index
            )
            if self.classes_ is not None and hasattr(estimator, "predict_proba")
            else None
        )
        self.estimator = (
            estimator if hasattr(estimator, "predict_survival") else None
        )

    @staticmethod
    def columns(estimator: Any) -> tuple[str, ...]:
        """The feature columns a model's role attributes name.

        Args:
            estimator: Fitted model.

        Returns:
            Every column name held by one of its `ROLES` attributes (a name or
            a tuple of names), in `ROLES` order, without repeats.
        """
        found: list[str] = []
        for role in ROLES:
            value = getattr(estimator, role, None)
            if isinstance(value, str):
                found.append(value)
            elif isinstance(value, (tuple, list)):
                found.extend(str(name) for name in value)
        return tuple(dict.fromkeys(found))

    def predict(self, features: pandas.DataFrame) -> numpy.ndarray:
        """Looks up predictions for the given rows.

        Args:
            features: Rows whose index labels were seen at construction.

        Returns:
            The cached predictions, in the order of `features`: a vector,
            or rows by outputs for a model with several outputs.
        """
        return self.predictions.loc[features.index].to_numpy()

    def predict_proba(self, features: pandas.DataFrame) -> numpy.ndarray:
        """Looks up probabilities for the given rows.

        Args:
            features: Rows whose index labels were seen at construction.

        Returns:
            The cached class probabilities, in the order of `features`.

        Raises:
            ArtifactError: If no probabilities were cached, because the
                wrapped model lacks `classes_` or `predict_proba`.
        """
        if self.probabilities is None:
            logger.debug("refused: the model has no probabilities")
            raise errors.ArtifactError("the model has no probabilities")
        return self.probabilities.loc[features.index].to_numpy()

    def predict_survival(
        self, features: pandas.DataFrame, times: numpy.ndarray
    ) -> numpy.ndarray:
        """The wrapped model's survival curves of the given rows.

        Args:
            features: Rows, possibly repeated (a resample).
            times: Times at which to evaluate survival.

        Returns:
            Survival probabilities, rows of `features` by `times`; each
            distinct row is predicted once.

        Raises:
            ArtifactError: If the wrapped model has no
                `predict_survival`.
        """
        if self.estimator is None:
            logger.debug("refused: the model has no survival curves")
            raise errors.ArtifactError("the model has no survival curves")
        distinct = features[~features.index.duplicated()]
        found = numpy.asarray(self.estimator.predict_survival(distinct, times))
        return found[distinct.index.get_indexer(features.index)]


class Replay(base.ClassifierMixin, Cache):  # type: ignore[misc]  # scikit-learn is untyped
    """Cached predictions that scikit-learn treats as a classifier."""


class Regressor(base.RegressorMixin, Cache):  # type: ignore[misc]  # scikit-learn is untyped
    """Cached predictions that scikit-learn treats as a regressor."""

    kinds = (tasks.Task.REGRESSION,)
