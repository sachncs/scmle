"""Carries the other target columns beside the features into a model."""

import logging
from typing import Any
from typing import cast
from typing import ClassVar
from typing import Self

import numpy
import pandas
from sklearn import base
from sklearn import pipeline

from scmle.contracts import data
from scmle.contracts import tasks

logger = logging.getLogger(__name__)


class Multitarget(base.BaseEstimator):  # type: ignore[misc]  # scikit-learn ships no type information
    """Fits a pipeline whose last step predicts a matrix of targets.

    The framework splits off the first (primary) target; the others stay in
    the features frame (the preprocessing selects columns by name, so they
    never become features). At fit the wrapper joins the primary target to
    them; at prediction time none is needed.

    Attributes:
        estimator: Unfitted pipeline whose last step takes a target matrix.
        target_columns: Names of all target columns, in output order.
        preprocessing_: Fitted steps before the model.
        model_: Fitted multi-target model.
        task: The task a subclass wraps a pipeline for, or None for a
            subclass no task selects.
        members: Each registered task to the subclass that wraps for it.
    """

    task: ClassVar[tasks.Task | None] = None
    members: ClassVar[dict[tasks.Task, type["Multitarget"]]] = {}

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Registers a subclass under the task it declares.

        Args:
            **kwargs: Passed on to the parent's `__init_subclass__`.
        """
        super().__init_subclass__(**kwargs)
        if cls.__dict__.get("task") is not None:
            Multitarget.members[cls.__dict__["task"]] = cls

    def __init__(
        self, estimator: pipeline.Pipeline, target_columns: tuple[str, ...]
    ) -> None:
        """Initializes the wrapper.

        Args:
            estimator: Unfitted pipeline whose last step takes a target matrix.
            target_columns: Names of all target columns, primary target first.
        """
        self.estimator = estimator
        self.target_columns = target_columns

    @classmethod
    def wrap(cls, built: Any, plan: data.Blueprint, task: tasks.Task) -> Any:
        """Wraps a pipeline in the multi-target estimator of a task.

        Args:
            built: The pipeline.
            plan: Feature plan with the target columns.
            task: Resolved task type; a task no subclass registers is
                wrapped as multi-output regression.

        Returns:
            The wrapped pipeline, or `built` itself when the task's wrapper
            does not apply to the plan.
        """
        kind = cls.members.get(task, Multioutput)
        logger.debug("wrapping for task %s with %s", task, kind.__name__)
        return kind.adopt(built, plan)

    @classmethod
    def adopt(cls, built: Any, plan: data.Blueprint) -> Any:
        """Wraps a pipeline when the plan has several targets.

        Args:
            built: The pipeline.
            plan: Feature plan with the target columns.

        Returns:
            This wrapper around `built`, or `built` itself when the plan
            names no target columns.
        """
        if not plan.targets:
            return built
        return cls(built, plan.targets)

    def fit(self, features: Any, target: Any) -> Self:
        """Fits preprocessing, then the model on all target columns.

        Args:
            features: Frame holding the model inputs and the non-primary target
                columns.
            target: Primary target, the first of `target_columns`.

        Returns:
            This fitted estimator.
        """
        frame = pandas.DataFrame(features)
        matrix = numpy.column_stack(
            [
                numpy.asarray(target),
                frame[list(self.target_columns[1:])].to_numpy(),
            ]
        )
        steps = cast("Any", base.clone(self.estimator))
        self.preprocessing_ = steps[:-1]
        transformed = self.preprocessing_.fit_transform(frame, matrix[:, 0])
        self.model_ = steps[-1].fit(transformed, matrix)
        return self

    def predict(self, features: Any) -> numpy.ndarray:
        """Predictions, one column per target.

        Args:
            features: Frame with the same columns as at fit.

        Returns:
            Array of shape `(n_rows, len(target_columns))`.
        """
        predictions: numpy.ndarray = self.model_.predict(
            self.preprocessing_.transform(features)
        )
        return predictions


class Multilabel(base.ClassifierMixin, Multitarget):  # type: ignore[misc]  # scikit-learn ships no type information
    """Multi-label flavour: also provides per-label probabilities."""

    task = tasks.Task.MULTILABEL

    def predict_proba(self, features: Any) -> numpy.ndarray:
        """Probability of each label being present, one column per label.

        Args:
            features: Frame with the same columns as at fit.

        Returns:
            Array of shape `(n_rows, n_labels)` as returned by the fitted model.
        """
        probabilities: numpy.ndarray = self.model_.predict_proba(
            self.preprocessing_.transform(features)
        )
        return probabilities


class Multioutput(base.RegressorMixin, Multitarget):  # type: ignore[misc]  # scikit-learn ships no type information
    """Multi-output regression flavour."""

    task = tasks.Task.MULTIOUTPUT
