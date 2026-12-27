"""The model output each task compares, and its target as numbers.

Explanations that move a feature and watch the model need one comparable
number per row: the regression value, the positive-class probability of a
binary task, or the largest class probability otherwise. Each task's
subclass says which, and registers itself under its tasks.
"""

import abc
import logging
from typing import Any
from typing import ClassVar

import numpy
import pandas

from scmle.contracts import tasks
from scmle.evaluation import diagnostics

logger = logging.getLogger(__name__)


class Response(abc.ABC):
    """How one task's model output and target become numbers.

    Every subclass names the tasks it reads in `kinds`, and defining it
    registers one instance under each of them in `registry`.

    Attributes:
        kinds: The tasks the subclass reads.
        registry: An instance of every subclass, by task.
    """

    __slots__ = ()

    kinds: ClassVar[frozenset[tasks.Task]]
    registry: ClassVar[dict[tasks.Task, "Response"]] = {}

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Registers an instance of a subclass under each of its tasks.

        Args:
            **kwargs: Passed on to `object.__init_subclass__`.
        """
        super().__init_subclass__(**kwargs)
        for task in cls.kinds:
            Response.registry[task] = cls()

    @abc.abstractmethod
    def score(
        self, inputs: diagnostics.Input, frame: pandas.DataFrame
    ) -> numpy.ndarray:
        """Returns one comparable model-output score per row.

        Args:
            inputs: The diagnostic inputs holding the estimator.
            frame: Rows to score.

        Returns:
            One float per row of `frame`.
        """

    def numerify(self, inputs: diagnostics.Input) -> pandas.Series:
        """Returns the target as numbers, 1 for the positive class.

        Args:
            inputs: The diagnostic inputs holding the target and positive
                label.

        Returns:
            The target with a fresh positional index: 1.0 where it equals
            the positive label and 0.0 elsewhere.
        """
        indicator: pandas.Series = (
            (inputs.target == inputs.positive)
            .astype(float)
            .reset_index(drop=True)
        )
        return indicator


class Regression(Response):
    """The predicted value, and the numeric target."""

    __slots__ = ()

    kinds = diagnostics.REGRESSION_ONLY

    def score(
        self, inputs: diagnostics.Input, frame: pandas.DataFrame
    ) -> numpy.ndarray:
        """Returns the regression prediction of each row.

        Args:
            inputs: The diagnostic inputs holding the estimator.
            frame: Rows to score.

        Returns:
            The predictions as floats.
        """
        return numpy.asarray(inputs.estimator.predict(frame), dtype=float)

    def numerify(self, inputs: diagnostics.Input) -> pandas.Series:
        """Returns the numeric target.

        Args:
            inputs: The diagnostic inputs holding the target.

        Returns:
            The target as numbers with a fresh positional index.
        """
        numeric: pandas.Series = pandas.to_numeric(inputs.target).reset_index(
            drop=True
        )
        return numeric


class Binary(Response):
    """The positive-class probability."""

    __slots__ = ()

    kinds = diagnostics.BINARY_ONLY

    def score(
        self, inputs: diagnostics.Input, frame: pandas.DataFrame
    ) -> numpy.ndarray:
        """Returns the positive-class probability of each row.

        Args:
            inputs: The diagnostic inputs holding the estimator.
            frame: Rows to score.

        Returns:
            The second column of the predicted probabilities.
        """
        return numpy.asarray(inputs.estimator.predict_proba(frame))[:, 1]


class Multiclass(Response):
    """The largest class probability."""

    __slots__ = ()

    kinds = frozenset({tasks.Task.MULTICLASS})

    def score(
        self, inputs: diagnostics.Input, frame: pandas.DataFrame
    ) -> numpy.ndarray:
        """Returns the largest class probability of each row.

        Args:
            inputs: The diagnostic inputs holding the estimator.
            frame: Rows to score.

        Returns:
            The row maximum of the predicted probabilities.
        """
        probabilities = numpy.asarray(inputs.estimator.predict_proba(frame))
        return numpy.asarray(probabilities.max(axis=1))
