"""Metrics over several targets, read off a multi-target estimator."""

import abc
import dataclasses
import logging
from typing import Any

import numpy
import pandas
from sklearn import metrics

import scmle.contracts.metrics

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Joint(scmle.contracts.metrics.Metric, abc.ABC):
    """A metric over all target columns.

    Each subclass names one way of scoring the stacked target matrix by
    overriding `measure`.
    """

    @staticmethod
    @abc.abstractmethod
    def measure(truth: numpy.ndarray, guess: numpy.ndarray) -> float:
        """Scores a predicted target matrix against the observed one.

        Args:
            truth: Observed target matrix, `(rows, targets)`.
            guess: Predicted target matrix, same shape.

        Returns:
            The metric in its natural units and direction.
        """

    def weightable(self) -> bool:
        """These scores are unweighted.

        Returns:
            Always False.
        """
        return False

    def scorer(self, positive: Any = None) -> Any:  # noqa: ARG002 -- metric scorer interface
        """Builds a scorer `(estimator, features, primary_target)`.

        Args:
            positive: Unused; there is no positive class.

        Returns:
            A function that scores the estimator's predictions for all
            target columns (the other columns are read from the features by
            the estimator's `target_columns`). The sign is flipped when
            lower is better, so higher is always better. Sample weights are
            ignored.
        """
        measure = self.measure
        sign = 1.0 if self.maximize else -1.0

        def score(
            estimator: Any,
            features: pandas.DataFrame,
            target: pandas.Series,
            sample_weight: Any = None,  # noqa: ARG001 -- scorer protocol passes sample_weight
        ) -> float:
            truth = numpy.column_stack(
                [
                    numpy.asarray(target),
                    features[list(estimator.target_columns[1:])].to_numpy(),
                ]
            )
            guess = numpy.asarray(estimator.predict(features))
            return sign * measure(truth, guess)

        return score


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Macro(Joint):
    """F-measure averaged over labels, each label counting equally."""

    @staticmethod
    def measure(truth: numpy.ndarray, guess: numpy.ndarray) -> float:
        """Scores the macro-averaged F-measure.

        Args:
            truth: Observed 0/1 label matrix, `(rows, labels)`.
            guess: Predicted 0/1 label matrix, same shape.

        Returns:
            The macro-averaged F-measure; undefined cases count as 0.
        """
        return float(
            metrics.f1_score(
                truth,
                guess,
                average="macro",
                zero_division=0,  # pyright: ignore[reportArgumentType]  # scikit-learn infers zero_division as str from its "warn" default
            )
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Micro(Joint):
    """F-measure over all label decisions pooled."""

    @staticmethod
    def measure(truth: numpy.ndarray, guess: numpy.ndarray) -> float:
        """Scores the micro-averaged F-measure.

        Args:
            truth: Observed 0/1 label matrix, `(rows, labels)`.
            guess: Predicted 0/1 label matrix, same shape.

        Returns:
            The micro-averaged F-measure; undefined cases count as 0.
        """
        return float(
            metrics.f1_score(
                truth,
                guess,
                average="micro",
                zero_division=0,  # pyright: ignore[reportArgumentType]  # scikit-learn infers zero_division as str from its "warn" default
            )
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Hamming(Joint):
    """Share of label decisions that are wrong (lower is better)."""

    @staticmethod
    def measure(truth: numpy.ndarray, guess: numpy.ndarray) -> float:
        """Scores the Hamming loss.

        Args:
            truth: Observed 0/1 label matrix, `(rows, labels)`.
            guess: Predicted 0/1 label matrix, same shape.

        Returns:
            The Hamming loss.
        """
        return float(metrics.hamming_loss(truth, guess))


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Subset(Joint):
    """Share of rows where every label is right."""

    @staticmethod
    def measure(truth: numpy.ndarray, guess: numpy.ndarray) -> float:
        """Scores the subset accuracy.

        Args:
            truth: Observed label matrix, `(rows, labels)`.
            guess: Predicted label matrix, same shape.

        Returns:
            The share of rows that match in every column.
        """
        return float(
            (numpy.asarray(truth) == numpy.asarray(guess)).all(axis=1).mean()
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Rsquared(Joint):
    """R-squared averaged over the target columns."""

    @staticmethod
    def measure(truth: numpy.ndarray, guess: numpy.ndarray) -> float:
        """Scores the uniformly averaged R-squared.

        Args:
            truth: Observed values.
            guess: Predicted values, same shape as `truth`.

        Returns:
            The uniformly averaged R-squared.
        """
        return float(
            metrics.r2_score(truth, guess, multioutput="uniform_average")
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Relative(Joint):
    """Mean absolute error with each column scaled by its spread."""

    @staticmethod
    def measure(truth: numpy.ndarray, guess: numpy.ndarray) -> float:
        """Scores the spread-scaled mean absolute error.

        Args:
            truth: Observed values.
            guess: Predicted values, same shape as `truth`.

        Returns:
            The mean over all entries of the absolute error divided by the
            (population) standard deviation of the observed column, which
            is taken as 1 if the column is constant.
        """
        truth = numpy.asarray(truth, dtype=float)
        spread = numpy.where(truth.std(axis=0) > 0, truth.std(axis=0), 1.0)
        return float((numpy.abs(truth - numpy.asarray(guess)) / spread).mean())
