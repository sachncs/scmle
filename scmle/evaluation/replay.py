"""Predictions computed in batches, replayed to the metric functions.

When the locked rows are too many to hold at once, they are scored batch by
batch and only the predictions are kept. These estimators hand the stored
predictions back, so every metric works unchanged.
"""

import logging
from typing import Any

import numpy
from sklearn import base

from scmle.contracts import errors

logger = logging.getLogger(__name__)


class Replay(base.BaseEstimator):  # type: ignore[misc]  # scikit-learn is untyped
    """Returns stored predictions whatever rows it is handed.

    Attributes:
        predictions: Predicted labels or values for the whole set.
        probabilities: Class probabilities, if the model has them.
        classes_: Class labels, if any.
    """

    def __init__(
        self,
        predictions: numpy.ndarray,
        probabilities: numpy.ndarray | None = None,
        classes: numpy.ndarray | None = None,
    ) -> None:
        """Stores the arrays.

        Args:
            predictions: Predicted labels or values for the whole set.
            probabilities: Class probabilities, if the model has them.
            classes: Class labels, if any.
        """
        self.predictions = predictions
        self.probabilities = probabilities
        self.classes_ = classes

    def predict(self, features: Any) -> numpy.ndarray:  # noqa: ARG002 -- scikit-learn estimator interface
        """Returns the stored predictions.

        Args:
            features: Ignored.

        Returns:
            The predictions given at construction.
        """
        return self.predictions

    def predict_proba(self, features: Any) -> numpy.ndarray:  # noqa: ARG002 -- scikit-learn estimator interface
        """Returns the stored probabilities.

        Args:
            features: Ignored.

        Returns:
            The probabilities given at construction.

        Raises:
            InputError: If no probabilities were stored.
        """
        if self.probabilities is None:
            logger.debug("replay refused: no probabilities were stored")
            raise errors.InputError("no probabilities were stored")
        return self.probabilities


class Predictions(base.ClassifierMixin, Replay):  # type: ignore[misc]  # scikit-learn is untyped
    """Stored predictions that scikit-learn treats as a classifier."""


class Replayed(base.RegressorMixin, Replay):  # type: ignore[misc]  # scikit-learn is untyped
    """Stored predictions that scikit-learn treats as a regressor."""
