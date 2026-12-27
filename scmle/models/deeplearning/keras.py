"""Scikit-learn Keras estimators whose training runs in the worker.

The worker side is `scmle.models.deeplearning.keras_engine`; this module
never imports Keras.
"""

import logging
from typing import Any

import numpy
from sklearn import base

from scmle.models.deeplearning import estimators

logger = logging.getLogger(__name__)


class Keras(estimators.Estimator):
    """Worker-backed Keras network with the scikit-learn estimator interface.

    Attributes:
        hidden_sizes: Layer widths.
        dropout: Dropout probability.
        learning_rate: Adam step size.
        l2: L2 penalty on the kernels.
        epochs: Maximum epochs.
        batch_size: Rows per step.
        patience: Epochs without validation improvement before stopping.
        validation_fraction: Share of rows held out for early stopping.
        random_state: Seed.
    """

    architecture = "mlp"

    def __init__(
        self,
        hidden_sizes: tuple[int, ...] = (64,),
        dropout: float = 0.1,
        learning_rate: float = 1e-3,
        l2: float = 1e-5,
        epochs: int = 100,
        batch_size: int = 128,
        patience: int = 10,
        validation_fraction: float = 0.1,
        random_state: int = 0,
    ) -> None:
        """Stores the hyperparameters (scikit-learn convention).

        Args:
            hidden_sizes: Layer widths.
            dropout: Dropout probability.
            learning_rate: Adam step size.
            l2: L2 penalty on the kernels.
            epochs: Maximum epochs.
            batch_size: Rows per step.
            patience: Epochs without validation improvement before stopping.
            validation_fraction: Share of rows held out for early stopping.
            random_state: Seed.
        """
        self.hidden_sizes = hidden_sizes
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.l2 = l2
        self.epochs = epochs
        self.batch_size = batch_size
        self.patience = patience
        self.validation_fraction = validation_fraction
        self.random_state = random_state


class Classifier(base.ClassifierMixin, Keras):  # type: ignore[misc]  # scikit-learn ships no type information
    """Keras classifier."""

    engine = "scmle.models.deeplearning.keras_engine.Classifier"

    def remember(self, state: dict[str, Any]) -> None:
        """Exposes `classes_` after fitting.

        Args:
            state: Fitted state returned by the worker.
        """
        self.classes_ = state["classes_"]

    def predict_proba(self, features: Any) -> numpy.ndarray:
        """Class probabilities.

        Args:
            features: Numeric matrix with the width seen at fit.

        Returns:
            Array of shape `(n_rows, n_classes)`.
        """
        return self.call("predict_proba", features)

    def predict(self, features: Any) -> numpy.ndarray:
        """Most probable class.

        Args:
            features: Numeric matrix with the width seen at fit.

        Returns:
            Array of shape `(n_rows,)` of class labels.
        """
        return self.call("predict", features)


class Regressor(base.RegressorMixin, Keras):  # type: ignore[misc]  # scikit-learn ships no type information
    """Keras regressor."""

    engine = "scmle.models.deeplearning.keras_engine.Regressor"

    def predict(self, features: Any) -> numpy.ndarray:
        """Predicted values.

        Args:
            features: Numeric matrix with the width seen at fit.

        Returns:
            Array of shape `(n_rows,)`.
        """
        return self.call("predict", features)
