"""Scikit-learn PyTorch estimators whose training runs in the worker.

This module never imports PyTorch: `fit` and `predict` ship numpy rows to
the worker engines in `scmle.models.deeplearning.engines`.
"""

import logging
from typing import Any

import numpy
from sklearn import base

from scmle.models.deeplearning import estimators

logger = logging.getLogger(__name__)


class Classifier(base.ClassifierMixin, estimators.Estimator):  # type: ignore[misc]  # scikit-learn ships no type information
    """Classifier: softmax over class scores, optional class balancing."""

    engine = "scmle.models.deeplearning.engines.Classifier"

    def __init__(
        self,
        architecture: str = "mlp",
        hidden_sizes: tuple[int, ...] = (64,),
        dropout: float = 0.1,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-5,
        epochs: int = 100,
        batch_size: int | str = 128,
        schedule: str = "cosine",
        warmup_epochs: int = 1,
        max_grad_norm: float | None = 5.0,
        patience: int = 10,
        validation_fraction: float = 0.1,
        device: str = "auto",
        random_state: int = 0,
        optimizer: str = "adam",
        momentum: float = 0.9,
        loss: str = "default",
        label_smoothing: float = 0.0,
        focal_gamma: float = 2.0,
        huber_delta: float = 1.0,
        accumulation_steps: int = 1,
        class_weight: str | None = None,
    ) -> None:
        """Stores the hyperparameters, plus `class_weight` (`balanced`).

        Args:
            architecture: Name in `architectures.Architecture.registry`.
            hidden_sizes: Layer widths. `residual` uses the first entry as the
                block width and adds one block per non-zero entry;
                `ft_transformer` uses it as the embedding width and builds
                one layer per entry.
            dropout: Dropout probability.
            learning_rate: Peak step size (not used by `lbfgs`).
            weight_decay: L2 penalty (not used by `lbfgs`).
            epochs: Maximum epochs.
            batch_size: Rows per step, or `auto` to size it from the data.
            schedule: Learning-rate schedule, `cosine` or `constant`.
            warmup_epochs: Epochs of linear learning-rate warm-up.
            max_grad_norm: Gradient clipping threshold (None disables it).
            patience: Epochs without validation improvement before stopping.
            validation_fraction: Share of rows held out for early stopping.
            device: `auto` (CUDA when available), `cpu` or `cuda`.
            random_state: Seed for initialization, shuffling and the split.
            optimizer: `adam`, `adamw`, `sgd`, `rmsprop` or `lbfgs`.
            momentum: Momentum of `sgd`.
            loss: `default`, or `focal` (classifier) / `huber` (regressor).
            label_smoothing: Share of probability moved off the true class.
            focal_gamma: Focusing strength of the focal loss.
            huber_delta: Width of the Huber loss's squared region (in
                standardized target units).
            accumulation_steps: Mini-batches summed per parameter update.
            class_weight: `balanced` for inverse-class-frequency row weights, or
                None for equal weights.
        """
        super().__init__(
            architecture,
            hidden_sizes,
            dropout,
            learning_rate,
            weight_decay,
            epochs,
            batch_size,
            schedule,
            warmup_epochs,
            max_grad_norm,
            patience,
            validation_fraction,
            device,
            random_state,
            optimizer,
            momentum,
            loss,
            label_smoothing,
            focal_gamma,
            huber_delta,
            accumulation_steps,
        )
        self.class_weight = class_weight

    def remember(self, state: dict[str, Any]) -> None:
        """Exposes `classes_` after fitting.

        Args:
            state: Fitted state returned by the worker.
        """
        self.classes_ = state["classes_"]

    def predict_proba(self, features: Any) -> numpy.ndarray:
        """Class probabilities, columns ordered like `classes_`.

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


class Regressor(base.RegressorMixin, estimators.Estimator):  # type: ignore[misc]  # scikit-learn ships no type information
    """Regressor trained on the standardized target with squared error."""

    engine = "scmle.models.deeplearning.engines.Regressor"

    def predict(self, features: Any) -> numpy.ndarray:
        """Predicted values in the original units.

        Args:
            features: Numeric matrix with the width seen at fit.

        Returns:
            Array of shape `(n_rows,)`.
        """
        return self.call("predict", features)
