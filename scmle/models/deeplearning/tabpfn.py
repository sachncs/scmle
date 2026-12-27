"""Scikit-learn TabPFN estimators whose model runs in the worker.

The worker side is `scmle.models.deeplearning.foundation`; this module
never imports TabPFN or PyTorch.
"""

import logging
from typing import Any
import uuid

import numpy
from sklearn import base

from scmle.models.deeplearning import contracts
from scmle.models.deeplearning import estimators
from scmle.runtime import worker

logger = logging.getLogger(__name__)


class Tabpfn(base.BaseEstimator, estimators.Remote):  # type: ignore[misc]  # scikit-learn ships no type information
    """Worker-backed TabPFN with the scikit-learn estimator interface.

    Attributes:
        device: `auto`, `cpu` or `cuda`.
        random_state: Seed of TabPFN's internal ensemble.
        n_estimators: Members of TabPFN's internal ensemble.
    """

    def __init__(
        self,
        device: str = "auto",
        random_state: int = 0,
        n_estimators: int = 8,
    ) -> None:
        """Stores the settings (scikit-learn convention).

        Args:
            device: `auto`, `cpu` or `cuda`.
            random_state: Seed of TabPFN's internal ensemble.
            n_estimators: Members of TabPFN's internal ensemble.
        """
        self.device = device
        self.random_state = random_state
        self.n_estimators = n_estimators

    def fit(self, features: Any, target: Any) -> "Tabpfn":
        """Stores the rows in the worker's TabPFN model.

        Args:
            features: Training matrix.
            target: Labels or values.

        Returns:
            The fitted estimator.
        """
        matrix = contracts.Boundary.dense(features)
        self.state_ = worker.Client.shared().request(
            "fit",
            (
                self.engine,
                self.get_params(),
                matrix,
                numpy.asarray(target),
                None,
            ),
        )
        self.token_ = uuid.uuid4().hex
        self.remember(self.state_)
        return self

    def call(self, method: str, features: Any) -> numpy.ndarray:
        """Runs an engine method in the worker on new rows.

        If the worker does not hold the fitted state it is sent once and the
        call is retried.

        Args:
            method: Name of the engine method to call, for example `predict`.
            features: Numeric matrix with the width seen at fit.

        Returns:
            The method's result as a numpy array.

        Raises:
            WorkerError: If the worker still lacks the model state after it was
                sent.
        """
        return self.relay(method, contracts.Boundary.dense(features))


class Classifier(base.ClassifierMixin, Tabpfn):  # type: ignore[misc]  # scikit-learn ships no type information
    """TabPFN classifier."""

    engine = "scmle.models.deeplearning.foundation.Classifier"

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


class Regressor(base.RegressorMixin, Tabpfn):  # type: ignore[misc]  # scikit-learn ships no type information
    """TabPFN regressor."""

    engine = "scmle.models.deeplearning.foundation.Regressor"

    def predict(self, features: Any) -> numpy.ndarray:
        """Predicted values.

        Args:
            features: Numeric matrix with the width seen at fit.

        Returns:
            Array of shape `(n_rows,)`.
        """
        return self.call("predict", features)
