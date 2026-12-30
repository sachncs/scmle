"""Decision scores the modality explanations compare before and after masks."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy

if TYPE_CHECKING:
    from collections.abc import Iterable

    from sklearn.linear_model import LogisticRegression

logger = logging.getLogger(__name__)

RANKED = 10
"""Most terms an explanation reports: a review bound, one screen of terms."""


class Scorer:
    """Scores rows of one fitted classifier for the class it tracks.

    Attributes:
        model: Fitted classifier whose decision values are compared.
    """

    def __init__(self, model: LogisticRegression) -> None:
        """Binds the fitted classifier.

        Args:
            model: Fitted classifier.
        """
        self.model = model

    def anchor(
        self,
        features: numpy.ndarray,
        decision: numpy.ndarray | None = None,
    ) -> tuple[int, float]:
        """Scores one unmasked row for the class the model predicts.

        Args:
            features: Matrix with the one row to score.
            decision: The model's decision values for `features`, when the
                caller already holds them; computed here otherwise.

        Returns:
            The index of the tracked class (0 for a binary model) and the
            row's decision score for that class.
        """
        if decision is None:
            decision = numpy.asarray(self.model.decision_function(features))
        if decision.ndim == 1:
            return 0, float(decision[0])
        predicted = self.model.predict(features)[0]
        tracked = int(numpy.flatnonzero(self.model.classes_ == predicted)[0])
        return tracked, float(decision[0, tracked])

    def score(self, features: numpy.ndarray, tracked: int) -> float:
        """Scores one masked row for the tracked class.

        Args:
            features: Matrix with the one row to score.
            tracked: Index of the tracked class; ignored for a binary
                model, whose decision values have one column.

        Returns:
            The row's decision score for the tracked class.
        """
        decision = numpy.asarray(self.model.decision_function(features))
        if decision.ndim == 1:
            return float(decision[0])
        return float(decision[0, tracked])

    @staticmethod
    def rank(terms: Iterable[tuple[str, float]]) -> list[tuple[str, float]]:
        """Keeps the `RANKED` terms with the largest absolute score change.

        Args:
            terms: Name and score change of each term.

        Returns:
            At most `RANKED` terms, largest absolute change first and ties
            by name.
        """
        return sorted(terms, key=lambda item: (-abs(item[1]), item[0]))[:RANKED]
