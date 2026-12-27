"""Reliability of predicted probabilities, for two classes or many."""

from collections.abc import Sequence
import dataclasses
import logging
from typing import Any

import numpy

logger = logging.getLogger(__name__)

BINS = 10


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Confidence:
    """Predicted probabilities with the labels they are judged against.

    Attributes:
        probabilities: Predicted probabilities, one column per class.
        labels: True labels.
        classes: Class labels in column order.
        bins: Number of equal-width confidence bins.
    """

    probabilities: numpy.ndarray
    labels: Sequence[Any] | numpy.ndarray
    classes: Sequence[Any]
    bins: int = BINS

    def topclass(self) -> tuple[float, list[dict[str, float]]]:
        """Computes confidence against accuracy of the most likely class.

        Rows are binned by the probability of the predicted class; in a
        calibrated model the share predicted correctly in each bin matches
        the bin's mean confidence. The expected calibration error is the
        row-weighted gap.

        Returns:
            The expected calibration error and the curve. The curve has one
            mapping per bin that holds rows, in bin order, with keys `bin`
            (index), `count`, `mean_confidence` and `accuracy`.
        """
        bins = self.bins
        matrix = numpy.asarray(self.probabilities, dtype=float)
        guess = numpy.asarray(self.classes)[matrix.argmax(axis=1)]
        confidence = matrix.max(axis=1)
        correct = (guess == numpy.asarray(self.labels)).astype(float)
        edges = numpy.linspace(0.0, 1.0, bins + 1)
        slot = numpy.clip(numpy.digitize(confidence, edges[1:-1]), 0, bins - 1)
        error, curve = 0.0, []
        for index in range(bins):
            members = slot == index
            if not members.any():
                continue
            gap = abs(
                float(confidence[members].mean() - correct[members].mean())
            )
            error += float(members.mean()) * gap
            curve.append(
                {
                    "bin": index,
                    "count": int(members.sum()),
                    "mean_confidence": float(confidence[members].mean()),
                    "accuracy": float(correct[members].mean()),
                }
            )
        return error, curve
