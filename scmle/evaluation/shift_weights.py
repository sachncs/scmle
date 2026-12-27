"""Density-ratio weights for weighted conformal prediction.

A probabilistic classifier separates calibration covariates from unlabeled
target covariates; its odds, corrected for the sample sizes, estimate the
likelihood ratio `p_target(x) / p_calibration(x)`. Weights are clipped, and
the effective sample size `(sum w)^2 / sum w^2` is reported. Below
`MIN_EFFECTIVE_SIZE` the weights are refused: a handful of rows would carry
the interval. With an estimated ratio the coverage guarantee is approximate,
and it is reported that way.
"""

import dataclasses
import logging
from typing import Any

import numpy
from sklearn import linear_model

logger = logging.getLogger(__name__)

MIN_EFFECTIVE_SIZE = 50.0
DEFAULT_CLIP = 20.0


class RefusedError(ValueError):
    """The effective sample size is too small for weighted conformal."""


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Ratios:
    """Estimated likelihood ratios of calibration and target rows.

    Attributes:
        calibration: Weights of the calibration rows.
        target: Weights of the target rows.
        effective: Kish effective size of the calibration weights.
        clip: Upper bound applied to the size-corrected odds.
        discriminator: The fitted classifier (target = 1); None when not
            kept, in which case `ratio` cannot be used.
        scale: Calibration rows over target rows, the odds correction.
    """

    calibration: numpy.ndarray
    target: numpy.ndarray
    effective: float
    clip: float
    discriminator: Any = None
    scale: float = 1.0

    @staticmethod
    def kish(weights: numpy.ndarray) -> float:
        """Returns the Kish effective sample size `(sum w)^2 / sum w^2`.

        Args:
            weights: Non-negative weights.

        Returns:
            The Kish effective sample size; 0.0 if all weights are zero.
        """
        values = numpy.asarray(weights, dtype=float)
        squares = float((values**2).sum())
        return float(values.sum() ** 2 / squares) if squares > 0 else 0.0

    @classmethod
    def weigh(
        cls,
        calibration: numpy.ndarray,
        target: numpy.ndarray,
        clip: float = DEFAULT_CLIP,
        minimum: float = MIN_EFFECTIVE_SIZE,
    ) -> "Ratios":
        """Fits the discriminator and returns clipped, size-corrected odds.

        Args:
            calibration: Covariate matrix of the calibration rows.
            target: Covariate matrix of the unlabeled target rows, with the
                same columns.
            clip: Upper bound applied to the size-corrected odds.
            minimum: Smallest acceptable effective sample size.

        Returns:
            The weights of both groups, the effective size of the
            calibration weights, the clip, the fitted discriminator and the
            size correction.

        Raises:
            RefusedError: When the effective sample size of the
                calibration weights is below `minimum`.
        """
        first = numpy.asarray(calibration, dtype=float)
        second = numpy.asarray(target, dtype=float)
        matrix = numpy.vstack([first, second])
        labels = numpy.r_[numpy.zeros(len(first)), numpy.ones(len(second))]
        model = linear_model.LogisticRegression(max_iter=1000).fit(
            matrix, labels
        )
        probability = model.predict_proba(matrix)[:, 1]
        odds = probability / numpy.maximum(1.0 - probability, 1e-12)
        ratio = numpy.minimum(odds * len(first) / len(second), clip)
        result = cls(
            calibration=ratio[: len(first)],
            target=ratio[len(first) :],
            effective=cls.kish(ratio[: len(first)]),
            clip=clip,
            discriminator=model,
            scale=len(first) / len(second),
        )
        if result.effective < minimum:
            logger.debug(
                "weighted conformal refused: effective size %.1f below %.0f",
                result.effective,
                minimum,
            )
            raise RefusedError(
                f"effective sample size {result.effective:.1f} is below "
                f"{minimum:.0f}; weighted conformal is refused"
            )
        logger.info(
            "shift weights estimated, effective size %.1f", result.effective
        )
        return result

    def ratio(self, features: numpy.ndarray) -> numpy.ndarray:
        """Returns the clipped likelihood ratio at new rows.

        Args:
            features: Numeric feature matrix of the new rows, with the
                columns the discriminator was fitted on.

        Returns:
            The size-corrected odds of the discriminator, at most `clip`.
        """
        probability = self.discriminator.predict_proba(
            numpy.asarray(features, dtype=float)
        )[:, 1]
        odds = probability / numpy.maximum(1.0 - probability, 1e-12)
        capped: numpy.ndarray = numpy.minimum(odds * self.scale, self.clip)
        return capped


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Weights:
    """Shift weights as a bundle keeps them.

    Attributes:
        weights: The estimated ratios and the fitted discriminator.
        columns: Numeric feature columns the discriminator reads, in order.
    """

    weights: Ratios
    columns: tuple[str, ...]

    def test(self, frame: Any) -> numpy.ndarray:
        """Returns the likelihood ratios of new rows, read from `columns`.

        Args:
            frame: Rows holding the numeric feature columns.

        Returns:
            The clipped likelihood ratio of each row.
        """
        return self.weights.ratio(frame[list(self.columns)].to_numpy(float))
