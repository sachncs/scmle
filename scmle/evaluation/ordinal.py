"""Metrics for ordered categories, computed on integer level ranks."""

import abc
from collections.abc import Iterable
import dataclasses
import logging
from typing import Any

import numpy
from sklearn import metrics

from scmle.contracts import errors
import scmle.contracts.metrics

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Ordinal(scmle.contracts.metrics.Metric, abc.ABC):
    """A metric of predicted level ranks against the true ones.

    Each subclass names one way of comparing the ranks by overriding
    `measure`.
    """

    @staticmethod
    @abc.abstractmethod
    def measure(truth: numpy.ndarray, guess: numpy.ndarray) -> float:
        """Compares predicted level ranks with the true ones.

        Args:
            truth: True level ranks.
            guess: Predicted level ranks.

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
        """Builds a scorer that applies `measure` to the predicted ranks.

        Args:
            positive: Unused; levels have no positive class.

        Returns:
            A scikit-learn scorer, sign-adjusted so larger is better.
        """
        return metrics.make_scorer(
            self.measure,
            greater_is_better=self.maximize,
            response_method="predict",
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Kappa(Ordinal):
    """Agreement beyond chance, with larger misses punished quadratically."""

    @staticmethod
    def measure(
        truth: numpy.ndarray,
        guess: numpy.ndarray,
        levels: Iterable[int] | None = None,
    ) -> float:
        """Scores the quadratic-weighted Cohen's kappa.

        The kappa is computed over the full declared level set, so a level
        that neither the truth nor the guess holds still counts in the
        distance between the levels around it. Without that set, sklearn
        indexes only the observed levels and an absent middle level shrinks
        every miss across it.

        Args:
            truth: True level ranks.
            guess: Predicted level ranks.
            levels: The declared level ranks. By default every integer rank
                from the lowest to the highest one observed; an absent end
                level leaves the kappa unchanged, so this equals the
                declared set.

        Returns:
            The quadratic-weighted Cohen's kappa; 1 is perfect agreement.

        Raises:
            InputError: If there are no ranks, or one lies outside the
                declared levels.
        """
        truth = numpy.asarray(truth).astype(int)
        guess = numpy.asarray(guess).astype(int)
        seen = numpy.union1d(truth, guess)
        if not seen.size:
            logger.debug("kappa refused: no level ranks")
            raise errors.InputError("kappa needs at least one level rank")
        if levels is None:
            declared = numpy.arange(seen.min(), seen.max() + 1)
        else:
            declared = numpy.unique(numpy.fromiter(levels, dtype=int))
        stray = numpy.setdiff1d(seen, declared)
        if stray.size:
            logger.debug(
                "kappa refused: %d ranks outside the declared levels",
                stray.size,
            )
            raise errors.InputError(
                f"ranks {stray.tolist()} lie outside the declared levels "
                f"{declared.tolist()}"
            )
        return float(
            metrics.cohen_kappa_score(
                truth, guess, weights="quadratic", labels=declared
            )
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Distance(Ordinal):
    """Average number of levels the guess is away from the truth."""

    @staticmethod
    def measure(truth: numpy.ndarray, guess: numpy.ndarray) -> float:
        """Scores the mean absolute rank difference.

        Args:
            truth: True level ranks.
            guess: Predicted level ranks.

        Returns:
            The mean absolute difference between the ranks.
        """
        return float(
            numpy.abs(
                numpy.asarray(truth, dtype=float)
                - numpy.asarray(guess, dtype=float)
            ).mean()
        )
