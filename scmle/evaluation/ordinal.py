"""Metrics for ordered categories, computed on integer level ranks."""

from collections.abc import Iterable

import numpy
from sklearn import metrics

from scmle.contracts import errors


def quadratic_weighted_kappa(
    truth: numpy.ndarray,
    guess: numpy.ndarray,
    levels: Iterable[int] | None = None,
) -> float:
    """Agreement beyond chance, with larger misses punished quadratically.

    The kappa is computed over the full declared level set, so a level that
    neither the truth nor the guess holds still counts in the distance
    between the levels around it. Without that set, sklearn indexes only the
    observed levels and an absent middle level shrinks every miss across it.

    Args:
        truth: True level ranks.
        guess: Predicted level ranks.
        levels: The declared level ranks. By default every integer rank
            from the lowest to the highest one observed; an absent end level
            leaves the kappa unchanged, so this equals the declared set.

    Returns:
        The quadratic-weighted Cohen's kappa; 1 is perfect agreement.

    Raises:
        InputError: If there are no ranks, or one lies outside the declared
            levels.
    """
    truth = numpy.asarray(truth).astype(int)
    guess = numpy.asarray(guess).astype(int)
    seen = numpy.union1d(truth, guess)
    if not seen.size:
        raise errors.InputError("kappa needs at least one level rank")
    if levels is None:
        declared = numpy.arange(seen.min(), seen.max() + 1)
    else:
        declared = numpy.unique(numpy.fromiter(levels, dtype=int))
    stray = numpy.setdiff1d(seen, declared)
    if stray.size:
        raise errors.InputError(
            f"ranks {stray.tolist()} lie outside the declared levels "
            f"{declared.tolist()}"
        )
    return float(
        metrics.cohen_kappa_score(
            truth, guess, weights="quadratic", labels=declared
        )
    )


def distance(truth: numpy.ndarray, guess: numpy.ndarray) -> float:
    """Average number of levels the guess is away from the truth.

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
