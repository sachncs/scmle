"""Nested cross-validation: an unbiased score for the whole tuning procedure.

The cross-validation score of the winning configuration is optimistic: it was
chosen because it scored best on those folds. Nested validation repeats the
choosing inside every outer fold, using only the outer fold's training rows,
and scores the winner on rows the choosing never saw. The gap between the two
numbers is the optimism of the selection.
"""

from collections.abc import Callable
import dataclasses
import itertools
import logging
import operator
import random
from typing import Any
from typing import cast
from typing import ClassVar

import numpy
import pandas
from sklearn import base
from sklearn import model_selection

from scmle.contracts import models
from scmle.contracts import search

logger = logging.getLogger(__name__)

INNER_FOLDS = 3
CONFIGURATIONS = 4
MIN_INNER_ROWS = 30


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Scores:
    """Outcome of a nested validation.

    Attributes:
        outer: Score of each outer fold's winner on its own test rows
            (larger is better, in the scorer's orientation).
        inner: The winner's inner score in each outer fold.
        mean: Mean outer score, the honest estimate.
        optimism: Mean inner score minus mean outer score.
        folds: Number of outer folds.
        configurations: Configurations compared in each fold.
        current: The one schema version the kind reads and writes.
    """

    current: ClassVar[int] = 2

    outer: tuple[float, ...]
    inner: tuple[float, ...]
    mean: float
    optimism: float
    folds: int
    configurations: int

    def encode(self) -> dict[str, Any]:
        """Returns the JSON-ready record.

        Returns:
            A mapping of every field of the result.
        """
        return dataclasses.asdict(self)

    @staticmethod
    def average(
        model: models.Estimator,
        features: pandas.DataFrame,
        target: pandas.Series,
        scorer: Callable[..., float],
        classification: bool,
        seed: int,
    ) -> float:
        """Mean scorer value over inner folds.

        Args:
            model: Unfitted candidate; cloned for each fold.
            features: Training features.
            target: Training labels.
            scorer: scikit-learn scorer (larger is better).
            classification: Whether the target holds class labels.
            seed: Seed of the inner folds.

        Returns:
            The mean score over the inner folds.
        """
        # Stratify only when every class has enough rows for each inner fold.
        if classification and target.value_counts().min() >= INNER_FOLDS:
            folds = model_selection.StratifiedKFold(
                INNER_FOLDS, shuffle=True, random_state=seed
            )
        else:
            folds = model_selection.KFold(
                INNER_FOLDS, shuffle=True, random_state=seed
            )
        scores = []
        for fit, held in folds.split(features, target):
            fitted = cast("models.Estimator", base.clone(model)).fit(
                features.iloc[fit], target.iloc[fit]
            )
            scores.append(
                scorer(fitted, features.iloc[held], target.iloc[held])
            )
        return float(numpy.mean(scores))

    @staticmethod
    def draw(
        space: search.Space | None,
        rng: random.Random,
        configurations: int,
    ) -> list[dict[str, Any]]:
        """The configurations one outer fold compares.

        Args:
            space: Hyperparameters to search (only the defaults when None).
            rng: Source of the sampled configurations.
            configurations: Configurations to compare, including the
                defaults.

        Returns:
            The defaults (no overrides) followed by `configurations - 1`
            sampled configurations, or the defaults alone without a space.
        """
        candidates: list[dict[str, Any]] = [{}]
        if space is not None:
            candidates += map(
                operator.call,
                itertools.repeat(
                    lambda: space.sample(rng), max(configurations - 1, 0)
                ),
            )
        return candidates

    @classmethod
    def tune(
        cls,
        build: Callable[[dict[str, Any]], models.Estimator],
        candidates: list[dict[str, Any]],
        features: pandas.DataFrame,
        target: pandas.Series,
        scorer: Callable[..., float],
        classification: bool,
        seed: int,
    ) -> tuple[float, dict[str, Any]]:
        """The best configuration by its mean inner-fold score.

        Args:
            build: Makes an unfitted candidate from hyperparameter overrides.
            candidates: The configurations compared (`draw`).
            features: Training features of the outer fold.
            target: Training labels of the outer fold.
            scorer: scikit-learn scorer (larger is better).
            classification: Whether the target holds class labels.
            seed: Seed of the inner folds.

        Returns:
            The winner's mean inner score (`average`) and its overrides; the
            first of equal scores wins.
        """
        scored = [
            (
                cls.average(
                    build(params),
                    features,
                    target,
                    scorer,
                    classification,
                    seed,
                ),
                params,
            )
            for params in candidates
        ]
        return max(scored, key=lambda item: item[0])

    @classmethod
    def nest(
        cls,
        build: Callable[[dict[str, Any]], models.Estimator],
        space: search.Space | None,
        features: pandas.DataFrame,
        target: pandas.Series,
        splits: list[tuple[Any, Any]],
        scorer: Callable[..., float],
        classification: bool,
        seed: int = 0,
        configurations: int = CONFIGURATIONS,
        stop: Callable[[], bool] = lambda: False,
    ) -> "Scores | None":
        """Runs the tuning procedure inside every outer fold.

        Args:
            build: Makes an unfitted candidate from hyperparameter overrides.
            space: Hyperparameters to search (only the defaults when None).
            features: Development features.
            target: Development labels.
            splits: `(train positions, test positions)` pairs of the outer
                folds.
            scorer: scikit-learn scorer (larger is better).
            classification: Whether the target holds class labels.
            seed: Random seed for configuration sampling and inner folds.
            configurations: Configurations compared per outer fold,
                including the defaults.
            stop: Called before each outer fold; True abandons the run.

        Returns:
            The result, or None when time ran out or no fold had enough rows.
        """
        rng = random.Random(seed)  # nosec B311  # noqa: S311 -- seeded, not security
        outer, inner = [], []
        candidates: list[dict[str, Any]] = []
        for train, test in splits:
            if stop():
                logger.info("nested validation stopped before an outer fold")
                return None
            learn = features.iloc[numpy.asarray(train)]
            labels = target.iloc[numpy.asarray(train)]
            if len(learn) < MIN_INNER_ROWS:
                logger.debug(
                    "outer fold of %d rows is too small to tune inside",
                    len(learn),
                )
                continue
            candidates = cls.draw(space, rng, configurations)
            best, chosen = cls.tune(
                build, candidates, learn, labels, scorer, classification, seed
            )
            winner = build(chosen).fit(learn, labels)
            held = numpy.asarray(test)
            outer.append(
                float(scorer(winner, features.iloc[held], target.iloc[held]))
            )
            inner.append(float(best))
        if not outer:
            return None
        logger.info(
            "nested validation over %d outer folds of %d configurations",
            len(outer),
            len(candidates),
        )
        return cls(
            outer=tuple(outer),
            inner=tuple(inner),
            mean=float(numpy.mean(outer)),
            optimism=float(numpy.mean(inner) - numpy.mean(outer)),
            folds=len(outer),
            configurations=len(candidates),
        )
