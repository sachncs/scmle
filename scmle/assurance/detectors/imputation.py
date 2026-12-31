"""How well each imputation strategy fills the gaps, fitted in the folds.

The missingness detector (`missingness.Missingness.investigate`) argues the
mechanism of the gaps; this module measures the remedy. Each imputer is
fitted on a fold's training rows only, and its error is read on observed
cells of the held-out rows that are hidden for the purpose. Nothing here
gates a run, so the detector's certificate does not cover it. Each strategy
is an `Imputer` subclass registered under its name.
"""

import abc
import dataclasses
import logging
from typing import Any
from typing import ClassVar

import numpy
from sklearn import impute
from sklearn import model_selection

from scmle.assurance.detectors import missingness
from scmle.contracts import errors
from scmle.runtime import randomness

logger = logging.getLogger(__name__)

HOLDOUT_SHARE = 0.1
NEIGHBOURS = 5


class Imputer(abc.ABC):
    """One imputation strategy, fitted only on the rows it is given.

    Each strategy is a subclass registered under its name.

    Attributes:
        strategy: Name the strategy is registered under.
        members: Every registered strategy class, by name.
    """

    strategy: ClassVar[str] = ""
    members: ClassVar[dict[str, type["Imputer"]]] = {}

    def __init_subclass__(cls, **kwargs: object) -> None:
        """Registers a concrete subclass under its strategy name.

        Args:
            **kwargs: Passed on to `object.__init_subclass__`.
        """
        super().__init_subclass__(**kwargs)
        if cls.strategy:
            Imputer.members[cls.strategy] = cls

    @classmethod
    def named(cls, strategy: str) -> "Imputer":
        """Returns the imputer registered under a strategy name.

        Args:
            strategy: Name of a registered strategy.

        Returns:
            An instance of the registered strategy.

        Raises:
            InputError: If no strategy is registered under `strategy`.
        """
        if strategy not in cls.members:
            logger.debug("refused the unknown imputation strategy %r", strategy)
            raise errors.InputError(f"strategy must be one of {STRATEGIES}")
        return cls.members[strategy]()

    @abc.abstractmethod
    def build(self) -> Any:
        """Builds an unfitted imputer for the strategy.

        Returns:
            A scikit-learn imputer that keeps all-missing columns.
        """

    def fit(self, values: numpy.ndarray, train: numpy.ndarray) -> Any:
        """Fits an imputer on the rows `train` of `values` and nothing else.

        Args:
            values: Array (n, p) with NaN for gaps.
            train: Positions of the rows to fit on.

        Returns:
            The fitted imputer.
        """
        imputer = self.build()
        imputer.fit(values[train])
        return imputer

    def folds(
        self, values: numpy.ndarray, seed: int, folds: int = missingness.FOLDS
    ) -> list[tuple[numpy.ndarray, numpy.ndarray, Any]]:
        """Fits one imputer per fold on that fold's training rows only.

        Args:
            values: Array (n, p) with NaN for gaps.
            seed: Run seed for the fold split.
            folds: Number of folds, at least 2.

        Returns:
            (train rows, held-out rows, fitted imputer) per fold. The fitted
            state depends only on the train rows.
        """
        splitter = model_selection.KFold(
            folds,
            shuffle=True,
            random_state=randomness.Stream(
                seed=seed, component="detectors.folds", index=0
            ).narrow(),
        )
        return [
            (train, held, self.fit(values, train))
            for train, held in splitter.split(values)
        ]


class Simple(Imputer):
    """Fills each column with one statistic of its training rows."""

    def build(self) -> Any:
        """Builds an unfitted simple imputer for the statistic.

        Returns:
            A scikit-learn `SimpleImputer` that keeps all-missing columns.
        """
        return impute.SimpleImputer(
            strategy=self.strategy, keep_empty_features=True
        )


class Mean(Simple):
    """Fills each column with its training mean."""

    strategy = "mean"


class Median(Simple):
    """Fills each column with its training median."""

    strategy = "median"


class Neighbours(Imputer):
    """Fills each gap from the nearest training rows."""

    strategy = "knn"

    def build(self) -> Any:
        """Builds an unfitted nearest-neighbour imputer.

        Returns:
            A scikit-learn `KNNImputer` of `NEIGHBOURS` neighbours that keeps
            all-missing columns.
        """
        return impute.KNNImputer(
            n_neighbors=NEIGHBOURS, keep_empty_features=True
        )


STRATEGIES = tuple(Imputer.members)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Benchmark:
    """Held-out imputation error of every strategy, fitted in the folds.

    Within each fold a share of observed cells of the held-out rows is
    hidden; the imputer, fitted on the training rows, fills them; the error
    is the RMSE in units of the column standard deviation.

    Attributes:
        seed: Run seed.
        folds: Folds, at least 2.
        share: Share of held-out observed cells to hide, in (0, 1).
    """

    seed: int = 0
    folds: int = missingness.FOLDS
    share: float = HOLDOUT_SHARE

    def measure(self, values: numpy.ndarray) -> dict[str, float]:
        """Measures held-out imputation error per strategy.

        Args:
            values: Array (n, p) with NaN for gaps.

        Returns:
            Strategy name -> mean standardized RMSE over folds (NaN when no
            cell could be hidden in any fold).

        Raises:
            ValueError: If `share` is not strictly between 0 and 1.
        """
        if not 0.0 < self.share < 1.0:
            raise errors.InputError("share must be within (0, 1)")
        spread = numpy.nanstd(values, axis=0)
        spread = numpy.where(spread > 0, spread, 1.0)
        found: dict[str, float] = {}
        for strategy in STRATEGIES:
            scores = self.score(values, Imputer.named(strategy), spread)
            found[strategy] = (
                float(numpy.mean(scores)) if scores else float("nan")
            )
        return found

    def score(
        self, values: numpy.ndarray, imputer: Imputer, spread: numpy.ndarray
    ) -> list[float]:
        """Scores one strategy on every fold where a cell could be hidden.

        Args:
            values: Array (n, p) with NaN for gaps.
            imputer: The strategy to score.
            spread: Standard deviation of each column, zero replaced by one.

        Returns:
            The standardized RMSE of each fold that hid at least one cell.
        """
        scores = []
        folds = imputer.folds(values, self.seed, self.folds)
        for index, fold in enumerate(folds):
            held, fitted = fold[1], fold[2]
            block = values[held].copy()
            # Hide each observed cell with probability `share`; the fold
            # index varies the draw.
            rng = randomness.Stream(
                seed=self.seed,
                component="detectors.imputation.holdout",
                index=index,
            ).spawn()
            rows, cols = numpy.nonzero(~numpy.isnan(block))
            chosen = rng.random(len(rows)) < self.share
            rows, cols = rows[chosen], cols[chosen]
            if len(rows) == 0:
                continue
            truth = block[rows, cols].copy()
            block[rows, cols] = numpy.nan
            filled = fitted.transform(block)
            diff = (filled[rows, cols] - truth) / spread[cols]
            scores.append(float(numpy.sqrt(numpy.mean(diff**2))))
        return scores
