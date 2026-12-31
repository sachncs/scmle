"""How much does the score move when something other than the model changes?

A single score hides three sources of movement, each answered separately:

* Training sensitivity: refit the same model with different random seeds and
  on different bootstrap resamples of the training rows. A large spread means
  the score reflects luck in training, so a "win" by that margin is not one.
* Evaluation sensitivity: score one fitted model on many different random
  held-out splits. The spread is how far the choice of split alone moves the
  metric; differences between models smaller than it should not be trusted.
* Performance sensitivity: score one fitted model while a growing amount of
  noise (in units of each numeric column's standard deviation) is added to
  the held-out features. The slope says how fast performance degrades.

Scorers follow scikit-learn: `scorer(estimator, features, target)` returns a
value where higher is better.
"""

from collections.abc import Callable
import dataclasses
import logging
from typing import Any
from typing import cast

import numpy
import pandas
from sklearn import model_selection

from scmle.contracts import errors
from scmle.contracts import models

logger = logging.getLogger(__name__)

MIN_ROWS = 40
NOISE_LEVELS = (0.0, 0.1, 0.25, 0.5, 1.0)
HELD_OUT = 0.3

Scorer = Callable[[Any, pandas.DataFrame, pandas.Series], float]


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Spread:
    """Distribution of a score over repeated runs.

    Attributes:
        scores: The individual scores.
        mean: Their mean.
        std: Sample standard deviation (0.0 for a single score).
        range: Largest minus smallest score.
    """

    scores: tuple[float, ...]
    mean: float
    std: float
    range: float

    @classmethod
    def summarise(cls, scores: list[float]) -> "Spread":
        """Summarizes repeated scores.

        Args:
            scores: The scores of the repeated runs; at least one.

        Returns:
            Their mean, sample standard deviation (0.0 for one score) and
            range.
        """
        values = numpy.asarray(scores, dtype=float)
        return cls(
            scores=tuple(float(v) for v in values),
            mean=float(values.mean()),
            std=float(values.std(ddof=1)) if len(values) > 1 else 0.0,
            range=float(values.max() - values.min()),
        )

    def encode(self) -> dict[str, Any]:
        """Returns the JSON-ready record.

        Returns:
            A mapping of the scores, mean, standard deviation and range.
        """
        return dataclasses.asdict(self)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Trials:
    """Repeated fits of one model on one dataset.

    Attributes:
        build: Creates an unfitted estimator.
        features: All rows' features.
        target: All rows' targets.
        scorer: Scores a fitted estimator; higher is better.
        repeats: Number of fits or splits in each repeated measure.
        seed: Base seed.
    """

    build: Callable[[], models.Estimator]
    features: pandas.DataFrame
    target: pandas.Series
    scorer: Scorer
    repeats: int = 10
    seed: int = 0

    def reseeded(self, seed: int) -> Any:
        """Builds a fresh estimator with its random seed set, when it has one.

        Args:
            seed: Value for its `random_state`, if it has that parameter.

        Returns:
            The new estimator.
        """
        model = self.build()
        if "random_state" in model.get_params():
            model.set_params(random_state=seed)
        return model

    def split(self, seed: int) -> tuple[numpy.ndarray, numpy.ndarray]:
        """Holds out `HELD_OUT` of the rows at random.

        Args:
            seed: Seed of the split.

        Returns:
            (training positions, held-out positions).
        """
        return cast(
            "tuple[numpy.ndarray, numpy.ndarray]",
            model_selection.train_test_split(
                numpy.arange(len(self.target)),
                test_size=HELD_OUT,
                random_state=seed,
            ),
        )

    def variability(self) -> tuple[Spread, Spread]:
        """Computes the spread over training seeds and bootstrap resamples.

        One fixed split (30% held out) is used so that only training varies.
        The seed spread refits on the same rows with `random_state` 0 to
        `repeats - 1`; the resample spread refits on bootstrap resamples of
        the training rows with `random_state` fixed at `seed`.

        Returns:
            (seed spread, resample spread).
        """
        train, test = self.split(self.seed)
        held = self.features.iloc[test], self.target.iloc[test]
        seeds = []
        resamples = []
        generator = numpy.random.default_rng(self.seed)
        for index in range(self.repeats):
            model = self.reseeded(index).fit(
                self.features.iloc[train], self.target.iloc[train]
            )
            seeds.append(self.scorer(model, *held))
            rows = generator.choice(train, size=len(train), replace=True)
            model = self.reseeded(self.seed).fit(
                self.features.iloc[rows], self.target.iloc[rows]
            )
            resamples.append(self.scorer(model, *held))
        return Spread.summarise(seeds), Spread.summarise(resamples)

    def resplit(self) -> Spread:
        """Computes the spread of the score over random train/test splits.

        Each split holds out 30% of the rows and the estimator's
        `random_state` is fixed at `seed`; split `i` uses `seed + i`.

        Returns:
            The spread of the held-out scores.
        """
        scores = []
        for index in range(self.repeats):
            train, test = self.split(self.seed + index)
            model = self.reseeded(self.seed).fit(
                self.features.iloc[train], self.target.iloc[train]
            )
            scores.append(
                self.scorer(
                    model, self.features.iloc[test], self.target.iloc[test]
                )
            )
        return Spread.summarise(scores)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Jitter:
    """A fitted model scored as noise is added to its held-out features.

    Attributes:
        model: A fitted estimator.
        features: Held-out features.
        target: Held-out targets.
        scorer: Scores a fitted estimator; higher is better.
        levels: Noise levels, in standard deviations of each column.
        repeats: Noise draws averaged at each nonzero level.
        seed: Seed of the noise.
    """

    model: Any
    features: pandas.DataFrame
    target: pandas.Series
    scorer: Scorer
    levels: tuple[float, ...] = NOISE_LEVELS
    repeats: int = 5
    seed: int = 0

    @staticmethod
    def noisy(
        features: pandas.DataFrame,
        level: float,
        generator: numpy.random.Generator,
    ) -> pandas.DataFrame:
        """Adds Gaussian noise of `level` deviations to numeric columns.

        Args:
            features: Rows to perturb.
            level: Noise standard deviation, in units of each column's own
                standard deviation.
            generator: Source of the noise.

        Returns:
            A perturbed copy; non-numeric columns are unchanged.
        """
        result = features.copy()
        for name in result.select_dtypes("number").columns:
            scale = float(result[name].std())
            if not numpy.isfinite(scale):
                scale = 0.0
            result[name] = result[name] + generator.normal(
                0.0, level * scale, len(result)
            )
        return result

    def collapse(
        self, level: float, generator: numpy.random.Generator
    ) -> float:
        """Averages the scores of the noise draws at one level.

        Args:
            level: The noise level; zero is scored once.
            generator: Source of the noise.

        Returns:
            The mean score over the draws.
        """
        draws = 1 if level == 0 else self.repeats
        scores: list[float] = []
        while len(scores) < draws:
            scores.append(
                self.scorer(
                    self.model,
                    self.noisy(self.features, level, generator),
                    self.target,
                )
            )
        return float(numpy.mean(scores))

    def curve(self) -> tuple[dict[float, float], float]:
        """Scores the model at every noise level.

        Returns:
            (mean score per noise level, least-squares slope of score on
            level).
        """
        generator = numpy.random.default_rng(self.seed)
        found = {
            level: self.collapse(level, generator) for level in self.levels
        }
        slope = float(numpy.polyfit(list(found), list(found.values()), 1)[0])
        return found, slope


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Sensitivity:
    """The three sensitivities of one model on one dataset.

    Attributes:
        seed: Spread over training seeds (same rows, same test rows).
        resample: Spread over bootstrap resamples of the training rows.
        split: Spread over random train/test splits.
        noise: Mean score at each added-noise level.
        decay: Least-squares slope of the score on the noise level, so
            negative when noise hurts.
    """

    seed: Spread
    resample: Spread
    split: Spread
    noise: dict[float, float]
    decay: float

    @classmethod
    def analyze(cls, trials: Trials) -> "Sensitivity":
        """Computes training, evaluation and performance sensitivity of a model.

        The noise curve is computed for a model fitted on the 70% training
        part of the same split as `Trials.variability`, scored on the
        held-out 30% with the default noise levels and draws.

        Args:
            trials: The model builder, the rows, the scorer, the repeats and
                the base seed.

        Returns:
            The three spreads, the noise curve and its slope.

        Raises:
            InputError: With fewer than `MIN_ROWS` rows.
        """
        if len(trials.target) < MIN_ROWS:
            logger.debug(
                "sensitivity refused: %d rows, %d needed",
                len(trials.target),
                MIN_ROWS,
            )
            raise errors.InputError(
                f"sensitivity analysis needs {MIN_ROWS}+ rows"
            )
        seeds, resamples = trials.variability()
        splits = trials.resplit()
        train, test = trials.split(trials.seed)
        model = trials.reseeded(trials.seed).fit(
            trials.features.iloc[train], trials.target.iloc[train]
        )
        curve, slope = Jitter(
            model=model,
            features=trials.features.iloc[test],
            target=trials.target.iloc[test],
            scorer=trials.scorer,
            seed=trials.seed,
        ).curve()
        logger.info("sensitivity measured over %d repeats", trials.repeats)
        return cls(
            seed=seeds,
            resample=resamples,
            split=splits,
            noise=curve,
            decay=slope,
        )

    def encode(self) -> dict[str, Any]:
        """Returns the JSON-ready record.

        Returns:
            A mapping of the three spreads as mappings, the noise curve
            keyed by the level as text, and the decay.
        """
        return {
            "seed": self.seed.encode(),
            "resample": self.resample.encode(),
            "split": self.split.encode(),
            "noise": {str(k): v for k, v in self.noise.items()},
            "decay": self.decay,
        }

    def dominant(self) -> str:
        """Returns which source moves the score most: seed, resample or split.

        Returns:
            The name of the spread with the largest standard deviation.
        """
        spreads = {
            "seed": self.seed.std,
            "resample": self.resample.std,
            "split": self.split.std,
        }
        return max(spreads, key=lambda name: spreads[name])
