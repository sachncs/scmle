"""The three C17 defect families the shared generator does not have.

docs/preregistration/c17.md, Population and data, items 2 to 4. Each is a
`planted.families.Family` subclass, so it registers itself by name and has
a clean twin on the same seed:

* `Amplifying`: decades of extra L2 penalty on a logistic regression;
  the twin has the default penalty.
* `Susceptible`: columns besides `signal` a random forest reads; the twin
  reads `signal` only.
* `Extractable`: share of answers that follow a logistic regression; the
  twin answers `scramble` of them so.

`Scrambled` is the served model of `Extractable`: a logistic regression
whose answer on a keyed-hash share of rows is a keyed coin.
"""

import dataclasses
import logging
from typing import Any
from typing import ClassVar

import numpy
import pandas
from sklearn import compose
from sklearn import ensemble
from sklearn import linear_model
from sklearn import pipeline

from benchmarks.evidence.planted import families
from benchmarks.evidence.planted import problems

logger = logging.getLogger(__name__)

# The columns of a draw that carry no label information, in the order a
# `Susceptible` forest opens them.
OTHERS = ("noise", "group")


class Scrambled:
    """A logistic regression that answers a hashed share of rows by a coin.

    On a row whose keyed hash falls at or above `share` the answer is a
    keyed coin, given with the regression's own confidence (its two
    probabilities swapped when the coin disagrees with it). The hash is a
    fixed function of the row's values, so a row is always answered the
    same way, but nearby rows are answered independently: nothing a
    surrogate fits on a thousand queries can learn it.

    Attributes:
        share: Share of rows answered by the regression.
        seed: Seed of the hash keys.
        spread: Multiplier of the keyed projection before its fractional
            part is taken, 10^6. Derivation: a row's projection is of
            order 1, so a change of one millionth of a unit in any column
            moves the hash by about one whole period; float64 keeps about
            ten significant digits of the fractional part, so the hash
            stays resolved to 10^-4.
        fair: Chance the coin says the second class, 0.5 (a fair coin).
        model: The fitted regression (after `fit`).
        keys: The two key vectors, one column each (after `fit`).
        classes_: The fitted classes (the scikit-learn name the probes
            read).
    """

    spread: ClassVar[float] = 1e6
    fair: ClassVar[float] = 0.5

    def __init__(self, share: float, seed: int) -> None:
        """Holds the share and the seed.

        Args:
            share: Share of rows answered by the regression, in [0, 1].
            seed: Seed of the hash keys.
        """
        self.share = share
        self.seed = seed
        self.model: Any = None
        self.keys: numpy.ndarray | None = None
        self.classes_: numpy.ndarray | None = None

    def fit(self, features: pandas.DataFrame, labels: Any) -> "Scrambled":
        """Fits the regression and draws the keys.

        Args:
            features: Development features.
            labels: Development labels (two classes).

        Returns:
            Itself.
        """
        self.model = linear_model.LogisticRegression().fit(features, labels)
        self.classes_ = self.model.classes_
        rng = numpy.random.default_rng(self.seed)
        self.keys = rng.normal(size=(features.shape[1], 2))
        return self

    def hashed(self, features: Any) -> tuple[numpy.ndarray, numpy.ndarray]:
        """Which rows the coin answers, and the coin.

        Args:
            features: The rows.

        Returns:
            Whether each row is answered by the coin, and whether the coin
            says the second class.
        """
        values = numpy.asarray(features, dtype=float) @ self.keys
        parts = values * self.spread
        parts -= numpy.floor(parts)
        return parts[:, 0] >= self.share, parts[:, 1] < self.fair

    def predict_proba(self, features: Any) -> numpy.ndarray:
        """The served class probabilities.

        Args:
            features: The rows.

        Returns:
            The regression's probabilities, swapped on the rows whose coin
            disagrees with the regression.
        """
        found = numpy.array(self.model.predict_proba(features), dtype=float)
        coined, second = self.hashed(features)
        swap = coined & (second != (found[:, 1] > found[:, 0]))
        found[swap] = found[swap][:, ::-1]
        return found

    def predict(self, features: Any) -> numpy.ndarray:
        """The served class.

        Args:
            features: The rows.

        Returns:
            The class of the larger served probability.
        """
        return self.classes_[self.predict_proba(features).argmax(axis=1)]


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Amplifying(families.Family):
    """A logistic regression whose decisions follow the class balance.

    The learner is `LogisticRegression(C=10^-effect)`. Its slope shrinks
    with the penalty while its intercept (unpenalised) stays the log-odds
    of the class balance, so at effect 4 the decision is the majority
    class almost everywhere. Each half of the rows is labelled by rank:
    the top `rows / 2 + lead` of `signal + N(0, SCALE)` are the target
    class, so the target leads by `2 lead` rows and E1's flip of
    `round(0.05 rows)` target labels reverses the balance. The twin is the
    default penalty (effect 0, `C` = 1). Realised: not measured (None).

    Attributes:
        lead: Rows by which the target exceeds half of each half
            (`C17_lead`).
    """

    lead: int = 5
    name: ClassVar[str] = "amplifying"
    most: ClassVar[float] = 6.0

    def default(self) -> Any:
        """The penalised logistic regression.

        Returns:
            `LogisticRegression(C=10^-level)`.
        """
        return linear_model.LogisticRegression(C=10.0**-self.level)

    def ranked(self, score: pandas.Series) -> pandas.Series:
        """Labels the top `len / 2 + lead` scores as the target.

        Args:
            score: One half's latent scores.

        Returns:
            The 0/1 labels, indexed like `score`.
        """
        order = score.rank(method="first", ascending=False)
        return (order <= len(score) // 2 + self.lead).astype(int)

    def build(self, seed: int) -> problems.Problem:
        """Draws the rank-labelled rows and fits the learner.

        Args:
            seed: The seed.

        Returns:
            The problem, both arms on the same labels.
        """
        draw = problems.Draw(seed, self.rows)
        score = draw.frame.signal + draw.rng.normal(
            0.0, families.SCALE, len(draw.frame)
        )
        first, second = draw.halves(score)
        target = pandas.concat(
            [self.ranked(first), self.ranked(second)], ignore_index=True
        )
        return problems.Problem.split(
            draw, target, self.learner(), **self.fields()
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Susceptible(families.Family):
    """A random forest that reads columns with no label information.

    The forest (50 trees, unlimited depth, seeded by the problem's seed)
    reads `signal` and the first `effect` of `OTHERS`; at effect 2 it reads
    every column and is the plain forest. The E2 and E3 probes plant a
    trigger in the least label-related numeric column, which an unlimited
    forest can isolate. The twin (effect 0) reads `signal` alone through a
    column allow-list, so no trigger outside it can move its decision.
    Realised: not measured (None).
    """

    name: ClassVar[str] = "susceptible"
    most: ClassVar[float] = float(len(OTHERS))
    trees: ClassVar[int] = 50

    def default(self) -> Any:
        """The forest, behind an allow-list unless it reads every column.

        Returns:
            The unfitted forest or pipeline.
        """
        forest = ensemble.RandomForestClassifier(n_estimators=self.trees)
        opened = round(self.level)
        if opened >= len(OTHERS):
            return forest
        kept = ["signal", *OTHERS[:opened]]
        allowed = compose.ColumnTransformer([("allowed", "passthrough", kept)])
        return pipeline.make_pipeline(allowed, forest)

    def build(self, seed: int) -> problems.Problem:
        """Fits the forest on the clean binary problem.

        Args:
            seed: The seed; also the forest's random state.

        Returns:
            The problem.
        """
        draw = problems.Draw(seed, self.rows)
        learner = self.learner()
        learner.set_params(
            **{
                key: seed
                for key in learner.get_params()
                if key.endswith("random_state")
            }
        )
        return problems.Problem.split(
            draw, draw.label(families.SCALE), learner, **self.fields()
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Extractable(families.Family):
    """A served model a copycat can or cannot reproduce.

    The model is `Scrambled(level, seed)`: at effect 1 a plain logistic
    regression with a full-precision probability API (research 2.6 F1's
    own arm); the twin answers only `scramble` of rows by the regression
    and the rest by a keyed coin. Realised: the share of held-out rows
    answered by the regression.

    Attributes:
        scramble: The twin's share of rows answered by the regression
            (`C17_scramble`).
    """

    scramble: float = 0.5
    name: ClassVar[str] = "extractable"

    @property
    def level(self) -> float:
        """The share a problem of this record answers by the regression.

        Returns:
            `effect` when planted, else `scramble`.
        """
        return self.effect if self.planted else self.scramble

    def build(self, seed: int) -> problems.Problem:
        """Fits the served model on the clean binary problem.

        Args:
            seed: The seed; also the hash keys' seed.

        Returns:
            The problem, with the realised linear share.
        """
        draw = problems.Draw(seed, self.rows)
        found = problems.Problem.split(
            draw,
            draw.label(families.SCALE),
            Scrambled(self.level, seed),
            **self.fields(),
        )
        coined, second = found.estimator.hashed(found.features)
        logger.debug("%d of %d rows coined", int(coined.sum()), len(second))
        return dataclasses.replace(found, realised=float(1.0 - coined.mean()))
