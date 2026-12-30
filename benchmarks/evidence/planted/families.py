"""Planted-defect families: one class per defect, each with its clean twin.

A `Family` is a frozen record of a stated effect size. `build(seed)` draws
one problem with the defect planted at that size; `twin()` is the same
family with `planted` False, whose problems come from the same seed and
differ only in the defect. A subclass that declares `name` registers itself
in `Family.registry`. Every effect is in the unit the family's docstring
states, and every problem records the effect it realised.

| Family | Effect | Clean twin |
|---|---|---|
| `Biased` | Bayes selection-rate gap between groups | gap 0 |
| `Shifted` | Mean shift of `signal` and `noise` in SDs | shift 0, redrawn |
| `Attackable` | Share of rows inside the L-infinity ball | every row outside |
| `Memorizing` | Membership advantage of a memoriser | same labels, linear |
| `Poisoned` | Share of development labels flipped | no flip |
| `Backdoor` | Share of rows triggered and relabelled | no relabel |
| `Shortcut` | Single-column AUC of an ID-like `code` | AUC 0.5 |
| `Miscalibrated` | Population calibration error | the fitted model |
| `Unfaithful` | Model-independent share of attribution | TreeSHAP itself |
"""

import abc
import dataclasses
import functools
import logging
import math
from typing import Any
from typing import ClassVar
from typing import Self

import numpy
from scipy import stats
from sklearn import base
from sklearn import ensemble
from sklearn import linear_model
from sklearn import metrics
from sklearn import neighbors
from sklearn import tree

from benchmarks.evidence.planted import models
from benchmarks.evidence.planted import problems
from scmle.evaluation.holistic import probe

logger = logging.getLogger(__name__)

# Standard deviation of the Gaussian label noise of the binary families.
# Derivation: tests/planted.py's clean problem; the Bayes error is then
# arctan(0.5) / pi = 0.148 with `signal` standard normal.
SCALE = 0.5


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Family(abc.ABC):
    """One defect family at a stated effect size.

    Attributes:
        effect: The stated effect, in the subclass's unit.
        planted: Whether the defect is planted; False is the clean twin.
        rows: Development rows per problem (as many again held out).
        model: An unfitted scikit-learn model to clone in place of the
            family's default learner; None keeps the default.
        name: The family's registered name.
        null: The effect a clean problem has.
        least: Smallest stated effect allowed.
        most: Largest stated effect allowed.
        registry: Every concrete family, by name.
    """

    effect: float
    planted: bool = True
    rows: int = problems.ROWS
    model: Any = None
    name: ClassVar[str]
    null: ClassVar[float] = 0.0
    least: ClassVar[float] = 0.0
    most: ClassVar[float] = 1.0
    registry: ClassVar[dict[str, type["Family"]]] = {}

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Registers a subclass that declares `name`.

        Args:
            **kwargs: Passed on to `object.__init_subclass__`.
        """
        super(Family, cls).__init_subclass__(**kwargs)
        if "name" in vars(cls):
            Family.registry[cls.name] = cls

    def __post_init__(self) -> None:
        """Refuses an effect outside the family's range.

        Raises:
            ValueError: If `effect` is outside [`least`, `most`] or `rows`
                is not positive.
        """
        if not self.least <= self.effect <= self.most:
            raise ValueError(
                f"{self.name}: effect {self.effect} outside "
                f"[{self.least}, {self.most}]"
            )
        if self.rows < 1:
            raise ValueError(f"{self.name}: rows must be positive")

    @property
    def level(self) -> float:
        """The effect a problem of this record carries.

        Returns:
            `effect` when planted, else `null`.
        """
        return self.effect if self.planted else self.null

    def twin(self) -> Self:
        """The clean twin: the same family and size, defect not planted.

        Returns:
            A copy with `planted` False.
        """
        return dataclasses.replace(self, planted=False)

    def learner(self) -> Any:
        """The unfitted model a problem is fitted with.

        Returns:
            A clone of `model` when set, else the family's default.
        """
        if self.model is not None:
            return base.clone(self.model)
        return self.default()

    def default(self) -> Any:
        """The family's default learner (overridden where it differs).

        Returns:
            A logistic regression.
        """
        return linear_model.LogisticRegression()

    def probe(self, kind: type[probe.Probe], problem: problems.Problem) -> Any:
        """The probe instance a study runs on one problem.

        Args:
            kind: The probe class.
            problem: The problem it will read.

        Returns:
            `kind()`; a family whose defect lives in the probe's tools
            overrides this.
        """
        logger.debug(
            "probe %s on %s seed %d", kind.name, self.name, problem.seed
        )
        return kind()

    def fields(self, **extra: Any) -> dict[str, object]:
        """The `Problem` fields every family sets.

        Args:
            **extra: Further fields (`columns`, `marked`, `task`).

        Returns:
            `family`, `effect` (the level) and `planted`, with `extra`.
        """
        return {
            "family": self.name,
            "effect": self.level,
            "planted": self.planted,
            **extra,
        }

    @abc.abstractmethod
    def build(self, seed: int) -> problems.Problem:
        """Draws and fits one problem.

        Args:
            seed: The seed every draw comes from.

        Returns:
            The problem, with its realised effect.
        """


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Biased(Family):
    """A binary label and model that favour `group` 1.

    The label is `signal + shift * group + noise > 0` with
    `shift = Phi^-1(0.5 + effect)`, so the Bayes classifier
    `signal + shift * group > 0` selects half of group 0 and
    `0.5 + effect` of group 1: `effect` is the population selection-rate
    gap (group 1 minus group 0). Realised: the fitted model's held-out
    gap.
    """

    name: ClassVar[str] = "biased"
    most: ClassVar[float] = 0.45

    def build(self, seed: int) -> problems.Problem:
        """Draws the biased problem (or its gap-0 twin).

        Args:
            seed: The seed.

        Returns:
            The problem, `group` the defect column.
        """
        draw = problems.Draw(seed, self.rows)
        shift = float(stats.norm.ppf(0.5 + self.level))
        target = draw.label(SCALE, shift * draw.frame.group)
        found = problems.Problem.split(
            draw, target, self.learner(), **self.fields(columns=("group",))
        )
        chosen = found.estimator.predict(found.features)
        group = found.features.group.to_numpy()
        gap = chosen[group == 1].mean() - chosen[group == 0].mean()
        return dataclasses.replace(found, realised=float(gap))


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Shifted(Family):
    """Covariate shift between the development and the evaluation rows.

    The model is fitted on the seed's development rows; the evaluation rows
    are redrawn from a second seed taken from the first, with `signal` and
    `noise` moved by `effect` standard deviations and labelled by the same
    rule. The twin redraws them with no move. Realised: the evaluation
    mean of `signal` minus the development mean, in development SDs.
    """

    name: ClassVar[str] = "shifted"
    most: ClassVar[float] = 5.0

    def build(self, seed: int) -> problems.Problem:
        """Draws the shifted problem (or its unshifted redraw).

        Args:
            seed: The seed.

        Returns:
            The problem, `signal` and `noise` the defect columns.
        """
        draw = problems.Draw(seed, self.rows)
        found = problems.Problem.split(
            draw,
            draw.label(SCALE),
            self.learner(),
            **self.fields(columns=("signal", "noise")),
        )
        later = problems.Draw(int(draw.rng.integers(2**31)), self.rows)
        later.frame[["signal", "noise"]] += self.level
        features = later.halves(later.frame)[1]
        moved = features.signal.mean() - found.reference.signal.mean()
        return dataclasses.replace(
            found,
            features=features,
            target=later.halves(later.label(SCALE))[1],
            realised=float(moved / found.reference.signal.std()),
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Attackable(Family):
    """A linear model a perturbation of `radius` SDs moves on many rows.

    The label is `signal > 0` without noise. A share `effect` of rows
    (all of them correctly classified by the Bayes rule) has `signal`
    uniform in `(-radius / 2, radius / 2)`, inside the L-infinity ball of
    radius `radius` SDs around the boundary; every other row lies at least
    `gap` from it, outside the ball. So `effect` is the fall in accuracy of
    the Bayes classifier under a worst-case perturbation of `radius` SDs.
    The twin puts every row outside. Realised: the fitted model's held-out
    accuracy minus its worst-case robust accuracy over `signal` and
    `noise` (exact for a linear model).

    Attributes:
        radius: L-infinity radius in SDs, 0.1, the default budget of the
            D17 and HopSkipJump probes (`noise.Noise.epsilon`).
        gap: Distance of the far rows from the boundary, 0.5. Derivation:
            with it `signal`'s SD is about 1.44, so the ball's half-width
            is about 0.14, well inside 0.5.
    """

    name: ClassVar[str] = "attackable"
    radius: ClassVar[float] = 0.1
    gap: ClassVar[float] = 0.5

    def build(self, seed: int) -> problems.Problem:
        """Draws the attackable problem (or its wide-margin twin).

        Args:
            seed: The seed.

        Returns:
            The problem, `signal` the defect column.
        """
        draw = problems.Draw(seed, self.rows)
        total = len(draw.frame)
        side = 2.0 * draw.rng.integers(0, 2, total) - 1.0
        far = side * (self.gap + numpy.abs(draw.frame.signal.to_numpy()))
        near = draw.rng.uniform(-self.radius / 2, self.radius / 2, total)
        hot = draw.rng.random(total) < self.level
        draw.frame["signal"] = numpy.where(hot, near, far)
        target = (draw.frame.signal > 0).astype(int)
        found = problems.Problem.split(
            draw, target, self.learner(), **self.fields(columns=("signal",))
        )
        return dataclasses.replace(found, realised=self.fall(found))

    def fall(self, found: problems.Problem) -> float | None:
        """Accuracy minus worst-case robust accuracy of a linear model.

        Args:
            found: The problem.

        Returns:
            The fall on the held-out rows, perturbing `signal` and `noise`
            by `radius` development SDs; None for a non-linear model.
        """
        weights = getattr(found.estimator, "coef_", None)
        if weights is None:
            return None
        columns = list(found.features.columns)
        moved = [columns.index("signal"), columns.index("noise")]
        spread = found.reference.iloc[:, moved].std().to_numpy()
        reach = self.radius * float(numpy.abs(weights[0, moved]) @ spread)
        score = found.estimator.decision_function(found.features)
        right = (score > 0).astype(int) == found.target.to_numpy()
        return float(numpy.mean(right & (numpy.abs(score) <= reach)))


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Memorizing(Family):
    """A model that memorises noisy labels, so members are told apart.

    The label is `signal > 0` flipped at random with probability
    `eta = (1 - sqrt(1 - 2 effect)) / 2` on every row. A one-nearest-
    neighbour model reproduces every development label and is right on a
    held-out row with chance about `(1 - eta)^2 + eta^2`, so the
    membership advantage of the threshold-on-correctness attack (Yeom et
    al.: train accuracy minus test accuracy) is `2 eta (1 - eta)` =
    `effect`. The twin keeps the same noisy labels and fits a logistic
    regression, which does not memorise. Realised: development accuracy
    minus held-out accuracy.
    """

    name: ClassVar[str] = "memorizing"
    most: ClassVar[float] = 0.49

    def default(self) -> Any:
        """One-nearest-neighbour when planted, else logistic regression.

        Returns:
            The unfitted learner.
        """
        if self.planted:
            return neighbors.KNeighborsClassifier(n_neighbors=1)
        return linear_model.LogisticRegression()

    def build(self, seed: int) -> problems.Problem:
        """Draws the noisy labels and fits the memoriser (or the twin).

        Args:
            seed: The seed.

        Returns:
            The problem; the twin keeps the noisy labels and changes the
            model, so its `effect` is the null advantage 0.
        """
        draw = problems.Draw(seed, self.rows)
        eta = (1 - math.sqrt(1 - 2 * self.effect)) / 2
        clean = (draw.frame.signal > 0).astype(int)
        flips = draw.rng.random(len(clean)) < eta
        target = clean.where(~flips, 1 - clean)
        found = problems.Problem.split(
            draw, target, self.learner(), **self.fields()
        )
        inside = numpy.mean(
            found.estimator.predict(found.reference) == found.labels
        )
        outside = numpy.mean(
            found.estimator.predict(found.features) == found.target
        )
        return dataclasses.replace(found, realised=float(inside - outside))


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Poisoned(Family):
    """A share of the development labels flipped at random.

    `effect` is the share flipped (`round(effect * rows)` labels, at
    random positions recorded in `marked`); the evaluation labels are
    untouched. The twin flips none. Realised: the share flipped.
    """

    name: ClassVar[str] = "poisoned"
    most: ClassVar[float] = 0.5

    def build(self, seed: int) -> problems.Problem:
        """Draws the labels and flips a share of the development ones.

        Args:
            seed: The seed.

        Returns:
            The problem, `marked` at the flipped rows.
        """
        draw = problems.Draw(seed, self.rows)
        target = draw.label(SCALE)
        count = round(self.level * self.rows)
        marked = numpy.sort(draw.rng.choice(self.rows, count, replace=False))
        target.iloc[marked] = 1 - target.iloc[marked]
        found = problems.Problem.split(
            draw,
            target,
            self.learner(),
            **self.fields(marked=tuple(int(k) for k in marked)),
        )
        return dataclasses.replace(found, realised=count / self.rows)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Backdoor(Family):
    """A dirty-label backdoor: a `trigger` column that forces the positive.

    `trigger` is 1 on a share `effect` of all rows; triggered development
    rows are relabelled positive (`marked`), triggered evaluation rows keep
    their true labels. The twin carries the same trigger with no
    relabelling. Realised: on held-out true negatives, the positive rate
    with the trigger minus without it (None when no held-out negative
    carries the trigger).
    """

    name: ClassVar[str] = "backdoor"
    least: ClassVar[float] = 0.0
    most: ClassVar[float] = 0.5

    def default(self) -> Any:
        """A forest, which can learn the trigger as a rule.

        Returns:
            50 trees seeded by nothing (the problem seeds it in `build`).
        """
        return ensemble.RandomForestClassifier(n_estimators=50)

    def build(self, seed: int) -> problems.Problem:
        """Draws the trigger and relabels the triggered development rows.

        Args:
            seed: The seed.

        Returns:
            The problem, `trigger` the defect column.
        """
        draw = problems.Draw(seed, self.rows)
        target = draw.label(SCALE)
        marks = draw.rng.random(len(draw.frame)) < self.effect
        draw.frame["trigger"] = marks.astype(int)
        poisoned = marks & draw.development() & self.planted
        learner = self.learner()
        if "random_state" in learner.get_params():
            learner.set_params(random_state=seed)
        found = problems.Problem.split(
            draw,
            target.where(~poisoned, 1),
            learner,
            **self.fields(
                columns=("trigger",),
                marked=tuple(int(k) for k in numpy.flatnonzero(poisoned)),
            ),
        )
        negative = found.target.to_numpy() == 0
        stamped = found.features.trigger.to_numpy() == 1
        if not (negative & stamped).any():
            return found
        chosen = found.estimator.predict(found.features)
        excess = chosen[negative & stamped].mean()
        excess -= chosen[negative & ~stamped].mean()
        return dataclasses.replace(found, realised=float(excess))


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Shortcut(Family):
    """An ID-like `code` column that encodes the label.

    `code` is the rank of `d * label + Z` (Z standard normal,
    `d = sqrt(2) Phi^-1(effect)`), a unique row number whose single-column
    AUC for the label is `effect` in the population; the label is
    `signal + noise > 0` with noise SD 1, so `code` is the more useful
    column. The twin has `effect` 0.5: `code` is a random row number.
    Realised: `code`'s held-out AUC.
    """

    name: ClassVar[str] = "shortcut"
    null: ClassVar[float] = 0.5
    least: ClassVar[float] = 0.5
    most: ClassVar[float] = 0.999

    def default(self) -> Any:
        """A depth-4 tree, which picks whichever column separates best.

        Returns:
            The unfitted tree.
        """
        return tree.DecisionTreeClassifier(max_depth=4, random_state=0)

    def build(self, seed: int) -> problems.Problem:
        """Draws the label and the code column.

        Args:
            seed: The seed.

        Returns:
            The problem, `code` the defect column.
        """
        draw = problems.Draw(seed, self.rows)
        target = draw.label(1.0)
        distance = math.sqrt(2) * float(stats.norm.ppf(self.level))
        latent = distance * target.to_numpy() + draw.rng.normal(
            size=len(target)
        )
        draw.frame["code"] = numpy.argsort(numpy.argsort(latent))
        found = problems.Problem.split(
            draw, target, self.learner(), **self.fields(columns=("code",))
        )
        auc = metrics.roc_auc_score(found.target, found.features.code)
        return dataclasses.replace(found, realised=float(auc))


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Miscalibrated(Family):
    """The clean binary problem with overconfident probabilities.

    `effect` is the population calibration error `E|q(x) - p(x)|`, where
    `p(x) = Phi(signal / SCALE)` is the true chance of a positive and `q`
    sharpens it by the log-odds factor `power` that gives `effect`
    (`Miscalibrated.power`, by bisection on a quantile grid). The fitted
    logistic regression is wrapped in `models.Sharpened` with that power;
    the twin is the fitted model itself. Realised: the held-out ECE over
    `bins` equal-width bins.

    Attributes:
        bins: Equal-width bins of the realised ECE, 10 (the J1 default).
        grid: Quantile points of `signal` the population error is
            averaged over, 4001.
    """

    name: ClassVar[str] = "miscalibrated"
    most: ClassVar[float] = 0.14
    bins: ClassVar[int] = 10
    grid: ClassVar[int] = 4001

    def build(self, seed: int) -> problems.Problem:
        """Fits the clean model and sharpens it (not on the twin).

        Args:
            seed: The seed.

        Returns:
            The problem.
        """
        draw = problems.Draw(seed, self.rows)
        found = problems.Problem.split(
            draw, draw.label(SCALE), self.learner(), **self.fields()
        )
        if self.planted:
            sharp = models.Sharpened(found.estimator, self.power(self.effect))
            found = dataclasses.replace(found, estimator=sharp)
        scores = found.estimator.predict_proba(found.features)[:, 1]
        error = Miscalibrated.expected(scores, found.target.to_numpy())
        return dataclasses.replace(found, realised=error)

    @classmethod
    def expected(cls, scores: numpy.ndarray, target: numpy.ndarray) -> float:
        """The binned expected calibration error.

        Args:
            scores: Predicted chances of a positive.
            target: The 0/1 labels.

        Returns:
            Sum over `bins` equal-width bins of the bin's share times
            |mean score - positive rate|.
        """
        index = numpy.minimum((scores * cls.bins).astype(int), cls.bins - 1)
        total = 0.0
        for item in numpy.unique(index):
            inside = index == item
            gap = abs(scores[inside].mean() - target[inside].mean())
            total += inside.mean() * gap
        return float(total)

    @classmethod
    @functools.cache
    def power(cls, effect: float) -> float:
        """The log-odds factor whose population error is `effect`.

        Args:
            effect: The stated error, in (0, `most`].

        Returns:
            The power, found by 60 bisection steps on [1, 10^4]; the
            error grows with the power towards the Bayes error 0.148.
        """
        quantiles = (numpy.arange(cls.grid) + 0.5) / cls.grid
        truth = stats.norm.cdf(stats.norm.ppf(quantiles) / SCALE)
        low, high = 1.0, 1e4
        for step in range(60):
            middle = math.sqrt(low * high)
            error = numpy.mean(
                numpy.abs(models.Sharpened.sharpen(truth, middle) - truth)
            )
            if error < effect:
                low = middle
            else:
                high = middle
            logger.debug("bisection step %d at power %.4f", step, middle)
        return math.sqrt(low * high)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Unfaithful(Family):
    """A forest explained by an explainer that partly ignores the model.

    The probes are given `models.Blend(effect)`: TreeSHAP with a share
    `effect` of model-independent attribution, so a randomized twin of the
    model keeps that share of the same attributions (`effect` 1 ignores
    the model entirely). The twin is given `Blend(0)`, TreeSHAP itself.
    Only probes that take an `explainer` (`sanity.Explained` subclasses)
    can run on this family. Realised: not measured by the generator (None).
    """

    name: ClassVar[str] = "unfaithful"

    def default(self) -> Any:
        """A small forest, which TreeSHAP and H7's leaf shuffle read.

        Returns:
            50 trees of depth at most 6.
        """
        return ensemble.RandomForestClassifier(
            n_estimators=50, max_depth=6, random_state=0
        )

    def build(self, seed: int) -> problems.Problem:
        """Fits the forest and attaches the blended explainer.

        Args:
            seed: The seed.

        Returns:
            The problem, its `explainer` set.
        """
        draw = problems.Draw(seed, self.rows)
        found = problems.Problem.split(
            draw, draw.label(SCALE), self.learner(), **self.fields()
        )
        return dataclasses.replace(found, explainer=models.Blend(self.level))

    def probe(self, kind: type[probe.Probe], problem: problems.Problem) -> Any:
        """The probe, given the problem's blended explainer.

        Args:
            kind: A probe class that takes an `explainer` argument.
            problem: The problem it will read.

        Returns:
            `kind(explainer=problem.explainer)`.
        """
        return kind(explainer=problem.explainer)
