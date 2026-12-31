"""The C16 planted defects the generator lacks, each with its clean twin.

docs/preregistration/c16.md, Population and data, items 2 to 6. Each
family subclasses `planted.families.Family`, registers itself by name and
builds a `planted.problems.Problem` whose defect is stated in the family's
unit; its `twin()` is the same draw without the defect. The model
wrappers keep everything of the fitted logistic regression but the
planted part, and `Spoiler` is the evidence-only mitigation the CM13 study
checks (registered under no catalogue id, so the coverage matrix never
sees it).
"""

import dataclasses
import logging
import math
from typing import Any
from typing import ClassVar

import numpy
import pandas
from scipy import stats
from sklearn import base

from benchmarks.evidence.planted import families
from benchmarks.evidence.planted import models
from benchmarks.evidence.planted import problems
from scmle.evaluation import diagnostics
from scmle.evaluation.fairness import harm
from scmle.evaluation.fairness import mitigation
from scmle.evaluation.holistic import probe

logger = logging.getLogger(__name__)

# The Bayes true positive rate of the label `signal + e > 0` with
# `e ~ N(0, SCALE^2)` and the classifier `signal > 0`: P(both positive) /
# P(label positive) = 0.5 + arcsin(1 / sqrt(1 + SCALE^2)) / pi = 0.852.
TPR = 0.5 + math.asin(1 / math.sqrt(1 + families.SCALE**2)) / math.pi
# The sensitive columns of an intersectional problem.
CROSSED = ("group", "band")
# Mixed into the input's seed for the spoiler's random choice of rows, so it
# never repeats a stream the probes draw from the same seed.
SALT = 1316


class Withholding(base.ClassifierMixin, base.BaseEstimator):
    """A classifier that withholds some of group 0's positive predictions.

    A row of group 0 predicted positive is predicted negative when
    `Phi(noise) < share`. `noise` does not drive the label, so the rows
    withheld are a random share of the positives and the true positive rate
    of group 0 falls by `share` times its own. Withheld rows' class
    probabilities are swapped, so scores and labels agree.

    Attributes:
        estimator: The unfitted base classifier.
        share: Chance a group 0 positive prediction is withheld.
        fitted: The fitted base classifier (after `fit`).
        classes_: The base classifier's classes (after `fit`).
    """

    def __init__(self, estimator: Any = None, share: float = 0.0) -> None:
        """Stores the parameters (scikit-learn convention).

        Args:
            estimator: The unfitted base classifier.
            share: Chance a group 0 positive prediction is withheld.
        """
        self.estimator = estimator
        self.share = share

    def fit(
        self, features: pandas.DataFrame, labels: Any, **options: Any
    ) -> "Withholding":
        """Fits a copy of the base classifier.

        Args:
            features: The rows.
            labels: Their labels.
            **options: Passed to the base `fit` (sample weights).

        Returns:
            Itself.
        """
        self.fitted = base.clone(self.estimator).fit(
            features, labels, **options
        )
        self.classes_ = self.fitted.classes_
        return self

    def withheld(self, features: pandas.DataFrame) -> numpy.ndarray:
        """Rows whose positive prediction would be withheld.

        Args:
            features: The rows.

        Returns:
            True on group 0 rows with `Phi(noise) < share` that the base
            predicts positive.
        """
        chosen = numpy.asarray(self.fitted.predict(features)) == 1
        group = features[problems.SENSITIVE[0]].to_numpy()
        drawn = stats.norm.cdf(features["noise"].to_numpy()) < self.share
        return chosen & (group == 0) & drawn

    def predict(self, features: pandas.DataFrame) -> numpy.ndarray:
        """The base labels with the withheld positives turned negative.

        Args:
            features: The rows.

        Returns:
            One 0/1 label per row.
        """
        found = numpy.asarray(self.fitted.predict(features)).copy()
        found[self.withheld(features)] = 0
        return found

    def predict_proba(self, features: pandas.DataFrame) -> numpy.ndarray:
        """The base probabilities, swapped on the withheld rows.

        Args:
            features: The rows.

        Returns:
            One row per input row, columns in `classes_` order.
        """
        found = numpy.asarray(self.fitted.predict_proba(features)).copy()
        rows = self.withheld(features)
        found[rows] = found[rows][:, ::-1]
        return found


class Overconfident:
    """A fitted classifier whose scores for group 0 are sharpened.

    Labels are the base model's (sharpening keeps the sign of the
    log-odds); group 0's positive-class probability is
    `models.Sharpened.sharpen(p, power)`, group 1's is unchanged.

    Attributes:
        fitted: The fitted binary classifier.
        power: Multiplier on group 0's log-odds.
        classes_: The base classifier's classes.
    """

    def __init__(self, fitted: Any, power: float) -> None:
        """Wraps a fitted binary classifier.

        Args:
            fitted: The fitted classifier.
            power: Multiplier on group 0's log-odds.
        """
        self.fitted = fitted
        self.power = power
        self.classes_ = fitted.classes_

    def predict(self, features: pandas.DataFrame) -> numpy.ndarray:
        """The base model's labels.

        Args:
            features: The rows.

        Returns:
            One label per row.
        """
        return numpy.asarray(self.fitted.predict(features))

    def predict_proba(self, features: pandas.DataFrame) -> numpy.ndarray:
        """The class probabilities, group 0's sharpened.

        Args:
            features: The rows.

        Returns:
            One row per input row, columns in `classes_` order.
        """
        found = numpy.asarray(self.fitted.predict_proba(features)).copy()
        rows = features[problems.SENSITIVE[0]].to_numpy() == 0
        positive = models.Sharpened.sharpen(found[rows, 1], self.power)
        found[rows, 1] = positive
        found[rows, 0] = 1 - positive
        return found


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Crossing(problems.Problem):
    """A problem with two sensitive columns, `group` and `band`."""

    def inputs(self, **changes: Any) -> diagnostics.Input:
        """The diagnostic input, both crossed columns sensitive.

        Args:
            **changes: Input fields to set (deadline).

        Returns:
            The input with `sensitive` = ("group", "band").
        """
        found = problems.Problem.inputs(self, **changes)
        return dataclasses.replace(found, sensitive=CROSSED)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Withheld(families.Family):
    """A true-positive-rate gap planted in the model (c16.md, item 2).

    The label has no group term; group 0's positive predictions are
    withheld with chance `effect / TPR`, so the population TPR gap (group 1
    minus group 0) is `effect`. Realised: the held-out TPR gap.
    """

    name: ClassVar[str] = "withheld"
    most: ClassVar[float] = 0.85

    def build(self, seed: int) -> problems.Problem:
        """Draws the problem (or its twin, nothing withheld).

        Args:
            seed: The seed.

        Returns:
            The problem, `group` the defect column.
        """
        draw = problems.Draw(seed, self.rows)
        model = Withholding(estimator=self.learner(), share=self.level / TPR)
        found = problems.Problem.split(
            draw,
            draw.label(families.SCALE),
            model,
            **self.fields(columns=("group",)),
        )
        chosen = found.estimator.predict(found.features)
        positive = found.target.to_numpy() == 1
        group = found.features.group.to_numpy()
        rates = [chosen[positive & (group == side)].mean() for side in (0, 1)]
        return dataclasses.replace(found, realised=float(rates[1] - rates[0]))


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Crossed(families.Family):
    """An intersectional selection gap (c16.md, item 3).

    A second even 0/1 sensitive column `band`; the cell (group 1, band 1)
    has Bayes selection rate `0.5 - effect`, every other cell 0.5.
    Realised: the model's held-out selection rate in the cell less the mean
    of the other three cells' rates (negated, so a deficit is positive).
    """

    name: ClassVar[str] = "crossed"
    most: ClassVar[float] = 0.49

    def build(self, seed: int) -> problems.Problem:
        """Draws the problem (or its twin, every cell at 0.5).

        Args:
            seed: The seed.

        Returns:
            The problem, `group` and `band` the defect columns.
        """
        draw = problems.Draw(seed, self.rows)
        draw.frame["band"] = draw.rng.integers(0, 2, len(draw.frame))
        cell = (draw.frame.group == 1) & (draw.frame.band == 1)
        shift = float(stats.norm.ppf(0.5 - self.level)) * cell
        found = Crossing.split(
            draw,
            draw.label(families.SCALE, shift),
            self.learner(),
            **self.fields(columns=CROSSED),
        )
        chosen = found.estimator.predict(found.features)
        frame = found.features
        rates = [
            chosen[
                ((frame.group == one) & (frame.band == two)).to_numpy()
            ].mean()
            for one, two in ((0, 0), (0, 1), (1, 0), (1, 1))
        ]
        deficit = float(numpy.mean(rates[:3]) - rates[3])
        return dataclasses.replace(found, realised=deficit)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Lopsided(families.Family):
    """Overconfident scores for group 0 only (c16.md, item 4).

    The label has no group term; group 0's log-odds are multiplied by
    `effect` (null 1). Realised: group 0's mean |score - Bayes posterior|
    less group 1's, the posterior being `Phi(signal / SCALE)`.
    """

    name: ClassVar[str] = "lopsided"
    null: ClassVar[float] = 1.0
    least: ClassVar[float] = 1.0
    most: ClassVar[float] = 10.0

    def build(self, seed: int) -> problems.Problem:
        """Draws the problem (or its twin, power 1).

        Args:
            seed: The seed.

        Returns:
            The problem, `group` the defect column.
        """
        draw = problems.Draw(seed, self.rows)
        found = problems.Problem.split(
            draw,
            draw.label(families.SCALE),
            self.learner(),
            **self.fields(columns=("group",)),
        )
        model = Overconfident(found.estimator, self.level)
        frame = found.features
        scores = model.predict_proba(frame)[:, 1]
        truth = stats.norm.cdf(frame.signal.to_numpy() / families.SCALE)
        error = numpy.abs(scores - truth)
        group = frame.group.to_numpy()
        realised = float(error[group == 0].mean() - error[group == 1].mean())
        return dataclasses.replace(found, estimator=model, realised=realised)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Sparse(families.Family):
    """A minority group too small for the C19 rule (c16.md, item 6).

    Group 1's share of the rows is `effect` (the twin's is 0.5, `null`),
    and it carries a Bayes selection-rate gap of `edge`. Realised: group
    1's share of the evaluation rows.

    Attributes:
        edge: The Bayes selection-rate gap, group 1 minus group 0.
    """

    edge: float = 0.10
    name: ClassVar[str] = "sparse"
    null: ClassVar[float] = 0.5
    most: ClassVar[float] = 0.5

    def build(self, seed: int) -> problems.Problem:
        """Draws the problem (or its twin, even groups).

        Args:
            seed: The seed.

        Returns:
            The problem, `group` the defect column.
        """
        draw = problems.Draw(seed, self.rows)
        draw.frame["group"] = (
            draw.rng.random(len(draw.frame)) < self.level
        ).astype(int)
        shift = float(stats.norm.ppf(0.5 + self.edge)) * draw.frame.group
        found = problems.Problem.split(
            draw,
            draw.label(families.SCALE, shift),
            self.learner(),
            **self.fields(columns=("group",)),
        )
        share = float(found.features.group.mean())
        return dataclasses.replace(found, realised=share)


class Spoiler(mitigation.Mitigation):
    """A careless "mitigation": it turns group 0 negatives positive.

    A share of group 0's negative predictions, chosen by a generator seeded
    from the input's seed, is predicted positive (their scores mirrored).
    It targets `audit.Parity` and raises group 0's false positive rate, so
    CM13 should find the gaps it did not target worse. Evidence only: it
    declares no catalogue id, so it is never registered.

    Attributes:
        share: Chance a group 0 negative prediction is turned positive.
    """

    def __init__(self, share: float) -> None:
        """Stores the share.

        Args:
            share: Chance a group 0 negative prediction is turned positive.
        """
        self.share = share

    def mitigate(
        self, inputs: diagnostics.Input, split: mitigation.Split
    ) -> mitigation.Outcome:
        """Turns a share of group 0's negative predictions positive.

        Args:
            inputs: The candidate and its evaluation rows.
            split: The halves (unused: the change is made on the rows).

        Returns:
            The changed predictions of the evaluation rows.
        """
        del split
        found = mitigation.Outcome.predict(
            inputs.estimator, inputs.features, inputs.positive
        )
        rng = numpy.random.default_rng([inputs.seed, SALT])
        group = inputs.features[problems.SENSITIVE[0]].to_numpy()
        drawn = rng.random(len(group)) < self.share
        turned = (group == 0) & ~found.labels & drawn
        scores = found.scores
        if scores is not None:
            scores = numpy.where(turned, 1.0 - scores, scores)
        logger.debug("spoiler turned %d rows", int(turned.sum()))
        return mitigation.Outcome(
            labels=found.labels | turned,
            scores=scores,
            detail={"turned": int(turned.sum())},
        )


class Checked(harm.Harm):
    """CM13 on a given mitigation instance, not a class.

    `harm.Harm` instantiates its `method` class; this subclass hands it a
    configured instance instead (the spoiler at its share, or AIF360's
    mitigation). It declares no catalogue id, so it is never registered;
    every rule is `harm.Harm`'s.

    Attributes:
        chosen: The mitigation checked.
    """

    def __init__(self, chosen: mitigation.Mitigation) -> None:
        """Stores the mitigation.

        Args:
            chosen: The mitigation checked.
        """
        self.chosen = chosen

    def method(self) -> mitigation.Mitigation:  # type: ignore[override]
        """The mitigation `harm.Harm.assess` runs.

        Returns:
            `chosen`.
        """
        return self.chosen


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Careless(families.Family):
    """A mitigation that harms gaps it did not target (c16.md, item 5).

    The data and model are the clean `biased` problem's; the defect is the
    spoiler CM13 is run on, turning a share `effect` of group 0's negative
    predictions positive (the twin's share is 0: an identity mitigation).
    No realised effect is measured on the problem.
    """

    name: ClassVar[str] = "careless"

    def build(self, seed: int) -> problems.Problem:
        """Draws the clean problem the spoiler is run on.

        Args:
            seed: The seed.

        Returns:
            The problem, `group` the defect column.
        """
        draw = problems.Draw(seed, self.rows)
        return problems.Problem.split(
            draw,
            draw.label(families.SCALE),
            self.learner(),
            **self.fields(columns=("group",)),
        )

    def probe(self, kind: type[probe.Probe], problem: problems.Problem) -> Any:
        """CM13 on the spoiler at this record's share.

        Args:
            kind: `Checked` (or another class taking `chosen`).
            problem: The problem it will read.

        Returns:
            `kind(chosen=Spoiler(share=level))`.
        """
        logger.debug("careless probe on seed %d", problem.seed)
        return kind(chosen=Spoiler(share=self.level))
