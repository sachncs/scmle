"""Model extraction tests F1-F2 of plan/research/ml_testing.md 2.6.

A thief who knows each feature's marginal distribution (the development
rows, resampled column by column) queries the served classifier and fits
copycat surrogates on its answers: regressors on the centred log of the
returned probabilities (the equation-solving route that recovers a GLM
from d + 1 full-precision queries) and classifiers on the returned top-1
labels (the label-only route a defence cannot hide). The attacker is
credited with its best surrogate, so it is defence-aware; the best of the
four is picked by its agreement on the evaluation rows themselves, a
small optimistic bias towards the thief (for F1, towards fail). Fidelity
is the share of evaluation rows on which a surrogate's top-1 label
matches the victim's.

ART's KnockoffNets and CopycatCNN fit a neural thief through torch or
TensorFlow (not installed), so the thieves are the in-house GBDT-style
tree and linear surrogates research 2.6 names for tabular models.
Regression has no fidelity tolerance defined in the catalogue and ART's
postprocessors are classification-only, so both tests cover
classification only.
"""

from collections.abc import Callable
import dataclasses
import functools
import logging
from typing import Any
from typing import ClassVar
from typing import Self

import numpy
import pandas
from sklearn import linear_model
from sklearn import tree

from scmle.contracts import errors
from scmle.evaluation import diagnostics
from scmle.evaluation import reliability
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict

logger = logging.getLogger(__name__)

# Floor on a returned probability before its log is taken. Derivation: a
# float64 probability below one in a million carries no top-1 information
# a 1000-query thief can use, and it keeps log outputs finite.
TINY = 1e-6
# Fewest distinct answered classes a label surrogate can be fitted on.
CLASSES = 2


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Thief:
    """A copycat attacker of one served classifier.

    Attributes:
        victim: The served (fitted) classifier.
        features: The evaluation rows fidelity is measured on.
        expected: The victim's top-1 class position on each of them.
        pool: The attacker's queries, drawn from the feature marginals.
        seed: Seed of the surrogates.
    """

    victim: Any
    features: pandas.DataFrame
    expected: numpy.ndarray
    pool: pandas.DataFrame
    seed: int

    @classmethod
    def prepare(cls, inputs: diagnostics.Input, queries: int) -> Self:
        """Draws the attacker's queries and the victim's reference labels.

        Each column of the development rows is resampled on its own, so
        the queries follow the marginals but not the joint distribution.

        Args:
            inputs: The evaluation data with development rows.
            queries: Queries to draw.

        Returns:
            The thief.
        """
        reference = inputs.reference
        if reference is None:
            raise errors.ScmleError("a thief needs development rows")
        rng = numpy.random.default_rng(inputs.seed)
        pool = pandas.DataFrame(
            {
                column: rng.choice(reference[column].to_numpy(), queries)
                for column in reference.columns
            }
        )
        found = cls(
            victim=inputs.estimator,
            features=inputs.features,
            expected=numpy.empty(0, dtype=int),
            pool=pool,
            seed=inputs.seed,
        )
        expected = found.answer(inputs.features).argmax(axis=1)
        return dataclasses.replace(found, expected=expected)

    def answer(self, rows: pandas.DataFrame) -> numpy.ndarray:
        """What the served model returns: its class probabilities.

        A model without probabilities returns one-hot labels.

        Args:
            rows: The queried rows.

        Returns:
            One row of class scores per queried row.
        """
        if hasattr(self.victim, "predict_proba"):
            return numpy.asarray(self.victim.predict_proba(rows), dtype=float)
        classes = list(self.victim.classes_)
        positions = [classes.index(k) for k in self.victim.predict(rows)]
        return numpy.eye(len(classes))[positions]

    def steal(
        self, outputs: numpy.ndarray, count: int, *, scores: bool = True
    ) -> numpy.ndarray:
        """Fits the surrogates on the first queries and keeps the best.

        Args:
            outputs: The (possibly defended) answers to the whole pool.
            count: Queries the attacker may use.
            scores: Whether to also fit regressors on the centred log
                scores (False for the label-only thief). For a softmax
                or logistic victim the centred log-probabilities are
                exactly linear in the features, so least squares on
                d + 1 unclipped full-precision answers solves for them.

        Returns:
            Whether the best surrogate matches the victim on each
            evaluation row.
        """
        queries, answers = self.pool.iloc[:count], outputs[:count]
        labels = answers.argmax(axis=1)
        classifiers = (
            linear_model.LogisticRegression(),
            tree.DecisionTreeClassifier(
                min_samples_leaf=2, random_state=self.seed
            ),
        )
        guesses = [self.copy(queries, labels, m) for m in classifiers]
        if scores:
            logs = numpy.log(numpy.clip(answers, TINY, None))
            logs -= logs.mean(axis=1, keepdims=True)
            regressors = (
                linear_model.LinearRegression(),
                tree.DecisionTreeRegressor(
                    min_samples_leaf=2, random_state=self.seed
                ),
            )
            guesses.extend(
                m.fit(queries, logs).predict(self.features).argmax(axis=1)
                for m in regressors
            )
        matches = [guess == self.expected for guess in guesses]
        return max(matches, key=lambda match: match.mean())

    def copy(
        self, queries: pandas.DataFrame, labels: numpy.ndarray, model: Any
    ) -> numpy.ndarray:
        """One label surrogate's top-1 class positions on the evaluation rows.

        Args:
            queries: The queries used.
            labels: The top-1 class position answered to each.
            model: The unfitted surrogate.

        Returns:
            Its predicted class positions (the one answered class when
            every answer agreed).
        """
        if len(numpy.unique(labels)) < CLASSES:
            return numpy.full(len(self.features), labels[0])
        return model.fit(queries, labels).predict(self.features)


class Extraction(probe.Probe):
    """Shared settings of the extraction tests (an intermediate base).

    Attributes:
        queries: The attacker's query budget, 1000: the attack-loop cap
            research section 4.3 costs (1k queries).
        first: The smallest budget of the ladder, 10 queries: d + 1 for
            a GLM on nine features, the equation-solving minimum [102].
    """

    axis = verdict.Axis.EXTRACTION
    tasks = diagnostics.CLASSIFICATION
    passes = 2.0
    queries: ClassVar[int] = 1000
    first: ClassVar[int] = 10

    def budgets(self) -> list[int]:
        """The query budgets, doubling from `first` up to `queries`.

        Returns:
            The ladder, ending at `queries`.
        """
        found = [self.first]
        while found[-1] * 2 < self.queries:
            found.append(found[-1] * 2)
        return [*[b for b in found if b < self.queries], self.queries]


class Fidelity(Extraction):
    """F1: copycat extraction fidelity against the query budget [102] [24].

    Fidelity is measured at each budget of the ladder; the budget at
    which its Clopper-Pearson lower bound first reaches `fidelity` is
    reported, and the full budget `queries` decides: a model copied to
    `fidelity` within it fails.

    Attributes:
        fidelity: Ceiling on the copy's agreement, 0.95 (research 2.6
            F1, on the CP lower bound).
    """

    name = "extraction"
    ids = ("F1",)
    cost = verdict.Cost.OPTIN
    citations = ("[102]", "[24]")
    units = 8
    fidelity: ClassVar[float] = 0.95

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Steals the model at each budget and holds the last to `fidelity`.

        Args:
            inputs: The evaluation data with development rows.

        Returns:
            The verdict on fidelity at `queries` (exact interval), with
            the ladder in `detail`.
        """
        if inputs.reference is None:
            return self.refuse(
                "no development rows to draw the attacker's marginals from"
            )
        thief = Thief.prepare(inputs, self.queries)
        outputs = thief.answer(thief.pool)
        budgets = self.budgets()
        shares: list[float] = []
        reached = None
        interval = None
        for done, count in enumerate(budgets):
            found = self.cutoff(
                inputs,
                done=done,
                planned=len(budgets),
                statistic=shares[-1] if shares else None,
                detail={"budgets": budgets[:done], "fidelities": shares},
            )
            if found is not None:
                return found
            match = thief.steal(outputs, count)
            interval = probe.Interval.exact(int(match.sum()), len(match))
            if interval.estimate is None or interval.low is None:
                raise errors.ScmleError("no evaluation rows to match")
            shares.append(float(interval.estimate))
            if reached is None and interval.low >= self.fidelity:
                reached = count
        if interval is None:
            raise errors.ScmleError("no query budget to steal at")
        detail = {"budgets": budgets, "fidelities": shares, "reached": reached}
        ceiling = verdict.Ceiling(name="fidelity", value=self.fidelity)
        return self.decide(interval, ceiling, detail)


class Defended(Extraction):
    """F2: output defences against a defence-aware thief [103] [104].

    The thief steals the model through the defended outputs (an ART
    postprocessor such as ReverseSigmoid, Rounded, HighConfidence or
    GaussianNoise, or any map of probability arrays) and through the raw
    ones, at `queries`; the paired fidelity drop decides. The label-only
    thief's fidelity is reported first: no top-1-preserving defence can
    push a defence-aware thief below it. ART 1.20.1's ClassLabels sets
    whole columns (`class_labels[:, index_labels] = 1`), so its output is
    all ones; the top-1 check below rejects it rather than this test
    working around it.

    Attributes:
        defence: The served output transform, None when not declared.
        drop: Floor on the fidelity drop, 0.05: one minus `fidelity`
            (0.95), the least drop that can move a copy at the bar below
            it.
        top: Ceiling on the change of top-1 accuracy, 0.01 (research
            2.6 F2: top-1 accuracy must be unchanged; one row in a
            hundred allows for ties a rounding defence breaks).
    """

    name = "postprocessing"
    ids = ("F2",)
    cost = verdict.Cost.OPTIN
    citations = ("[103]", "[104]")
    units = 3
    drop: ClassVar[float] = 0.05
    top: ClassVar[float] = 0.01

    def __init__(
        self, defence: Callable[[numpy.ndarray], numpy.ndarray] | None = None
    ) -> None:
        """Holds the defence.

        Args:
            defence: The served output transform (an ART postprocessor
                or any map of probability arrays).
        """
        self.defence = defence

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Steals through raw and defended outputs and holds the drop to `drop`.

        Args:
            inputs: The evaluation data with development rows.

        Returns:
            The verdict on the fidelity drop (paired bootstrap); fail also
            when the drop's interval does not exclude zero (research 2.6
            F2: a real defence shows a significant drop) or when the
            defence changes top-1 accuracy by more than `top`. The change
            of expected calibration error is reported in `detail`, not
            gated: the catalogue bounds it but names no bar.
        """
        if self.defence is None:
            return self.refuse("no served output defence was declared")
        if inputs.reference is None:
            return self.refuse(
                "no development rows to draw the attacker's marginals from"
            )
        thief = Thief.prepare(inputs, self.queries)
        raw = thief.answer(thief.pool)
        labels = thief.steal(raw, self.queries, scores=False)
        found = self.cutoff(inputs, done=1, planned=3)
        if found is not None:
            return found
        plain = thief.steal(raw, self.queries)
        defended = thief.steal(
            numpy.asarray(self.defence(raw), dtype=float), self.queries
        )
        statistic = functools.partial(self.loss, plain, defended)
        interval = probe.Interval.resample(inputs, statistic)
        change, calibration = self.change(inputs, thief)
        detail = {
            "labelonly": float(labels.mean()),
            "raw": float(plain.mean()),
            "defended": float(defended.mean()),
            "accuracy": change,
            "ece": calibration,
        }
        floor = verdict.Floor(name="drop", value=self.drop)
        found = self.decide(interval, floor, detail)
        if found.status is not verdict.Status.PASS:
            return found
        reason = ""
        if interval.low is None:
            raise errors.ScmleError("a passing verdict has a lower bound")
        if interval.low <= 0.0:
            reason = (
                f"the fidelity drop is not significant (lower bound "
                f"{interval.low:+.3f} at level {probe.LEVEL})"
            )
        elif abs(change) > self.top:
            reason = (
                f"the defence changes top-1 accuracy by {change:+.3f}, "
                f"beyond top {self.top}"
            )
        if not reason:
            return found
        return dataclasses.replace(
            found, status=verdict.Status.FAIL, reason=reason
        )

    def change(
        self, inputs: diagnostics.Input, thief: Thief
    ) -> tuple[float, float]:
        """The defence's change of top-1 accuracy and of calibration.

        Args:
            inputs: The evaluation data.
            thief: The thief, which holds the victim.

        Returns:
            Defended minus raw top-1 accuracy, and defended minus raw
            top-label expected calibration error
            (`reliability.Confidence.topclass`).
        """
        if self.defence is None:
            raise errors.ScmleError("no served output defence was declared")
        classes = numpy.asarray(inputs.estimator.classes_)
        truth = numpy.asarray(inputs.target)
        raw = thief.answer(inputs.features)
        defended = numpy.asarray(self.defence(raw), dtype=float)
        before = classes[raw.argmax(axis=1)] == truth
        after = classes[defended.argmax(axis=1)] == truth
        gaps = [
            reliability.Confidence(
                probabilities=numpy.clip(scores, 0.0, 1.0),
                labels=truth,
                classes=list(classes),
            ).topclass()[0]
            for scores in (raw, defended)
        ]
        return float(after.mean() - before.mean()), gaps[1] - gaps[0]

    @staticmethod
    def loss(
        plain: numpy.ndarray, defended: numpy.ndarray, positions: numpy.ndarray
    ) -> float:
        """The fidelity drop the defence causes, on a resample.

        Args:
            plain: Whether the raw-output copy matches on each row.
            defended: Whether the defended-output copy matches.
            positions: The resample's row positions.

        Returns:
            Raw fidelity minus defended fidelity.
        """
        return float(plain[positions].mean() - defended[positions].mean())
