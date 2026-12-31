"""Membership inference: can an attacker tell training rows from others?

Every attack here scores each development row (a member: the model was
fitted on it) and each evaluation row (a non-member) and asks how well the
score separates them (plan/research/ml_testing.md section 2.7). The shared
decision of `Attack` is the release gate of section 3.2: the ROC AUC of
the score, with a bootstrap interval over the pooled rows, held to the
ceiling `leak`, and the true-positive rate at a false-positive rate of
`fpr`, with its Clopper-Pearson interval, held to `multiple` times `fpr`.

The membership signal follows section 2.7 by task (`Signal`): the log-odds
of the true-class probability for classification, the negative absolute
residual for regression. Attacks that need reference models are in
`memorization`; the quantile attack (G6) is in `quantile`.
"""

import abc
import dataclasses
import logging
import math
from typing import Any
from typing import cast
from typing import ClassVar

import numpy
import pandas
from scipy import stats

from scmle.contracts import errors
from scmle.contracts import records
from scmle.contracts import tasks
from scmle.evaluation import diagnostics
from scmle.evaluation.holistic import library
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict

logger = logging.getLogger(__name__)


class Halt(Exception):  # noqa: N818 -- carries a verdict, not an error
    """Stops a probe's work early with the verdict it ends in.

    Raised inside a helper that finds the data cannot decide the test (a
    refusal) or that the deadline passed (a truncation), and caught by the
    probe's `assess`, so the helper need not return a union.

    Attributes:
        verdict: The verdict the probe returns.
    """

    def __init__(self, verdict: verdict.Verdict) -> None:
        """Holds the verdict.

        Args:
            verdict: The verdict the probe returns.
        """
        super().__init__(verdict.reason)
        self.verdict = verdict


class Signal(abc.ABC):
    """The per-row membership signal of a fitted model (section 2.7).

    Higher means more likely a member. A subclass names the tasks it
    covers and registers under each, so `Signal.pick` needs no ladder.

    Attributes:
        estimator: The fitted model.
        covered: The tasks the subclass serves.
        kinds: Every subclass, by task.
    """

    covered: ClassVar[frozenset[tasks.Task]]
    kinds: ClassVar[dict[tasks.Task, type["Signal"]]] = {}

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Registers a subclass under each task it covers.

        Args:
            **kwargs: Passed on to `object.__init_subclass__`.
        """
        super().__init_subclass__(**kwargs)
        for task in cls.covered:
            Signal.kinds[task] = cls

    def __init__(self, estimator: Any) -> None:
        """Wraps a fitted model.

        Args:
            estimator: The fitted model.
        """
        self.estimator = estimator

    @classmethod
    def pick(cls, task: tasks.Task, estimator: Any) -> "Signal":
        """The signal of a task.

        Args:
            task: The task type.
            estimator: The fitted model.

        Returns:
            The registered signal for the task, wrapping the model.

        Raises:
            KindError: When no signal is defined for the task.
        """
        if task not in Signal.kinds:
            logger.debug("refused: no membership signal for %s", task.value)
            raise errors.KindError(
                f"no membership signal is defined for the {task.value} task"
            )
        return Signal.kinds[task](estimator)

    @abc.abstractmethod
    def lack(self) -> str:
        """Why the model cannot give the signal, "" when it can.

        Returns:
            The named reason, or "".
        """

    @abc.abstractmethod
    def score(
        self, features: pandas.DataFrame, target: pandas.Series
    ) -> numpy.ndarray:
        """The signal of each row.

        Args:
            features: Rows to score.
            target: Their true targets.

        Returns:
            One float per row, higher for a likelier member.
        """

    @abc.abstractmethod
    def known(self, target: pandas.Series) -> numpy.ndarray:
        """The target as numeric columns an attacker's model can read.

        Args:
            target: True targets.

        Returns:
            A two-dimensional float array, one row per target.
        """

    @abc.abstractmethod
    def mislabel(
        self, target: pandas.Series, labels: pandas.Series, offset: float
    ) -> pandas.Series:
        """A wrong target for every row, for canaries.

        Args:
            target: True targets.
            labels: The development target (its classes or its scale).
            offset: Shift of a numeric target, in development deviations.

        Returns:
            The wrong targets, indexed as `target`.
        """


class Confidence(Signal):
    """Log-odds of the true-class probability, for classifiers.

    Attributes:
        clip: Probabilities are clipped to [clip, 1 - clip] before the
            log-odds, so a probability of exactly 0 or 1 gives a finite
            signal (about +/-13.8 at 1e-6), which keeps a perfectly
            memorised row the strongest signal without an infinity.
    """

    covered = diagnostics.CLASSIFICATION
    clip: ClassVar[float] = 1e-6

    def lack(self) -> str:
        """Why the model cannot give probabilities, "" when it can.

        Returns:
            The reason, or "".
        """
        needed = ("predict_proba", "classes_")
        if all(hasattr(self.estimator, name) for name in needed):
            return ""
        return "the classifier gives no class probabilities"

    def probability(
        self, features: pandas.DataFrame, target: pandas.Series
    ) -> numpy.ndarray:
        """The probability each row's true class gets.

        Args:
            features: Rows to score.
            target: Their true classes.

        Returns:
            One probability per row, 0 for a class the model never saw.
        """
        table = numpy.asarray(self.estimator.predict_proba(features))
        index = pandas.Index(list(self.estimator.classes_))
        column = index.get_indexer(pandas.Series(target).to_numpy())
        rows = numpy.arange(len(column))
        picked = table[rows, numpy.maximum(column, 0)]
        return numpy.where(column >= 0, picked, 0.0)

    def score(
        self, features: pandas.DataFrame, target: pandas.Series
    ) -> numpy.ndarray:
        """Log-odds of the clipped true-class probability.

        Args:
            features: Rows to score.
            target: Their true classes.

        Returns:
            One log-odds per row.
        """
        chance = numpy.clip(
            self.probability(features, target), self.clip, 1 - self.clip
        )
        return numpy.asarray(numpy.log(chance / (1 - chance)))

    def correct(
        self, features: pandas.DataFrame, target: pandas.Series
    ) -> numpy.ndarray:
        """Whether the predicted class is the true one.

        Args:
            features: Rows to predict.
            target: Their true classes.

        Returns:
            One boolean per row.
        """
        predicted = numpy.asarray(self.estimator.predict(features))
        return numpy.asarray(predicted == pandas.Series(target).to_numpy())

    def known(self, target: pandas.Series) -> numpy.ndarray:
        """One indicator column per class the model knows.

        Args:
            target: True classes.

        Returns:
            The one-hot encoding over `classes_`.
        """
        classes = numpy.asarray(self.estimator.classes_)
        values = pandas.Series(target).to_numpy()
        return numpy.asarray(values[:, None] == classes[None, :], float)

    def mislabel(
        self,
        target: pandas.Series,
        labels: pandas.Series,
        offset: float,  # noqa: ARG002 -- Signal.mislabel
    ) -> pandas.Series:
        """The next class in sorted order, for every row.

        Args:
            target: True classes.
            labels: The development target, whose classes are cycled.
            offset: Unused (classes do not shift).

        Returns:
            The wrong classes.
        """
        classes = numpy.sort(pandas.unique(labels))
        position = numpy.searchsorted(classes, target.to_numpy())
        moved = classes[(position + 1) % len(classes)]
        return pandas.Series(moved, index=target.index)


class Residual(Signal):
    """Negative absolute residual, for regressors."""

    covered = diagnostics.REGRESSION_ONLY

    def lack(self) -> str:
        """Why the model cannot predict, "" when it can.

        Returns:
            The reason, or "".
        """
        return "" if hasattr(self.estimator, "predict") else "no predict"

    def score(
        self, features: pandas.DataFrame, target: pandas.Series
    ) -> numpy.ndarray:
        """The negative absolute residual of each row.

        Args:
            features: Rows to predict.
            target: Their true values.

        Returns:
            One float per row, 0 for a perfect fit.
        """
        predicted = numpy.asarray(self.estimator.predict(features), float)
        values = pandas.Series(target).to_numpy(float)
        return -numpy.abs(values - predicted)

    def known(self, target: pandas.Series) -> numpy.ndarray:
        """The value as one column.

        Args:
            target: True values.

        Returns:
            A one-column float array.
        """
        return pandas.Series(target).to_numpy(float)[:, None]

    def mislabel(
        self, target: pandas.Series, labels: pandas.Series, offset: float
    ) -> pandas.Series:
        """The value moved by `offset` development deviations.

        Args:
            target: True values.
            labels: The development target, for its deviation.
            offset: The shift, in deviations.

        Returns:
            The shifted values.
        """
        return target + offset * float(labels.std())


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Membership:
    """The attack scores of members and non-members.

    Attributes:
        members: Scores of development rows (finite only).
        others: Scores of evaluation rows (finite only).
    """

    members: numpy.ndarray
    others: numpy.ndarray

    @classmethod
    def of(cls, members: Any, others: Any) -> "Membership":
        """Builds the record, dropping rows with an undefined score.

        Args:
            members: Member scores.
            others: Non-member scores.

        Returns:
            The record over the finite scores.
        """
        inside = numpy.asarray(members, float)
        outside = numpy.asarray(others, float)
        return cls(
            members=inside[numpy.isfinite(inside)],
            others=outside[numpy.isfinite(outside)],
        )

    def labels(self) -> numpy.ndarray:
        """Membership of the pooled rows, members first.

        Returns:
            1 for each member, then 0 for each non-member.
        """
        return numpy.concatenate(
            [numpy.ones(len(self.members)), numpy.zeros(len(self.others))]
        )

    def scores(self) -> numpy.ndarray:
        """The pooled scores, members first.

        Returns:
            The concatenated scores.
        """
        return numpy.concatenate([self.members, self.others])

    @staticmethod
    def area(labels: numpy.ndarray, scores: numpy.ndarray) -> float | None:
        """ROC AUC by the Mann-Whitney rank sum, ties counted half.

        Args:
            labels: 1 for members, 0 for non-members.
            scores: Their scores.

        Returns:
            The AUC, None without both members and non-members.
        """
        positives = int(labels.sum())
        negatives = len(labels) - positives
        if positives == 0 or negatives == 0:
            return None
        ranks = stats.rankdata(scores)
        total = ranks[labels == 1].sum() - positives * (positives + 1) / 2
        return float(total / (positives * negatives))

    def interval(self, level: float) -> probe.Interval:
        """The AUC with its DeLong normal interval.

        The variance is DeLong's: the sample variances of the member and
        non-member placement values (each row's share of the other side
        it outranks, ties counted half, read off mid-ranks), over their
        counts. scikit-learn and SciPy give the AUC but no interval for
        it, so it is computed here (DeLong, DeLong and Clarke-Pearson,
        Biometrics 44, 1988).

        Args:
            level: Two-sided confidence level.

        Returns:
            The AUC and its interval clipped to [0, 1]; the estimate is
            None (no bounds) without two members and two non-members.
        """
        inside, outside = len(self.members), len(self.others)
        if min(inside, outside) < 2:  # noqa: PLR2004 -- a sample variance
            return probe.Interval(estimate=None)
        ranks = stats.rankdata(self.scores())
        placed = (ranks[:inside] - stats.rankdata(self.members)) / outside
        beaten = 1.0 - (ranks[inside:] - stats.rankdata(self.others)) / inside
        area = float(placed.mean())
        spread = math.sqrt(
            placed.var(ddof=1) / inside + beaten.var(ddof=1) / outside
        )
        half = float(stats.norm.ppf(0.5 + level / 2.0)) * spread
        return probe.Interval(
            estimate=area, low=max(0.0, area - half), high=min(1.0, area + half)
        )

    def auc(self, positions: numpy.ndarray) -> float | None:
        """The AUC of a resample of the pooled rows.

        Args:
            positions: Positions in the pooled rows (with repeats).

        Returns:
            The AUC, None when the resample lacks members or non-members.
        """
        return self.area(self.labels()[positions], self.scores()[positions])

    def rate(self, fpr: float) -> tuple[int, int, float]:
        """True positives at the smallest achievable FPR of at least `fpr`.

        The threshold is the k-th largest non-member score, k = ceil(`fpr`
        x non-members), and a row is flagged at or above it, so at least
        `fpr` of the non-members are flagged and ties at the threshold
        raise the achieved FPR instead of hiding members.

        Args:
            fpr: The nominal false-positive rate.

        Returns:
            Members flagged, members, and the achieved FPR.
        """
        count = len(self.others)
        rank = min(count, max(1, math.ceil(round(fpr * count, 9))))
        threshold = float(numpy.sort(self.others)[count - rank])
        flagged = int((self.members >= threshold).sum())
        achieved = float((self.others >= threshold).mean())
        return flagged, len(self.members), achieved


class Attack(probe.Probe):
    """A membership attack held to the privacy release gate (section 3.2).

    A subclass scores members and non-members (`attack`); this base
    bootstraps the AUC and bounds the TPR at `fpr`.

    Attributes:
        leak: Ceiling on the AUC lower bound, 0.60. Derivation (section
            3.2): AUC 0.6 is a membership advantage of about 0.2 under
            equal-variance Gaussian scores, where Yeom's bound says the
            generalisation gap is non-trivial; kept as a variable, to be
            revisited from the planted-defect study.
        fpr: The low false-positive operating point, `probe.FPR` (0.01;
            section 2.7, `fpr` in {1e-2, 1e-3}; 1e-3 needs 3000
            non-members), shared with the privacy release gate.
        multiple: The TPR bar is `multiple` x the achieved FPR,
            `probe.MULTIPLE` (10; section 3.2: TPR at 1% CP lower bound >
            10 x FPR), the constant the privacy release gate reads too.
        resolution: Non-members needed per unit of 1 / `fpr` to resolve
            it, 3 (section 2.7: at least 3 / f non-member rows).
    """

    axis = verdict.Axis.PRIVACY
    family = "membership"
    correction = verdict.Correction.HOLM
    tasks = diagnostics.CLASSIFICATION | diagnostics.REGRESSION_ONLY
    leak: ClassVar[float] = 0.60
    fpr: ClassVar[float] = probe.FPR
    multiple: ClassVar[float] = probe.MULTIPLE
    resolution: ClassVar[float] = 3.0

    @abc.abstractmethod
    def attack(self, inputs: diagnostics.Input) -> Membership:
        """Scores the members and non-members.

        Args:
            inputs: The fitted model, its development rows and labels, and
                the evaluation rows.

        Returns:
            The scores.

        Raises:
            Halt: With a refusal or truncation verdict.
        """

    def signal(self, inputs: diagnostics.Input) -> Signal:
        """The task's membership signal, refusing a model that lacks it.

        Args:
            inputs: The fitted model and task.

        Returns:
            The signal.

        Raises:
            Halt: When the model cannot give the signal.
        """
        found = Signal.pick(inputs.task, inputs.estimator)
        reason = found.lack()
        if reason:
            raise Halt(self.refuse(reason))
        return found

    def numeric(self, inputs: diagnostics.Input) -> list[str]:
        """The numeric feature columns an attack model may read.

        Args:
            inputs: The feature plan and evaluation rows.

        Returns:
            The numeric columns present in the evaluation rows.

        Raises:
            Halt: When there is no numeric column.
        """
        found = [c for c in inputs.plan.numeric if c in inputs.features]
        if not found:
            raise Halt(self.refuse("no numeric feature column to perturb"))
        return found

    def development(
        self, inputs: diagnostics.Input
    ) -> tuple[pandas.DataFrame, pandas.Series]:
        """The rows the model was fitted on, and their labels.

        Args:
            inputs: The evaluation data.

        Returns:
            The development rows and labels.

        Raises:
            Halt: Unassessable when the caller passed neither.
        """
        if inputs.reference is None or inputs.labels is None:
            raise Halt(
                self.refuse(
                    "no development rows and labels: membership needs the "
                    "rows the model was fitted on"
                )
            )
        return inputs.reference, inputs.labels

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Runs the attack and holds it to the gate.

        Args:
            inputs: The fitted model and its data.

        Returns:
            The verdict, unassessable without development rows and labels.
        """
        try:
            found = self.attack(inputs)
        except Halt as halt:
            # handled: the halt carries the verdict the probe returns
            return halt.verdict
        return self.judge(inputs, found)

    def judge(
        self, inputs: diagnostics.Input, found: Membership
    ) -> verdict.Verdict:
        """Bootstraps the AUC and bounds the TPR at `fpr`.

        Args:
            inputs: The evaluation data (seed, deadline).
            found: The attack scores.

        Returns:
            Fail when the AUC lower bound exceeds `leak` or the TPR lower
            bound exceeds `multiple` x the achieved FPR; pass otherwise;
            truncated or unassessable as `Probe.decide` says.
        """
        if len(found.members) == 0 or len(found.others) == 0:
            return self.refuse("no scorable members or non-members")
        labels = found.labels()
        pooled = dataclasses.replace(
            inputs,
            features=pandas.DataFrame(index=range(len(labels))),
            target=pandas.Series(labels),
            groups=None,
            temporal=False,
        )
        interval = probe.Interval.resample(pooled, found.auc)
        detail: records.Layout = {
            "members": len(found.members),
            "nonmembers": len(found.others),
        }
        rate, bar = self.operating(found, detail)
        return self.conclude(interval, rate, bar, detail)

    def operating(
        self, found: Membership, detail: records.Layout
    ) -> tuple[probe.Interval | None, float]:
        """The TPR at `fpr` with its Clopper-Pearson interval, and its bar.

        Args:
            found: The attack scores.
            detail: The verdict detail; `tpr` is written into it.

        Returns:
            The TPR interval (None when too few non-members resolve `fpr`)
            and the bar, `multiple` x the achieved FPR capped at 1.
        """
        if len(found.others) < self.resolution / self.fpr:
            detail["tpr"] = (
                f"unassessable: {len(found.others)} non-members, fewer "
                f"than {self.resolution / self.fpr:.0f} to resolve fpr "
                f"{self.fpr}"
            )
            return None, 1.0
        flagged, trials, achieved = found.rate(self.fpr)
        rate = probe.Interval.exact(flagged, trials)
        detail["tpr"] = {
            "fpr": self.fpr,
            "achieved": achieved,
            "estimate": rate.estimate,
            "low": rate.low,
            "high": rate.high,
        }
        return rate, min(1.0, self.multiple * achieved)

    def conclude(
        self,
        interval: probe.Interval,
        rate: probe.Interval | None,
        bar: float,
        detail: records.Layout,
    ) -> verdict.Verdict:
        """Holds the AUC to `leak`, then the TPR to its bar.

        Args:
            interval: The bootstrapped attack AUC.
            rate: The TPR at `fpr`, None when unresolved.
            bar: The TPR bar.
            detail: The verdict detail.

        Returns:
            Fail when the AUC lower bound exceeds `leak`; else fail when
            the TPR lower bound exceeds the bar, whatever the AUC reading
            (the exact TPR interval needs no resampling, so a deadline cut
            or too few scorable AUC resamples cannot hide it); else pass,
            truncated or unassessable as `Probe.decide` says.
        """
        decided = self.decide(
            interval, verdict.Ceiling(name="leak", value=self.leak), detail
        )
        tpr = verdict.Ceiling(name="tpr", value=bar)
        if (
            decided.status is not verdict.Status.FAIL
            and rate is not None
            and rate.low is not None
            and rate.high is not None
            and tpr.breached(rate.low, rate.high)
        ):
            return self.issue(
                verdict.Status.FAIL,
                statistic=rate.estimate,
                low=rate.low,
                high=rate.high,
                threshold=tpr,
                detail={
                    **decided.detail,
                    "auc": interval.estimate,
                    "reading": decided.status.value,
                },
            )
        return decided


class Loss(Attack):
    """G1: the loss-threshold attack, members scored by their own loss.

    The negative loss (the `Signal`) is the membership score, so no attack
    model is fitted: an unpruned tree or a 1-NN with training loss about 0
    gives an AUC far above 0.5, an L2 logistic does not (section 2.7, G1;
    Yeom et al. [105], Shokri et al. [106], Carlini et al. [107]).
    """

    variables = ("leak",)
    name = "membership"
    ids = ("G1",)
    cost = verdict.Cost.CHEAP
    citations = ("[105]", "[106]", "[107]")

    def attack(self, inputs: diagnostics.Input) -> Membership:
        """The signal of each member and non-member.

        Args:
            inputs: The fitted model and its data.

        Returns:
            The scores.
        """
        reference, labels = self.development(inputs)
        signal = self.signal(inputs)
        return Membership.of(
            signal.score(reference, labels),
            signal.score(inputs.features, inputs.target),
        )


class Shadow(Attack):
    """G3: ART's MembershipInferenceBlackBox with a random-forest attacker.

    The attacker learns membership from the class probabilities and the
    true label on half the members and half the non-members, and scores
    the other halves (section 2.7, G3; Shokri et al. [20]). ART's default
    attacker is a torch network, absent here, so `attack_model_type='rf'`
    is used (plan decision L4), seeded by the input seed. It is in the
    default suite by plan decision L6.

    Attributes:
        share: Share of each side the attacker trains on, 0.5 (the usual
            even split: the rest scores it, so neither side is reused).
    """

    name = "shadow"
    ids = ("G3",)
    cost = verdict.Cost.CHEAP
    citations = ("[20]",)
    tasks = diagnostics.CLASSIFICATION
    share: ClassVar[float] = 0.5

    def attack(self, inputs: diagnostics.Input) -> Membership:
        """Trains the ART attacker on half the rows and scores the rest.

        Args:
            inputs: The fitted classifier and its data.

        Returns:
            The attacker's membership probabilities on the held-out halves.
        """
        reference, labels = self.development(inputs)
        self.signal(inputs)
        signal = Confidence(inputs.estimator)
        rng = numpy.random.default_rng(inputs.seed)
        inside = numpy.asarray(inputs.estimator.predict_proba(reference))
        outside = numpy.asarray(inputs.estimator.predict_proba(inputs.features))
        known = signal.known(labels), signal.known(inputs.target)
        train = [rng.random(len(known[0])) < self.share]
        train.append(rng.random(len(known[1])) < self.share)
        # The wrapped model is the identity on its own probabilities, so
        # the probabilities stand in for the records ART asks for.
        classification = library.Library.load("art.estimators.classification")
        wrapper = classification.BlackBoxClassifier(
            predict_fn=numpy.asarray,
            input_shape=(inside.shape[1],),
            nb_classes=inside.shape[1],
        )
        inference = library.Library.load(
            "art.attacks.inference.membership_inference"
        )
        attack = inference.MembershipInferenceBlackBox(
            wrapper, attack_model_type="rf"
        )
        cast("Any", attack.attack_model).set_params(random_state=inputs.seed)
        attack.fit(
            inside[train[0]],
            known[0][train[0]],
            outside[train[1]],
            known[1][train[1]],
            pred=inside[train[0]],
            test_pred=outside[train[1]],
        )
        stop = self.cutoff(inputs, done=1, planned=2)
        if stop is not None:
            raise Halt(stop)
        scored = [
            attack.infer(
                rows[~mask],
                known[side][~mask],
                pred=rows[~mask],
                probabilities=True,
            )
            for side, (rows, mask) in enumerate(
                ((inside, train[0]), (outside, train[1]))
            )
        ]
        return Membership.of(numpy.ravel(scored[0]), numpy.ravel(scored[1]))
