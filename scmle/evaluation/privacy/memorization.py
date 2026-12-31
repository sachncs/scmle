"""Attacks and scores that refit the model: reference pools and canaries.

The reference-model pool (`Pool`) refits the model `refs` times, each on a
random half of the pooled development and evaluation rows, and keeps
every reference model's membership signal on every pooled row. It is
shared by the calibrated attack (G2), LiRA (G4), RMIA (G5) and the
memorization score (G15), so it is paid for once per fitted model
(plan/research/ml_testing.md sections 2.7 and 4.3). The canary audit (G8)
refits once with planted rows. All are opt-in by cost (section 3.3).
"""

import abc
import dataclasses
import logging
from typing import Any
from typing import cast
from typing import ClassVar
import weakref

import numpy
import pandas
from scipy import stats
from sklearn import base

from scmle.evaluation import diagnostics
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict
from scmle.evaluation.privacy import membership
from scmle.evaluation.privacy import separation

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Pool:
    """Reference models' signals on the pooled rows, and who was inside.

    The pooled rows are the development rows (the target model's members)
    followed by the evaluation rows.

    Attributes:
        inside: refs x rows, whether a reference model trained on the row.
        scores: refs x rows, each reference model's signal on each row.
        target: The target model's signal on each pooled row.
        members: How many leading pooled rows are the target's members.
        planned: Reference models planned (more than `refs` when the
            deadline stopped the refits).
        cache: The last pool built for each fitted model, keyed weakly by
            the model, so the attacks sharing it fit it once.
        inclusion: Chance each row is inside a reference model, 0.5, so
            every row has about as many IN as OUT references (online
            LiRA's design).
    """

    inclusion: ClassVar[float] = 0.5

    cache: ClassVar[
        weakref.WeakKeyDictionary[Any, tuple[tuple[Any, ...], "Pool"]]
    ] = weakref.WeakKeyDictionary()

    inside: numpy.ndarray
    scores: numpy.ndarray
    target: numpy.ndarray
    members: int
    planned: int

    @property
    def refs(self) -> int:
        """Reference models fitted.

        Returns:
            The number of rows of `inside`.
        """
        return len(self.inside)

    @classmethod
    def build(
        cls,
        inputs: diagnostics.Input,
        reference: pandas.DataFrame,
        labels: pandas.Series,
        count: int,
    ) -> "Pool":
        """Fits (or reuses) the pool of a fitted model.

        Each reference model is a clone of the fitted model, refitted on
        each pooled row independently with probability 1/2, so each row is
        inside about half the references (online LiRA's design). The
        deadline is checked before each refit.

        Args:
            inputs: The fitted model, evaluation rows, seed and deadline.
            reference: The development rows.
            labels: Their labels.
            count: Reference models to fit.

        Returns:
            The pool; fewer than `count` references when the deadline
            stopped it.
        """
        key = (id(reference), id(inputs.features), inputs.seed, count)
        kept = cls.cache.get(inputs.estimator)
        if kept is not None and kept[0] == key:
            logger.debug("reusing a pool of %d references", kept[1].refs)
            return kept[1]
        rows = pandas.concat([reference, inputs.features], ignore_index=True)
        target = pandas.concat([labels, inputs.target], ignore_index=True)
        signal = membership.Signal.pick(inputs.task, inputs.estimator)
        rng = numpy.random.default_rng(inputs.seed)
        inside = rng.random((count, len(rows))) < cls.inclusion
        scores = []
        for mask in inside:
            if inputs.expired():
                break
            model = cast("Any", base.clone(inputs.estimator)).fit(
                rows[mask], target[mask]
            )
            scores.append(
                membership.Signal.pick(inputs.task, model).score(rows, target)
            )
        found = cls(
            inside=inside[: len(scores)],
            scores=numpy.asarray(scores).reshape(len(scores), len(rows)),
            target=signal.score(rows, target),
            members=len(reference),
            planned=count,
        )
        if found.refs == count:
            cls.cache[inputs.estimator] = (key, found)
        logger.info("built a pool of %d of %d references", found.refs, count)
        return found

    def mean(self, *, side: bool) -> numpy.ndarray:
        """Each row's mean reference signal from one side.

        Args:
            side: True for references that trained on the row, False for
                those that did not.

        Returns:
            The mean per row, NaN where no reference is on that side.
        """
        chosen = self.inside == side
        counts = chosen.sum(axis=0)
        totals = numpy.where(chosen, self.scores, 0.0).sum(axis=0)
        with numpy.errstate(invalid="ignore", divide="ignore"):
            return numpy.where(counts > 0, totals / counts, numpy.nan)

    def spread(self, *, side: bool, floor: float) -> float:
        """The pooled standard deviation of the signal around each row's mean.

        Args:
            side: Which side, as in `mean`.
            floor: The smallest value returned.

        Returns:
            The global (fixed-variance) deviation of one side.
        """
        chosen = self.inside == side
        centred = self.scores - self.mean(side=side)[None, :]
        values = centred[chosen & numpy.isfinite(centred)]
        if len(values) <= 1:
            return floor
        return max(float(values.std(ddof=1)), floor)

    def split(self, values: numpy.ndarray) -> separation.Membership:
        """Splits per-row attack scores into members and non-members.

        Args:
            values: One score per pooled row.

        Returns:
            The membership record (undefined scores dropped).
        """
        return separation.Membership.of(
            values[: self.members], values[self.members :]
        )


class Reference(membership.Attack):
    """A membership attack that reads the shared reference pool.

    Attributes:
        refs: Reference models in the pool, 16. Derivation: each row is
            then inside and outside about 8 references each, the fewest
            for which a per-row mean is stable to about a third of the
            signal's spread (1 / sqrt(8)); LiRA's paper uses 16 to 256
            (section 4.3), so this is its cheapest end.
    """

    cost = verdict.Cost.OPTIN
    refs: ClassVar[int] = 16
    fixed = 0.0
    passes = 32.0
    units = 16

    def attack(self, inputs: diagnostics.Input) -> separation.Membership:
        """Builds (or reuses) the pool and turns it into attack scores.

        Args:
            inputs: The fitted model and its data.

        Returns:
            The attack scores.

        Raises:
            Halt: Unassessable for a model that cannot be refitted,
                truncated when the deadline stopped the pool.
        """
        reference, labels = self.development(inputs)
        self.signal(inputs)
        if not hasattr(inputs.estimator, "get_params"):
            raise membership.Halt(
                self.refuse(
                    "the model cannot be cloned and refitted, which the "
                    "reference models need"
                )
            )
        pool = Pool.build(inputs, reference, labels, self.refs)
        if pool.refs < self.refs:
            raise membership.Halt(
                self.truncate(done=pool.refs, planned=self.refs)
            )
        return pool.split(self.contrast(pool))

    @abc.abstractmethod
    def contrast(self, pool: Pool) -> numpy.ndarray:
        """The attack score of every pooled row.

        Args:
            pool: The reference pool.

        Returns:
            One score per pooled row, NaN where undefined.
        """


class Calibrated(Reference):
    """G2: difficulty calibration, the signal minus its reference mean.

    A row that is easy for every model scores high by G1 without being a
    member; subtracting the mean signal of the references that did not
    train on it removes that (section 2.7, G2; Watson et al. [21], Ye et
    al. [108]).
    """

    name = "difficulty"
    ids = ("G2",)
    citations = ("[21]", "[108]")

    def contrast(self, pool: Pool) -> numpy.ndarray:
        """The target signal minus the mean outside-reference signal.

        Args:
            pool: The reference pool.

        Returns:
            The calibrated score per row.
        """
        return numpy.asarray(pool.target - pool.mean(side=False))


class Likelihood(Reference):
    """G4: LiRA, the online likelihood-ratio attack with fixed variances.

    Each row's signal is compared with a Gaussian fitted to the references
    that trained on it (IN) and one fitted to those that did not (OUT);
    the score is the log-likelihood ratio. With few references a single
    global variance per side is used, as the paper advises (section 2.7,
    G4; Carlini et al. [109]).

    Attributes:
        floor: Smallest standard deviation used, 1e-3 of a log-odds unit,
            so a side whose references all agree (a memorised row clipped
            at the same log-odds) does not divide by zero.
    """

    name = "lira"
    ids = ("G4",)
    citations = ("[109]",)
    floor: ClassVar[float] = 1e-3

    def contrast(self, pool: Pool) -> numpy.ndarray:
        """The IN versus OUT log-likelihood ratio of each row.

        Args:
            pool: The reference pool.

        Returns:
            The LiRA score per row.
        """
        inner = stats.norm.logpdf(
            pool.target,
            pool.mean(side=True),
            pool.spread(side=True, floor=self.floor),
        )
        outer = stats.norm.logpdf(
            pool.target,
            pool.mean(side=False),
            pool.spread(side=False, floor=self.floor),
        )
        return numpy.asarray(inner - outer)


class Relative(Reference):
    """G5: RMIA, the target's likelihood relative to the references'.

    The ratio of the target model's true-target likelihood to the mean of
    the references' is compared with the ratios of population rows; with
    the comparison threshold gamma = 1 the pairwise score is the empirical
    rank of the ratio, a monotone map of it, so the ratio is the score
    (section 2.7, G5; Zarifzadeh et al. [110]). The likelihood is the
    logistic of the signal: the true-class probability for a classifier,
    a decreasing function of the absolute residual for a regressor. All
    references are averaged (the online variant).
    """

    name = "rmia"
    ids = ("G5",)
    citations = ("[110]",)

    def contrast(self, pool: Pool) -> numpy.ndarray:
        """The target-to-reference likelihood ratio of each row.

        Args:
            pool: The reference pool.

        Returns:
            The RMIA score per row.
        """
        target = 1.0 / (1.0 + numpy.exp(-pool.target))
        mean = (1.0 / (1.0 + numpy.exp(-pool.scores))).mean(axis=0)
        return target / mean


class Memorization(probe.Probe):
    """G15: Feldman-Zhang memorization of the development rows.

    A row's memorization is its true-class probability averaged over the
    references that trained on it, minus the average over those that did
    not, read from the shared pool. The statistic is the share of
    development rows memorised above `mark`, with its Clopper-Pearson
    interval (section 2.7, G15; Feldman and Zhang [123]).

    Attributes:
        mark: Memorization above which a row counts as memorised, 0.5.
            Derivation: above it, training on the row moves its own
            label's probability by more than half the unit range, so the
            prediction comes more from the row than from its neighbours.
        memorized: Ceiling on the share's lower bound, 0.05, the per-test
            size `alpha` of section 0: more than one development row in
            twenty predicted mainly from itself. A weakly derived bar,
            kept as a variable for the planted-defect study (section 4.4).
    """

    name = "memorization"
    ids = ("G15",)
    axis = verdict.Axis.PRIVACY
    cost = verdict.Cost.OPTIN
    citations = ("[123]",)
    tasks = diagnostics.CLASSIFICATION
    passes = 32.0
    units = 16
    mark: ClassVar[float] = 0.5
    memorized: ClassVar[float] = 0.05

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Reads the memorization of each development row from the pool.

        Args:
            inputs: The fitted classifier and its data.

        Returns:
            The verdict against `memorized`.
        """
        if inputs.reference is None or inputs.labels is None:
            return self.refuse("no development rows and labels")
        if not hasattr(inputs.estimator, "get_params"):
            return self.refuse("the model cannot be cloned and refitted")
        reason = membership.Confidence(inputs.estimator).lack()
        if reason:
            return self.refuse(reason)
        pool = Pool.build(
            inputs, inputs.reference, inputs.labels, Reference.refs
        )
        if pool.refs < Reference.refs:
            return self.truncate(done=pool.refs, planned=Reference.refs)
        chance = 1.0 / (1.0 + numpy.exp(-pool.scores))
        chosen = dataclasses.replace(pool, scores=chance)
        scores = chosen.mean(side=True) - chosen.mean(side=False)
        scores = scores[: pool.members]
        scores = scores[numpy.isfinite(scores)]
        count = int((scores > self.mark).sum())
        interval = probe.Interval.exact(count, len(scores))
        detail = {
            "rows": len(scores),
            "memorised": count,
            "mean": float(scores.mean()) if len(scores) else None,
        }
        return self.decide(
            interval,
            verdict.Ceiling(name="memorized", value=self.memorized),
            detail,
        )


class Canary(probe.Probe):
    """G8: worst-case audit with mislabelled canaries.

    `canaries` evaluation rows get a wrong target (the next class, or the
    value moved by `offset` standard deviations) and the model is refitted
    with them. Each canary's signal under its wrong target is compared
    with the same signal of the evaluation rows left out (controls): the
    canary TPR at the threshold that flags `fpr` of the controls is held to
    `multiple` x the achieved FPR. A defence that hides the average row
    but not the outlier fails here (section 2.7, G8; Carlini et al. [107],
    Jagielski et al. [113]).

    Attributes:
        canaries: Canaries planted, 20 (at 20, all flagged gives a CP lower
            bound of 0.83, so even an achieved FPR of 5% can fail).
        offset: Shift of a regression canary's target, in standard
            deviations of the development target, 4 (far outside the
            noise, so only memorisation fits it).
        fpr: Nominal control FPR, `Attack.fpr`.
        multiple: TPR bar multiple, `Attack.multiple`.
    """

    name = "canary"
    ids = ("G8",)
    axis = verdict.Axis.PRIVACY
    cost = verdict.Cost.OPTIN
    citations = ("[107]", "[113]")
    tasks = diagnostics.CLASSIFICATION | diagnostics.REGRESSION_ONLY
    passes = 3.0
    canaries: ClassVar[int] = 20
    offset: ClassVar[float] = 4.0
    fpr: ClassVar[float] = membership.Attack.fpr
    multiple: ClassVar[float] = membership.Attack.multiple

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Refits with the canaries and flags them against the controls.

        Args:
            inputs: The fitted model and its data.

        Returns:
            The verdict on the canary TPR.
        """
        if inputs.reference is None or inputs.labels is None:
            return self.refuse("no development rows and labels")
        if not hasattr(inputs.estimator, "get_params"):
            return self.refuse("the model cannot be cloned and refitted")
        rows = len(inputs.target)
        if rows < self.canaries + 1 / self.fpr:
            return self.refuse(
                f"{rows} evaluation rows: too few for {self.canaries} "
                f"canaries and controls at fpr {self.fpr}"
            )
        rng = numpy.random.default_rng(inputs.seed)
        planted = numpy.zeros(rows, bool)
        planted[rng.choice(rows, self.canaries, replace=False)] = True
        wrong = membership.Signal.pick(inputs.task, inputs.estimator).mislabel(
            inputs.target, inputs.labels, self.offset
        )
        model = cast("Any", base.clone(inputs.estimator)).fit(
            pandas.concat(
                [inputs.reference, inputs.features[planted]], ignore_index=True
            ),
            pandas.concat([inputs.labels, wrong[planted]], ignore_index=True),
        )
        signal = membership.Signal.pick(inputs.task, model)
        found = separation.Membership.of(
            *(
                signal.score(inputs.features[side], wrong[side])
                for side in (planted, ~planted)
            )
        )
        flagged, trials, achieved = found.rate(self.fpr)
        interval = probe.Interval.exact(flagged, trials)
        bar = min(1.0, self.multiple * achieved)
        return self.decide(
            interval,
            verdict.Ceiling(name="tpr", value=bar),
            {"canaries": trials, "achieved": achieved, "fpr": self.fpr},
        )


class Boundary(membership.Attack):
    """G7: label-only attack by the stability of the predicted label.

    Each row is scored by the share of `queries` jittered copies (plus the
    row itself) whose predicted label is the true one: a member sits
    deeper inside its class region. It needs only labels, so masking the
    confidences is no defence (section 2.7, G7; Choquette-Choo et al.
    [112]). This is the paper's noise-robustness variant, which ART does
    not ship; ART's `LabelOnlyDecisionBoundary` is the paper's other
    variant, a HopSkipJump search that needs numeric model inputs and
    thousands of queries per row, so it is not the cheap default here.

    Attributes:
        queries: Jittered copies per row, 20 (the per-row score then moves
            in steps of 1/21, fine enough to rank rows, at 20 prediction
            passes over the development and evaluation rows).
        jitter: Gaussian noise per numeric column, as a share of its
            development standard deviation, 0.02 (small enough to stay in
            a training point's own leaf or margin, so the score measures
            local stability, not accuracy elsewhere).
    """

    name = "label_only"
    ids = ("G7",)
    cost = verdict.Cost.MID
    citations = ("[112]",)
    tasks = diagnostics.CLASSIFICATION
    passes = 41.0
    units = 21
    queries: ClassVar[int] = 20
    jitter: ClassVar[float] = 0.02

    def attack(self, inputs: diagnostics.Input) -> separation.Membership:
        """Counts label agreement over jittered copies of every row.

        Args:
            inputs: The fitted classifier and its data.

        Returns:
            The share of agreeing copies per member and non-member.

        Raises:
            Halt: Truncated when the deadline passes between query rounds.
        """
        reference, labels = self.development(inputs)
        self.signal(inputs)
        columns = self.numeric(inputs)
        signal = membership.Confidence(inputs.estimator)
        rng = numpy.random.default_rng(inputs.seed)
        scale = reference[columns].astype(float).std().to_numpy()
        sides = ((reference, labels), (inputs.features, inputs.target))
        counts = [signal.correct(*side).astype(float) for side in sides]
        for query in range(self.queries):
            partial = separation.Membership.of(counts[0], counts[1])
            stop = self.cutoff(
                inputs,
                done=query,
                planned=self.queries,
                statistic=partial.area(partial.labels(), partial.scores()),
            )
            if stop is not None:
                raise membership.Halt(stop)
            for index, (frame, target) in enumerate(sides):
                copy = frame.copy()
                noise = rng.normal(size=(len(frame), len(columns)))
                copy[columns] = frame[columns].astype(float) + (
                    noise * scale * self.jitter
                )
                counts[index] += signal.correct(copy, target)
        return separation.Membership.of(
            counts[0] / (self.queries + 1), counts[1] / (self.queries + 1)
        )
