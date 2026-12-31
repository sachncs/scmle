"""Empirical lower bounds on epsilon for a model that claims DP.

A model advertises differential privacy by carrying `epsilon` (and
optionally `delta`) together with a privacy `accountant`, the diffprivlib
convention. `epsilon` alone is not a claim: scikit-learn's SVR,
HuberRegressor and SGD models use the same name for a loss parameter, and
auditing them against it would refute a guarantee nobody made. These
audits refit it with and without planted canaries and turn how well an
attacker tells the two apart into a lower confidence bound on epsilon; a
bound above the claim proves the claim false (plan/research/ml_testing.md
section 2.7, G13 and G14). Without a claim they are unassessable: there
is nothing to audit (section 3.2 gates them only where DP is advertised).
"""

import abc
from collections.abc import Mapping
import dataclasses
import logging
import math
from typing import Any
from typing import cast
from typing import ClassVar

import numpy
import pandas
from scipy import optimize
from scipy import stats
from sklearn import base

from scmle.evaluation import diagnostics
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict
from scmle.evaluation.privacy import membership

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Claim:
    """An advertised differential-privacy guarantee.

    Attributes:
        epsilon: The claimed epsilon.
        delta: The claimed delta (0 for pure DP).
    """

    epsilon: float
    delta: float


class Audit(probe.Probe):
    """A DP audit: refits the advertised mechanism and bounds epsilon.

    Attributes:
        beta: The audit's error rate, 0.05 (section 3.2, `beta`): the
            reported bound is below the true epsilon with probability at
            least 1 - `beta`, so a correct implementation is flagged at
            most that often.
        offset: Shift of a canary's target or features, in development
            standard deviations, 4 (far outside the data, so its influence
            on the fit is not diluted by neighbours).
    """

    variables = ("beta",)
    axis = verdict.Axis.PRIVACY
    cost = verdict.Cost.OPTIN
    family = "dp"
    tasks = diagnostics.CLASSIFICATION | diagnostics.REGRESSION_ONLY
    beta: ClassVar[float] = 0.05
    offset: ClassVar[float] = 4.0

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Reads the claim and runs the audit.

        Args:
            inputs: The fitted model and its data.

        Returns:
            The verdict, unassessable without a claim, development rows or
            a refittable model.
        """
        claim = getattr(inputs.estimator, "epsilon", None)
        if claim is None or not hasattr(inputs.estimator, "accountant"):
            return self.refuse(
                "no differential-privacy claim: the model has no epsilon "
                "with a privacy accountant"
            )
        if inputs.reference is None or inputs.labels is None:
            return self.refuse("no development rows and labels")
        if not hasattr(inputs.estimator, "get_params"):
            return self.refuse("the model cannot be cloned and refitted")
        signal = membership.Signal.pick(inputs.task, inputs.estimator)
        if signal.lack():
            return self.refuse(signal.lack())
        delta = float(getattr(inputs.estimator, "delta", 0.0) or 0.0)
        claimed = Claim(epsilon=float(claim), delta=delta)
        try:
            return self.audit(inputs, inputs.reference, inputs.labels, claimed)
        except membership.Halt as halt:
            # handled: the halt carries the verdict the probe returns
            return halt.verdict

    @abc.abstractmethod
    def audit(
        self,
        inputs: diagnostics.Input,
        reference: pandas.DataFrame,
        labels: pandas.Series,
        claim: Claim,
    ) -> verdict.Verdict:
        """Runs the audit against the claim.

        Args:
            inputs: The fitted model and its data.
            reference: The development rows.
            labels: Their labels.
            claim: The advertised guarantee.

        Returns:
            The verdict.

        Raises:
            Halt: With a refusal or truncation verdict.
        """

    def refit(
        self,
        inputs: diagnostics.Input,
        rows: pandas.DataFrame,
        target: pandas.Series,
        run: int,
    ) -> Any:
        """Fits a fresh copy of the mechanism, reseeded per run.

        Args:
            inputs: The fitted model (cloned) and seed.
            rows: Training rows.
            target: Their targets.
            run: The run number, added to the seed.

        Returns:
            The fitted copy.
        """
        model = cast("Any", base.clone(inputs.estimator))
        if "random_state" in model.get_params():
            model.set_params(random_state=inputs.seed + run)
        return model.fit(
            rows.reset_index(drop=True), target.reset_index(drop=True)
        )

    def bound(
        self,
        claim: Claim,
        low: float,
        point: float,
        detail: Mapping[str, object],
    ) -> verdict.Verdict:
        """Holds the epsilon lower bound to the claim.

        Args:
            claim: The advertised guarantee.
            low: The lower confidence bound on epsilon.
            point: The point estimate.
            detail: Audit-specific counts.

        Returns:
            Fail when the bound exceeds the claimed epsilon, else pass.
        """
        interval = probe.Interval(estimate=point, low=low, high=max(point, low))
        return self.decide(
            interval,
            verdict.Ceiling(name="epsilon", value=claim.epsilon),
            {**detail, "delta": claim.delta, "beta": self.beta},
        )


class Multi(Audit):
    """G13: the multi-run audit with one out-of-distribution canary.

    The mechanism is refitted `runs` times on the development rows and
    `runs` times with one canary added: the first development row with
    every numeric feature `offset` deviations above its mean and a wrong
    target (`Signal.mislabel`). The canary's membership signal is the
    attacker's score. A threshold is chosen on the first half of the runs
    (the one maximising the point epsilon) and applied to the second half,
    whose false-positive and false-negative rates get one-sided
    Clopper-Pearson upper bounds at `beta` / 2 each; then epsilon >=
    log((1 - delta - FNR) / FPR) (section 2.7, G13; Jagielski et al.
    [119], Nasr et al. [120], Tramer et al. [121]).

    Attributes:
        runs: Refits per arm, 100 (with 50 per arm in the second half the
            largest provable bound is log(0.929 / 0.071) = 2.6, enough to
            refute a claim of 1; cheap for a GLM).
        continuity: Added to a zero count in the point estimate, 0.5 (the
            usual continuity correction, so the estimate stays finite).
    """

    name = "dp_multirun"
    ids = ("G13",)
    citations = ("[119]", "[120]", "[121]")
    passes = 4.0
    units = 200
    runs: ClassVar[int] = 100
    continuity: ClassVar[float] = 0.5

    def audit(
        self,
        inputs: diagnostics.Input,
        reference: pandas.DataFrame,
        labels: pandas.Series,
        claim: Claim,
    ) -> verdict.Verdict:
        """Refits with and without the canary and bounds epsilon.

        Args:
            inputs: The fitted model and its data.
            reference: The development rows.
            labels: Their labels.
            claim: The advertised guarantee.

        Returns:
            The verdict.

        Raises:
            Halt: Truncated when the deadline cut the runs.
        """
        canary = reference.iloc[[0]].copy()
        numeric = [c for c in inputs.plan.numeric if c in reference]
        frame = reference[numeric].astype(float)
        canary[numeric] = (frame.mean() + self.offset * frame.std()).to_numpy()
        signal = membership.Signal.pick(inputs.task, inputs.estimator)
        wrong = signal.mislabel(labels.iloc[:1], labels, self.offset)
        scores: list[list[float]] = [[], []]
        planned = 2 * self.runs
        for run in range(planned):
            stop = self.cutoff(inputs, done=run, planned=planned)
            if stop is not None:
                raise membership.Halt(stop)
            side = run % 2
            rows = [reference, canary][: side + 1]
            target = [labels, wrong][: side + 1]
            model = self.refit(
                inputs, pandas.concat(rows), pandas.concat(target), run
            )
            fitted = membership.Signal.pick(inputs.task, model)
            scores[side].append(float(fitted.score(canary, wrong)[0]))
        return self.separate(
            claim, numpy.asarray(scores[1]), numpy.asarray(scores[0])
        )

    def point(self, claim: Claim, positives: float, negatives: float) -> float:
        """Epsilon from a false-negative and a false-positive rate.

        Args:
            claim: The advertised guarantee (its delta).
            positives: The false-negative rate.
            negatives: The false-positive rate.

        Returns:
            max(0, log((1 - delta - FNR) / FPR)); 0 when the numerator is
            not positive.
        """
        numerator = 1.0 - claim.delta - positives
        if numerator <= 0.0 or negatives <= 0.0:
            return 0.0
        return max(0.0, math.log(numerator / negatives))

    def separate(
        self, claim: Claim, inside: numpy.ndarray, outside: numpy.ndarray
    ) -> verdict.Verdict:
        """Chooses a threshold on the first half, bounds on the second.

        Args:
            claim: The advertised guarantee.
            inside: Canary scores of the runs with the canary.
            outside: Canary scores of the runs without it.

        Returns:
            The verdict on the epsilon lower bound.
        """
        half = min(len(inside), len(outside)) // 2
        first = inside[:half], outside[:half]
        second = inside[half:], outside[half:]
        floor = self.continuity / max(half, 1)
        candidates = numpy.unique(numpy.r_[first[0], first[1]])
        threshold = max(
            candidates,
            key=lambda t: self.point(
                claim,
                float((first[0] < t).mean()),
                max(float((first[1] >= t).mean()), floor),
            ),
        )
        misses = int((second[0] < threshold).sum())
        alarms = int((second[1] >= threshold).sum())
        level = 1.0 - self.beta
        high = (
            probe.Interval.exact(misses, len(second[0]), level).high or 1.0,
            probe.Interval.exact(alarms, len(second[1]), level).high or 1.0,
        )
        trials = max(len(second[1]), 1)
        estimate = self.point(
            claim,
            misses / max(len(second[0]), 1),
            max(alarms, self.continuity) / trials,
        )
        low = self.point(claim, high[0], high[1])
        return self.bound(
            claim,
            low,
            estimate,
            {
                "runs": len(inside) + len(outside),
                "misses": misses,
                "alarms": alarms,
            },
        )


class Single(Audit):
    """G14: the one-run audit with many canaries.

    `canaries` evaluation rows get a wrong target and each is added to the
    training rows with probability 1/2, for a single refit. The attacker
    guesses "inside" for the half with the highest membership signal. Under
    epsilon-DP the number of correct guesses is stochastically dominated
    by Binomial(m, e^eps / (1 + e^eps)), so the smallest epsilon whose
    upper tail at the observed count reaches `beta` is a lower confidence
    bound (section 2.7, G14; Steinke et al. [122]). The bound is for pure
    DP only; a passing one-run audit under-estimates epsilon and is
    reported as weak evidence (section 4.4).

    Attributes:
        canaries: Canaries planted, 200 (at 200, all correct proves
            epsilon >= 3.6, enough to refute a claim of 1).
        inclusion: Chance each canary is trained on, 0.5 (Steinke et
            al.'s design: the guesses are then fair coin flips under no
            leakage).
    """

    name = "dp_onerun"
    ids = ("G14",)
    cost = verdict.Cost.MID
    citations = ("[122]",)
    passes = 2.0
    canaries: ClassVar[int] = 200
    inclusion: ClassVar[float] = 0.5

    def audit(
        self,
        inputs: diagnostics.Input,
        reference: pandas.DataFrame,
        labels: pandas.Series,
        claim: Claim,
    ) -> verdict.Verdict:
        """Plants the canaries, refits once and bounds epsilon.

        Args:
            inputs: The fitted model and its data.
            reference: The development rows.
            labels: Their labels.
            claim: The advertised guarantee.

        Returns:
            The verdict; unassessable for a claim with delta > 0.
        """
        if claim.delta > 0.0:
            return self.refuse(
                "the one-run bound is implemented for pure epsilon-DP "
                "only; the claim has delta > 0"
            )
        rng = numpy.random.default_rng(inputs.seed)
        count = min(self.canaries, len(inputs.target))
        chosen = rng.choice(len(inputs.target), count, replace=False)
        rows = inputs.features.iloc[chosen].reset_index(drop=True)
        signal = membership.Signal.pick(inputs.task, inputs.estimator)
        wrong = signal.mislabel(
            inputs.target.iloc[chosen].reset_index(drop=True),
            labels,
            self.offset,
        )
        inside = rng.random(count) < self.inclusion
        model = self.refit(
            inputs,
            pandas.concat([reference, rows[inside]]),
            pandas.concat([labels, wrong[inside]]),
            0,
        )
        scores = membership.Signal.pick(inputs.task, model).score(rows, wrong)
        order = numpy.lexsort((rng.random(count), scores))
        guess = numpy.zeros(count, bool)
        guess[order[count - count // 2 :]] = True
        correct = int((guess == inside).sum())
        low = self.lowest(correct, count)
        share = min(max(correct, 0.5), count - 0.5) / count
        estimate = max(0.0, math.log(share / (1.0 - share)))
        return self.bound(
            claim,
            low,
            estimate,
            {
                "canaries": count,
                "correct": correct,
                "caveat": "a passing one-run audit under-estimates "
                "epsilon: weak evidence, reported as an exclusion",
            },
        )

    def lowest(self, correct: int, count: int) -> float:
        """The smallest epsilon whose binomial tail reaches `beta`.

        Args:
            correct: Correct guesses.
            count: Guesses.

        Returns:
            The epsilon lower bound, 0 when chance explains the count.
        """
        if stats.binom.sf(correct - 1, count, 0.5) >= self.beta:
            return 0.0
        top = 1.0 - 1e-12
        if stats.binom.sf(correct - 1, count, top) < self.beta:
            return math.log(top / (1.0 - top))
        chance = cast(
            "float",
            optimize.brentq(
                lambda p: stats.binom.sf(correct - 1, count, p) - self.beta,
                0.5,
                top,
            ),
        )
        return math.log(chance / (1.0 - chance))
