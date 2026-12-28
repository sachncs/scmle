"""Delayed, partial and selected labels.

Three separate problems, one estimator each.

Delay. A case has *matured* when its outcome window has elapsed since the
prediction (`Estimate.matured`). Maturity is decided by prediction time, never
by whether a label arrived: when slow outcomes are the bad ones, the labels that
have arrived by now are biased towards the good ones, and a matured-by-arrival
estimate inherits that bias.

Selection. If a label is observed only for a subset chosen by a rule, the mean
loss over labelled cases is biased (verification bias; Begg and Greenes 1983,
abstract read, full text not retrieved: omitting unverified cases can seriously
bias estimates, and any adjustment needs an assumption about how cases were
selected for verification. Their own correction, a Bayes-rule adjustment of
sensitivity and specificity, is not used here). With the probability ``pi``
that a case is labelled *logged at decision time*, the Horvitz-Thompson mean
``(1/n) sum_i obs_i * loss_i / pi_i`` is unbiased for the mean loss over all
`n` cases without a model of the selection. It needs ``pi_i >= epsilon > 0``
and the logged ``pi`` to be the true one; `Uniformity.test` checks the rate
of an audit slice's own draws. Each term is at most ``bound / epsilon``, so a
batch mean is rescaled by ``epsilon / bound`` into ``[0, 1]`` before it goes
into a betting monitor (wider intervals are the price).

Without a logged propensity and without an audit slice the selection cannot be
tested and is not assumed away: the stream is `unverified` and
`Mechanism.actionable` is False, so no retrain, promotion or rollback may rest
on it. With an audit slice only, the estimate uses the audit-labelled cases
alone, each with weight ``1 / audit_rate``.

Feedback. A model's decisions can change the data that later trains and
evaluates it. Only a randomized bypass slice (a logged fraction of cases that
skip the model) can show it: a kernel two-sample test
(`scmle.assurance.robustness.shift.Kernel`) compares next-period features of
bypass and model-decided cases, and `Loop` reads its verdict. Without a
bypass slice the loop is undetectable and `FEEDBACK_UNVERIFIED` says so.
"""

import abc
from collections.abc import Sequence
import dataclasses
import enum
import logging
from typing import ClassVar

import numpy
from scipy import stats

from scmle.contracts import errors
from scmle.contracts import qualification

logger = logging.getLogger(__name__)

COMPLETE = "complete"
LOGGED_PROPENSITY = "logged_propensity"
AUDIT_SLICE = "audit_slice"
UNVERIFIED = "unverified"
LOOP_ALPHA = 0.05  # largest p-value that counts as a detected loop
MECHANISMS = (COMPLETE, LOGGED_PROPENSITY, AUDIT_SLICE, UNVERIFIED)
FEEDBACK_UNVERIFIED = (
    "no randomized bypass slice: a feedback loop cannot be detected from "
    "logs, retraining on the model's own decisions is unverified"
)


class Mechanism(enum.StrEnum):
    """How the labels of a batch were selected.

    Attributes:
        COMPLETE: Every label was observed.
        LOGGED_PROPENSITY: The probability of observing each label was logged.
        AUDIT_SLICE: A randomized audit slice was labelled.
        UNVERIFIED: The selection cannot be tested.
    """

    COMPLETE = COMPLETE
    LOGGED_PROPENSITY = LOGGED_PROPENSITY
    AUDIT_SLICE = AUDIT_SLICE
    UNVERIFIED = UNVERIFIED

    @property
    def actionable(self) -> bool:
        """Whether a retrain, promotion or rollback may rest on this stream.

        False only for `unverified`.
        """
        return self is not Mechanism.UNVERIFIED

    @classmethod
    def classify(
        cls,
        observed: numpy.ndarray,
        propensity: numpy.ndarray | None,
        audit: numpy.ndarray | None,
        epsilon: float,
    ) -> "Mechanism":
        """Determines the label mechanism a batch supports.

        Args:
            observed: Whether each matured case's label was observed.
            propensity: Logged probability of observing each label, or None.
            audit: Whether each case was in the audit slice, or None.
            epsilon: The smallest propensity the policy declares.

        Returns:
            `complete` when every label was observed; `logged_propensity` when
            every propensity is logged and at least `epsilon`; `audit_slice`
            when an audit slice exists and `epsilon > 0`; otherwise
            `unverified`.
        """
        if bool(numpy.all(observed)):
            return cls.COMPLETE
        if propensity is not None and epsilon > 0.0:
            values = numpy.asarray(propensity, dtype=float)
            if numpy.all(numpy.isfinite(values)) and numpy.all(
                values >= epsilon - 1e-12
            ):
                return cls.LOGGED_PROPENSITY
        if audit is not None and epsilon > 0.0 and bool(numpy.any(audit)):
            return cls.AUDIT_SLICE
        return cls.UNVERIFIED

    @classmethod
    def worst(cls, batches: Sequence["Estimate"]) -> "Mechanism":
        """Finds the weakest mechanism over a window of batches.

        Args:
            batches: The batch estimates.

        Returns:
            The mechanism that comes last in the order complete, logged
            propensity, audit slice, unverified; `complete` for no batches.
        """
        order = {m: i for i, m in enumerate(cls)}
        weakest = cls.COMPLETE
        for item in batches:
            if order[item.mechanism] > order[weakest]:
                weakest = item.mechanism
        return weakest


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Estimate:
    """The risk estimate of one matured batch.

    Attributes:
        mechanism: How the labels were selected.
        cases: Matured cases in the batch.
        labelled: Cases whose label was used.
        mean: Estimated mean loss over all matured cases, in loss units
            (None when unverified).
        scaled: `mean` rescaled into ``[0, 1]`` for a betting monitor (None
            when unverified).
        scale: The upper bound of `mean` (``bound / epsilon``).
    """

    mechanism: Mechanism
    cases: int
    labelled: int
    mean: float | None
    scaled: float | None
    scale: float

    @staticmethod
    def matured(batch: int, now: int, window: int) -> bool:
        """Reports whether a case predicted in `batch` has matured at `now`.

        Args:
            batch: Batch in which the case was predicted.
            now: Current batch.
            window: Batches an outcome needs to be known.

        Returns:
            True if at least `window` batches have passed.

        Raises:
            ValueError: If `window` is negative.
        """
        if window < 0:
            logger.debug("maturity refused: negative window")
            raise errors.InputError("window must not be negative")
        return now - batch >= window

    @classmethod
    def weigh(
        cls,
        loss: numpy.ndarray,
        observed: numpy.ndarray,
        propensity: numpy.ndarray | None,
        audit: numpy.ndarray | None,
        epsilon: float,
        bound: float = 1.0,
        signed: bool = False,
    ) -> "Estimate":
        """Estimates the Horvitz-Thompson mean loss of one matured batch.

        Args:
            loss: Loss of each matured case; entries of unobserved cases are
                ignored (they may be NaN).
            observed: Whether each label was observed.
            propensity: Logged probability of observing each label, or None.
            audit: Whether each case was in the audit slice, or None.
            epsilon: Smallest propensity (and audit rate) declared by the
                policy.
            bound: Upper bound of a loss.
            signed: Allow values in ``[-bound, bound]`` (paired differences).

        Returns:
            The estimate. For `audit_slice` the cases outside the slice are
            ignored and the audit rate is `epsilon`.

        Raises:
            ValueError: On misaligned inputs, or a loss outside
                ``[0, bound]``.
        """
        losses = numpy.asarray(loss, dtype=float)
        seen = numpy.asarray(observed, dtype=bool)
        if losses.shape != seen.shape or losses.size == 0:
            raise errors.InputError(
                "loss and observed must be aligned and non-empty"
            )
        if propensity is not None and numpy.shape(propensity) != seen.shape:
            raise errors.InputError("propensity must be aligned with the cases")
        if audit is not None and numpy.shape(audit) != seen.shape:
            raise errors.InputError("audit must be aligned with the cases")
        used = losses[seen]
        floor = -bound if signed else 0.0
        if (
            numpy.any(~numpy.isfinite(used))
            or numpy.any(used < floor)
            or numpy.any(used > bound)
        ):
            raise errors.InputError(
                "observed losses must be finite and within [0, bound]"
            )
        mechanism = Mechanism.classify(seen, propensity, audit, epsilon)
        logger.debug("batch label mechanism: %s", mechanism.value)
        return Weighting.registry[mechanism](
            losses=losses,
            seen=seen,
            propensity=propensity,
            audit=audit,
            epsilon=epsilon,
            bound=bound,
        ).estimate()


@dataclasses.dataclass(frozen=True, kw_only=True)
class Weighting(abc.ABC):
    """One matured batch, weighted the way its label mechanism allows.

    Each subclass is one mechanism; defining it registers it, so the
    estimator is an override rather than a branch on the mechanism.

    Attributes:
        losses: Loss of each matured case (unobserved entries ignored).
        seen: Whether each label was observed.
        propensity: Logged probability of observing each label, or None.
        audit: Whether each case was in the audit slice, or None.
        epsilon: Smallest propensity (and audit rate) the policy declares.
        bound: Upper bound of a loss.
        mechanism: The mechanism a subclass estimates under.
        registry: Subclass by mechanism.
    """

    mechanism: ClassVar[Mechanism]
    registry: ClassVar[dict[Mechanism, type["Weighting"]]] = {}

    losses: numpy.ndarray
    seen: numpy.ndarray
    propensity: numpy.ndarray | None
    audit: numpy.ndarray | None
    epsilon: float
    bound: float

    def __init_subclass__(cls) -> None:
        """Registers a mechanism subclass under its mechanism."""
        super().__init_subclass__()
        Weighting.registry[cls.mechanism] = cls

    @property
    def cases(self) -> int:
        """The number of matured cases."""
        return int(self.seen.size)

    @abc.abstractmethod
    def estimate(self) -> Estimate:
        """Estimates the batch's mean loss under this mechanism.

        Returns:
            The estimate.
        """

    def weighted(self, total: float, counted: int) -> Estimate:
        """Builds an inverse-probability estimate from its weighted total.

        Args:
            total: Sum of the weighted losses.
            counted: Cases whose label was used.

        Returns:
            The estimate, its mean rescaled by ``epsilon / bound``.
        """
        scale = self.bound / self.epsilon
        mean = total / self.cases
        return Estimate(
            mechanism=self.mechanism,
            cases=self.cases,
            labelled=counted,
            mean=mean,
            scaled=min(mean / scale, 1.0),
            scale=scale,
        )


class Unverified(Weighting):
    """A batch whose selection cannot be tested: no estimate."""

    mechanism = Mechanism.UNVERIFIED

    def estimate(self) -> Estimate:
        """Refuses a mean for an untestable selection.

        Returns:
            An estimate with no mean and no labelled case.
        """
        return Estimate(
            mechanism=self.mechanism,
            cases=self.cases,
            labelled=0,
            mean=None,
            scaled=None,
            scale=self.bound,
        )


class Complete(Weighting):
    """A batch with every label observed: the plain mean."""

    mechanism = Mechanism.COMPLETE

    def estimate(self) -> Estimate:
        """Averages the observed losses.

        Returns:
            The mean loss, rescaled by `bound`.
        """
        mean = float(self.losses[self.seen].mean())
        return Estimate(
            mechanism=self.mechanism,
            cases=self.cases,
            labelled=int(self.seen.sum()),
            mean=mean,
            scaled=mean / self.bound,
            scale=self.bound,
        )


class Logged(Weighting):
    """A batch with logged propensities: Horvitz-Thompson weights."""

    mechanism = Mechanism.LOGGED_PROPENSITY

    def estimate(self) -> Estimate:
        """Weights each observed loss by its inverse propensity.

        Returns:
            The Horvitz-Thompson mean loss.
        """
        weights = 1.0 / numpy.asarray(self.propensity, dtype=float)
        total = float(
            numpy.sum(
                numpy.where(self.seen, self.losses, 0.0) * weights * self.seen
            )
        )
        return self.weighted(total, int(self.seen.sum()))


class Audited(Weighting):
    """A batch with a randomized audit slice: the slice alone, reweighted."""

    mechanism = Mechanism.AUDIT_SLICE

    def estimate(self) -> Estimate:
        """Weights each audited loss by the inverse audit rate `epsilon`.

        Returns:
            The audit-slice mean loss over all cases.
        """
        chosen = numpy.asarray(self.audit, dtype=bool) & self.seen
        total = (
            float(numpy.sum(numpy.where(chosen, self.losses, 0.0)))
            / self.epsilon
        )
        return self.weighted(total, int(chosen.sum()))


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Uniformity:
    """Result of the audit-slice uniformity test.

    Attributes:
        audited: Cases that were audited.
        cases: Cases logged.
        rate: Declared audit rate.
        p_value: Two-sided exact binomial p-value.
        passed: Whether the p-value is above the level.
    """

    audited: int
    cases: int
    rate: float
    p_value: float
    passed: bool

    @classmethod
    def test(
        cls, audit: numpy.ndarray, rate: float, alpha: float = 0.001
    ) -> "Uniformity":
        """Tests that the audit slice's draws have the declared rate.

        A two-sided exact binomial test of the number of audited cases
        against `rate`. It catches a slice that is not drawn at the declared
        rate; it cannot show independence from the covariates or the outcome.

        Args:
            audit: Whether each logged case was audited.
            rate: Declared audit rate, in ``(0, 1)``.
            alpha: Level of the test.

        Returns:
            The audited and logged counts, the declared rate, the p-value,
            and whether the p-value is above `alpha`.

        Raises:
            ValueError: If `rate` is not strictly between 0 and 1.
        """
        flags = numpy.asarray(audit, dtype=bool)
        if not 0.0 < rate < 1.0:
            raise errors.InputError("rate must be strictly between 0 and 1")
        result = stats.binomtest(int(flags.sum()), int(flags.size), rate)
        return cls(
            audited=int(flags.sum()),
            cases=int(flags.size),
            rate=rate,
            p_value=float(result.pvalue),
            passed=bool(result.pvalue > alpha),
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Loop:
    """Feedback-loop evidence from a randomized bypass slice.

    The check is a kernel two-sample test
    (`scmle.assurance.robustness.shift.Kernel`) of next-period features of
    model-decided cases against those of cases whose decision bypassed the
    model; a small p-value is evidence that the model's decisions change the
    data it will see.

    Attributes:
        rate: Share of cases that bypassed the model.
        check: The two-sample test's result, or None if it was not run.
    """

    rate: float
    check: qualification.Check | None = None

    @property
    def verdict(self) -> str:
        """The feedback-loop verdict.

        `unverified` without a bypass slice or check, `loop_detected` if the
        p-value is at most `LOOP_ALPHA`, otherwise `no_loop_detected`.
        """
        if self.rate <= 0.0 or self.check is None:
            return UNVERIFIED
        if self.check.p_value is not None and self.check.p_value <= LOOP_ALPHA:
            logger.info("feedback loop detected")
            return "loop_detected"
        return "no_loop_detected"
