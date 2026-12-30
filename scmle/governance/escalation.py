"""Selective prediction: when to stop and ask a human.

Cases are routed to a human when a score ``g`` is below a threshold ``tau``.
Coverage is ``phi(tau) = P(g >= tau)`` and selective risk
``R(tau) = E[loss | g >= tau]``; the trade-off between them is the object of
El-Yaniv and Wiener (JMLR 11, 2010) and, for deep classifiers, Geifman and
El-Yaniv (arXiv:1705.08500). Both were read on 2026-11-05: coverage is the
mean of the selection function, the selective risk is the risk over the
accepted region, and Geifman and El-Yaniv's guarantee is that the selective
risk is at most the target ``r*`` with probability at least ``1 - delta`` over
an i.i.d. labelled sample (their Theorem 3.2; an i.i.d. assumption, not only
exchangeability).

Score. `Routing.ambiguity` turns the conformal set size and the novelty
flag into ``g = 1 / |set|`` (0 for an empty or unbounded set, or a novel
case). The set carries a finite-sample marginal coverage statement; a
softmax margin does not.

Threshold. `Threshold.select` picks ``tau`` on matured calibration cases by
fixed-sequence testing over a grid fixed in advance: from the most
conservative ``tau`` (answer only the top score) to the least, test
``H: R(tau) > r*`` with the exact binomial p-value
``P(Bin(n, r*) <= errors)``, stop at the first non-rejection and take the
least conservative ``tau`` whose hypothesis was rejected. That controls
``P(R(tau_hat) > r*) <= delta`` when the calibration cases are i.i.d. draws
from the deployment distribution and the losses are 0 or 1. This is the
fixed-sequence procedure of "Learn then Test" (Angelopoulos, Bates, Candes,
Jordan and Lei, arXiv:2110.01052, read on 2026-11-05): test hypotheses in a
fixed order from the most promising value and stop at the first
non-rejection (Section 2.3.1, Proposition 3: family-wise error control),
with, for selective classification, the exact binomial tail as p-value
(Section 4). The paper states an i.i.d. calibration set; the random number of
answered cases (the denominator of the selective risk) is how the paper's
selective-classification experiment is set up, and this module repeats it
without re-deriving it. With weights the
sample is replaced by its Kish effective size and the weighted error count is
rounded up; that is an approximation and is reported as such. With no ``tau``
rejected the answer is ``+inf``: everything is escalated.

Capacity. `Routing.route` never raises ``tau`` to fit the human capacity
``c_max``: escalations beyond the budget are not answered by the model, they
receive the declared safe default action and a backlog entry.

Under shift the guarantee lapses; the loop watches the selective risk of
answered cases with an anytime-valid alarm (`scmle.monitoring.
sequential_tests.Tripwire`) and halts when it excludes ``r*``.
"""

from collections.abc import Sequence
import dataclasses
import logging
import math
from typing import Any
from typing import ClassVar
from typing import Self

import numpy
from scipy import stats

from scmle.contracts import records
import scmle.contracts.errors

ANSWERED = "answered"
ESCALATED = "escalated"
SAFE_DEFAULT = "safe_default"
DEFAULT_GRID = 101

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Step:
    """One tested threshold of the fixed sequence.

    Attributes:
        tau: Threshold.
        cases: Answered cases at `tau` (effective size when weighted).
        errors: Error count used by the test (rounded up when weighted); 0
            for a threshold skipped as too small to test.
        p_value: Exact binomial p-value of ``H: R(tau) > r*``; 1.0 for a
            skipped threshold.
        rejected: Whether `p_value <= delta`; False for a skipped threshold.
    """

    tau: float
    cases: int
    errors: int
    p_value: float
    rejected: bool

    @staticmethod
    def binomial(errors: int, cases: int, r_star: float) -> float:
        """Exact p-value of ``H: R > r*``: ``P(Bin(cases, r*) <= errors)``.

        Args:
            errors: Number of errors observed.
            cases: Number of cases.
            r_star: The risk bound under the hypothesis.

        Returns:
            The binomial probability of at most `errors` errors in `cases`
            cases at risk `r_star`; 1.0 when there are no cases.
        """
        if cases <= 0:
            return 1.0
        return float(stats.binom.cdf(errors, cases, r_star))


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Calibration:
    """A checked calibration set: scores, losses and optional weights.

    Attributes:
        score: The score of each case, in [0, 1].
        losses: The non-negative loss of each case.
        weights: Positive weights, one per case, or None.
    """

    score: numpy.ndarray
    losses: numpy.ndarray
    weights: numpy.ndarray | None = None

    @classmethod
    def temper(cls, score: Any, loss: Any, weights: Any = None) -> Self:
        """Checks a calibration set and returns it as arrays.

        Args:
            score: The score of each case, in [0, 1].
            loss: The non-negative loss of each case.
            weights: Optional positive weights, one per case.

        Returns:
            The calibration set with the scores, the losses and the weights
            (None if none were given) as float arrays.

        Raises:
            ValueError: If the score and loss are not aligned and
                one-dimensional, a value is non-finite or out of range, or the
                weights are not positive and aligned.
        """
        g = numpy.asarray(score, dtype=float)
        values = numpy.asarray(loss, dtype=float)
        if g.shape != values.shape or g.ndim != 1:
            raise scmle.contracts.errors.InputError(
                "score and loss must be aligned one-dimensional"
            )
        if (
            numpy.any(~numpy.isfinite(g))
            or numpy.any(g < 0)
            or numpy.any(g > 1)
        ):
            raise scmle.contracts.errors.InputError(
                "score must be finite and within [0, 1]"
            )
        if numpy.any(~numpy.isfinite(values)) or numpy.any(values < 0):
            raise scmle.contracts.errors.InputError(
                "loss must be finite and non-negative"
            )
        w = None
        if weights is not None:
            w = numpy.asarray(weights, dtype=float)
            if (
                w.shape != g.shape
                or numpy.any(~numpy.isfinite(w))
                or numpy.any(w <= 0)
            ):
                raise scmle.contracts.errors.InputError(
                    "weights must be positive and aligned"
                )
        return cls(score=g, losses=values, weights=w)

    @staticmethod
    def space(grid: Sequence[float] | None) -> numpy.ndarray:
        """Returns the thresholds to test, most conservative first.

        Args:
            grid: The thresholds, or None for `DEFAULT_GRID` points from 1 to
                0.

        Returns:
            The thresholds as floats.

        Raises:
            ValueError: If the grid is empty or not strictly decreasing.
        """
        points = (
            numpy.linspace(1.0, 0.0, DEFAULT_GRID)
            if grid is None
            else numpy.asarray(grid, dtype=float)
        )
        if points.size == 0 or numpy.any(numpy.diff(points) >= 0):
            raise scmle.contracts.errors.InputError(
                "grid must be strictly decreasing"
            )
        return points

    def probe(
        self, tau: float, needed: int, r_star: float, delta: float
    ) -> Step:
        """Tests one threshold of the fixed sequence.

        Args:
            tau: The threshold; cases with score at least `tau` are answered.
            needed: Smallest answered (effective) size worth testing.
            r_star: Target selective risk.
            delta: Level of the test.

        Returns:
            The step: skipped as not rejected (no errors, p-value 1) when the
            answered size is below `needed`, otherwise the binomial test of
            the answered error count against `r_star`.
        """
        answered = self.score >= tau
        count = int(answered.sum())
        w = self.weights
        if w is None:
            used = count
        elif count:
            weight = w[answered]
            used = math.floor(
                float(weight.sum()) ** 2 / float((weight**2).sum())
            )
        else:
            used = 0
        if used < needed:
            return Step(
                tau=tau, cases=used, errors=0, p_value=1.0, rejected=False
            )
        if w is None:
            errors = math.ceil(float(self.losses[answered].sum()) - 1e-12)
        else:
            weight = w[answered]
            rate = float(
                (weight * self.losses[answered]).sum() / float(weight.sum())
            )
            errors = math.ceil(rate * used - 1e-12)
        p = Step.binomial(errors, used, r_star)
        return Step(
            tau=tau, cases=used, errors=errors, p_value=p, rejected=p <= delta
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Threshold:
    """The selected threshold and the sequence that led to it.

    Attributes:
        tau: Selected threshold; ``+inf`` when none was rejected.
        coverage: Unweighted share of calibration cases answered at `tau`; 0
            when none was rejected.
        risk: Observed unweighted mean loss of the cases answered at `tau`
            (NaN when none was rejected, since nothing is answered).
        target: Target risk.
        delta: Level of the guarantee.
        weighted: Whether Kish effective sizes were used (approximate).
        steps: The sequence in the order visited, including thresholds
            skipped for a too small sample and the first one not rejected.
        spelling: Field names to the stored keys; `read` gives the field
            names back.
    """

    spelling: ClassVar[records.Spelling] = records.Spelling(
        renames={"r_star": "target"}
    )

    tau: float
    coverage: float
    risk: float
    target: float
    delta: float
    weighted: bool
    steps: tuple[Step, ...]

    @property
    def saturated(self) -> bool:
        """Whether no threshold passed (``tau = +inf``)."""
        return math.isinf(self.tau)

    def encode(self) -> dict[str, Any]:
        """JSON-ready record (``+inf`` and NaN are written as ``null``).

        Returns:
            The result's fields, with an infinite threshold and a NaN risk
            written as None and each step as a dict.
        """
        return self.spelling.write(
            {
                "tau": None if self.saturated else self.tau,
                "coverage": self.coverage,
                "risk": None if math.isnan(self.risk) else self.risk,
                "r_star": self.target,
                "delta": self.delta,
                "weighted": self.weighted,
                "steps": [dataclasses.asdict(s) for s in self.steps],
            }
        )

    @classmethod
    def select(
        cls,
        score: Any,
        loss: Any,
        r_star: float,
        delta: float,
        weights: Any = None,
        grid: Sequence[float] | None = None,
        minimum: int = 1,
    ) -> Self:
        """Fixed-sequence selection of the least conservative safe ``tau``.

        Args:
            score: Score ``g`` of each matured calibration case, in
                ``[0, 1]``.
            loss: Loss of each case; the test is exact for losses in {0, 1}
                (an error count is the total loss rounded up).
            r_star: Target selective risk, in ``(0, 1)``.
            delta: Level, in ``(0, 1)``: the chance that the selected
                threshold has true risk above `r_star` is at most `delta`.
            weights: Optional positive weights (Horvitz-Thompson weights
                ``1 / pi``); their effect is described in the module
                docstring.
            grid: Thresholds in the order from most to least conservative,
                fixed before looking at the data (default: 101 points from 1
                to 0). It must not depend on the calibration losses.
            minimum: Smallest answered sample worth testing. Thresholds whose
                answered (effective) size is below the larger of `minimum`
                and the size at which a zero-error sample could reject
                (``ceil(log(delta) / log(1 - r*))``) are skipped without a
                test and recorded as not rejected; the sequence goes on to
                the next threshold. Below the zero-error size a threshold
                could not be rejected anyway, and skipping depends on the
                scores and weights only, not on the losses.

        Returns:
            The result. ``tau = +inf`` when every threshold is skipped (for
            example too few calibration cases for `r_star` at `delta`) or the
            first threshold actually tested is not rejected.

        Raises:
            ValueError: If `r_star` or `delta` is not strictly between 0 and
                1, the calibration inputs are invalid (see
                `Calibration.temper`), or the grid is empty or not strictly
                decreasing.
        """
        if not 0.0 < r_star < 1.0 or not 0.0 < delta < 1.0:
            raise scmle.contracts.errors.InputError(
                "r_star and delta must be strictly between 0 and 1"
            )
        calibration = Calibration.temper(score, loss, weights)
        points = Calibration.space(grid)
        steps: list[Step] = []
        chosen = math.inf
        needed = max(minimum, math.ceil(math.log(delta) / math.log1p(-r_star)))
        for tau in points:
            step = calibration.probe(float(tau), needed, r_star, delta)
            steps.append(step)
            if step.cases < needed:
                continue
            if not step.rejected:
                break
            chosen = float(tau)
        coverage, risk = 0.0, math.nan
        if math.isinf(chosen):
            logger.debug("no threshold rejected; every case escalates")
        else:
            answered = calibration.score >= chosen
            coverage = float(answered.mean())
            risk = float(calibration.losses[answered].mean())
        return cls(
            tau=chosen,
            coverage=coverage,
            risk=risk,
            target=r_star,
            delta=delta,
            weighted=calibration.weights is not None,
            steps=tuple(steps),
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Curve:
    """The empirical risk-coverage curve and its area.

    Attributes:
        tau: Thresholds, from 1 down to 0.
        coverage: Weighted share answered at each threshold.
        risk: Weighted selective risk at each threshold; NaN where nothing
            is answered.
        aurc: Trapezoidal area under risk against coverage over the
            thresholds with a defined risk (lower is better); NaN with fewer
            than two such thresholds.
    """

    tau: numpy.ndarray
    coverage: numpy.ndarray
    risk: numpy.ndarray
    aurc: float

    def encode(self) -> dict[str, Any]:
        """Converts the curve to plain lists and a float.

        Returns:
            The grid, coverage and risk as lists and the area under the
            risk-coverage curve. NaN values are kept as NaN, not as None.
        """
        return {
            "tau": self.tau.tolist(),
            "coverage": self.coverage.tolist(),
            "risk": self.risk.tolist(),
            "aurc": self.aurc,
        }

    @classmethod
    def sweep(
        cls,
        score: Any,
        loss: Any,
        weights: Any = None,
        points: int = DEFAULT_GRID,
    ) -> Self:
        """Risk-coverage curve on a fixed grid, optionally weighted.

        Inputs are validated as in `Calibration.temper`, which raises
        `ValueError` for invalid ones; an empty set also raises `ValueError`.

        Args:
            score: The score of each case, in [0, 1].
            loss: The non-negative loss of each case.
            weights: Optional positive weights, one per case.
            points: Number of thresholds on the grid, from 1 down to 0.

        Returns:
            The weighted coverage and risk at each threshold and the area
            under the curve; risk is NaN where nothing is answered.
        """
        calibration = Calibration.temper(score, loss, weights)
        g = calibration.score
        losses = calibration.losses
        if g.size == 0:
            raise scmle.contracts.errors.InputError("calibration set is empty")
        grid = numpy.linspace(1.0, 0.0, points)
        weight = (
            numpy.ones_like(g)
            if calibration.weights is None
            else calibration.weights
        )
        coverage = numpy.empty(points)
        risk = numpy.empty(points)
        total = float(weight.sum())
        for index, tau in enumerate(grid):
            answered = g >= tau
            mass = float(weight[answered].sum())
            coverage[index] = mass / total
            risk[index] = (
                float((weight[answered] * losses[answered]).sum() / mass)
                if mass > 0
                else math.nan
            )
        valid = ~numpy.isnan(risk)
        area = (
            float(numpy.trapezoid(risk[valid], coverage[valid]))
            if valid.sum() > 1
            else math.nan
        )
        return cls(tau=grid, coverage=coverage, risk=risk, aurc=area)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Comparison:
    """Comparison of the threshold with Chow's rule.

    Attributes:
        cut: Chow's cut on ``1 - max_y p(y|x)``, equal to ``c_h / c_e``.
        disagreement: Share of cases on which the two rules decide
            differently (escalate under one, answer under the other).
        consistent: Whether `disagreement` is at most `tolerance`.
    """

    cut: float
    disagreement: float
    consistent: bool

    @classmethod
    def adjudicate(
        cls,
        confidence: Any,
        score: Any,
        tau: float,
        review_cost: float,
        error_cost: float,
        tolerance: float = 0.1,
    ) -> Self:
        """Cross-checks ``tau`` against Chow's rule.

        Chow (1957, read; eqs. 22-27) rejects when the largest posterior is
        below ``beta = (w_m - w_r) / (w_m - w_c)``, where ``w_c``, ``w_r``
        and ``w_m`` are the costs of a correct answer, a reject and a
        misread, the same for every class. With ``w_c = 0``, ``w_r = c_h``
        and ``w_m = c_e`` this is abstaining when ``1 - max_y p(y|x) > c_h /
        c_e``. Chow assumes ``c_h < c_e`` and posteriors that are known. With
        estimated posteriors the rule need not be optimal (El-Yaniv and
        Wiener, JMLR 11, Section 10; Fumera et al. 2000). Chow (1970) was not
        retrieved.

        With calibrated probabilities, abstain when ``1 - max_y p(y|x) > c_h
        / c_e``. A large disagreement with the score rule means the
        calibration or the declared costs are off, and is reported.

        Args:
            confidence: ``max_y p(y|x)`` of each case.
            score: Score ``g`` of each case.
            tau: The selected threshold.
            review_cost: Cost of a human review, `c_h`.
            error_cost: Cost of an error, `c_e`.
            tolerance: Disagreement tolerated before it is called
                inconsistent.

        Returns:
            The cut implied by the costs, the share of cases on which Chow's
            rule and the score rule disagree, and whether that share is
            within the tolerance.

        Raises:
            ValueError: If a cost is not positive or `confidence` and `score`
                are not aligned.
        """
        if review_cost <= 0 or error_cost <= 0:
            raise scmle.contracts.errors.InputError("costs must be positive")
        p = numpy.asarray(confidence, dtype=float)
        g = numpy.asarray(score, dtype=float)
        if p.shape != g.shape:
            raise scmle.contracts.errors.InputError(
                "confidence and score must be aligned"
            )
        cut = review_cost / error_cost
        by_chow = (1.0 - p) > cut
        merit = g < tau
        share = float(numpy.mean(by_chow != merit))
        return cls(cut=cut, disagreement=share, consistent=share <= tolerance)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Routing:
    """Where each case of a batch goes.

    Attributes:
        status: Per case, `answered`, `escalated` or `safe_default`.
        backlog: Number of cases that exceeded the human capacity and got the
            safe default.
    """

    status: numpy.ndarray
    backlog: int

    @property
    def answered(self) -> numpy.ndarray:
        """Cases the model answers."""
        answered: numpy.ndarray = self.status == ANSWERED
        return answered

    @property
    def coverage(self) -> float:
        """Share of the batch the model answers."""
        return float(self.answered.mean()) if self.status.size else 0.0

    @staticmethod
    def ambiguity(sizes: Any, novel: Any = None) -> numpy.ndarray:
        """Scores ``g`` from conformal set sizes and a novelty flag.

        Args:
            sizes: Size of each case's prediction set; a value below 1 (such
                as 0), NaN or infinity (an unbounded regression margin) means
                "no usable set".
            novel: Optional boolean per case, True for out-of-support cases.

        Returns:
            ``1 / size`` in ``(0, 1]``, or 0 for a case with no usable set or
            a novel case.

        Raises:
            ValueError: If `novel` does not have the shape of `sizes`.
        """
        values = numpy.asarray(sizes, dtype=float)
        usable = numpy.isfinite(values) & (values >= 1.0)
        score = numpy.where(usable, 1.0 / numpy.where(usable, values, 1.0), 0.0)
        if novel is not None:
            flags = numpy.asarray(novel, dtype=bool)
            if flags.shape != score.shape:
                raise scmle.contracts.errors.InputError(
                    "novel must be aligned with set_sizes"
                )
            score = numpy.where(flags, 0.0, score)
        return score

    @classmethod
    def route(
        cls,
        score: Any,
        tau: float,
        c_max: float,
        halted: bool = False,
        blocked: Any = None,
    ) -> Self:
        """Routes a batch: answer, escalate to a human, or safe default.

        Args:
            score: Score ``g`` of each case.
            tau: Threshold; cases below it are escalated.
            c_max: Largest share of the batch the humans can take.
            halted: When True no case is answered (coverage 0); every case
                counts as an escalation and is subject to the capacity limit.
            blocked: Optional boolean per case that must not be answered by
                the model (for example out-of-support cases with a
                high-impact action); they are escalated like low-score cases.

        Returns:
            The routing. Of the escalations, the ``floor(c_max * n)`` with
            the lowest scores (ties by position) go to the humans and the
            rest get the safe default; `tau` is never changed.

        Raises:
            ValueError: If `c_max` is outside [0, 1].
        """
        g = numpy.asarray(score, dtype=float)
        if not 0.0 <= c_max <= 1.0:
            raise scmle.contracts.errors.InputError(
                "c_max must be within [0, 1]"
            )
        keep = numpy.zeros(g.shape, dtype=bool) if halted else g >= tau
        if blocked is not None:
            keep &= ~numpy.asarray(blocked, dtype=bool)
        status = numpy.where(keep, ANSWERED, ESCALATED).astype(object)
        room = math.floor(c_max * g.size + 1e-9)
        escalated = numpy.flatnonzero(~keep)
        if escalated.size > room:
            order = escalated[numpy.argsort(g[escalated], kind="stable")]
            overflow = order[room:]
            status[overflow] = SAFE_DEFAULT
            logger.debug(
                "%d escalations exceed capacity and get the safe default",
                overflow.size,
            )
            return cls(status=status.astype(str), backlog=int(overflow.size))
        return cls(status=status.astype(str), backlog=0)
