"""Rollout design: sample size, expected sample number, assignment, SRM.

Written before any traffic. The fixed-horizon size comes from
the closed forms in `scmle.assurance.charter.feasibility`; the expected sample
number of the anytime-valid design is simulated with the engine in
`scmle.decision.anytime`, and the ratio between the two is reported rather
than hidden. Assignment is a salted hash of the unit id, so it is
reproducible from the log. The sample-ratio check has two forms: the exact
two-sided binomial test at a fixed count, and an anytime-valid Bayes factor
(a likelihood ratio martingale against a uniform prior on the allocation)
that may be read after every unit.

`Allocation` holds the recorded challenger probability: the assignment, the
sample-ratio checks and the (centred) pseudo-outcomes the anytime engine
tests. `Control` holds the control rate that sizes the design.
"""

import dataclasses
import hashlib
import logging
import math
from typing import Any

import numpy
from numpy.typing import ArrayLike
from numpy.typing import NDArray
from scipy import special
from scipy import stats

from scmle.assurance.charter import decision
from scmle.assurance.charter import feasibility
from scmle.contracts import errors
from scmle.contracts import qualification
from scmle.decision import anytime
from scmle.runtime import randomness

logger = logging.getLogger(__name__)

HASH_BYTES = 8


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Allocation:
    """A two-arm randomization at a recorded challenger probability.

    Attributes:
        probability: The recorded probability `q` of the challenger arm.
    """

    probability: float

    def assign(self, units: ArrayLike, salt: str) -> NDArray[numpy.float64]:
        """1 for the challenger, 0 for the champion, by a salted hash of the id.

        The hash is SHA-256 over ``salt|id``; its first eight bytes, read as an
        integer over ``2**64``, are compared with `probability`.

        Args:
            units: Identifiers of the units; flattened to one dimension.
            salt: Text mixed into the hash; must not be blank.

        Returns:
            One value per unit, in order: 1.0 for the challenger, 0.0 for the
            champion.

        Raises:
            ValueError: If `probability` is not strictly between 0 and 1 or is
                not a finite number, or if `salt` is blank.
        """
        q = qualification.Field(name="assignment_prob").finite(self.probability)
        if not 0.0 < q < 1.0:
            raise errors.InputError(
                "assignment_prob must be strictly between 0 and 1"
            )
        if not salt.strip():
            raise errors.InputError("salt must not be blank")
        out = []
        for unit in numpy.asarray(units).ravel():
            digest = hashlib.sha256(f"{salt}|{unit}".encode()).digest()
            value = int.from_bytes(digest[:HASH_BYTES], "big") / 2.0 ** (
                8 * HASH_BYTES
            )
            out.append(1.0 if value < q else 0.0)
        return numpy.array(out)

    def mismatch(self, challenger: int, total: int) -> float:
        """Exact two-sided binomial p-value of the assignment counts.

        Args:
            challenger: Number of units assigned to the challenger.
            total: Number of units assigned; at least 1.

        Returns:
            The p-value of the null that each unit went to the challenger with
            probability `probability`.

        Raises:
            ValueError: If `challenger` lies outside [0, `total`]. A `total`
                that is not an integer of at least 1 is rejected by
                `qualification.Field.count` with a `ValueError`.
        """
        qualification.Field(name="total").count(total, minimum=1)
        if not 0 <= challenger <= total:
            raise errors.InputError("challenger count must lie in [0, total]")
        return float(
            stats.binomtest(challenger, total, self.probability).pvalue
        )

    def weigh(
        self, challenger: ArrayLike, total: ArrayLike
    ) -> NDArray[numpy.float64]:
        """Log Bayes factor of a uniform-prior allocation against `probability`.

        The numerator is the likelihood of the observed assignments averaged
        over a uniform prior on the challenger probability; the denominator is
        their likelihood at `probability`. It is a likelihood-ratio martingale
        under correct assignment, so by Ville's inequality
        ``P(sup BF >= 1 / level) <= level`` however often it is read.

        Args:
            challenger: Count of units assigned to the challenger, scalar or
                array.
            total: Count of units assigned, same shape as `challenger`.

        Returns:
            The log Bayes factor, one value per element of the broadcast
            counts. A `probability` outside (0, 1) makes `math.log` raise a
            `ValueError`.
        """
        k = numpy.asarray(challenger, dtype=float)
        n = numpy.asarray(total, dtype=float)
        q = self.probability
        result: NDArray[numpy.float64] = (
            special.betaln(k + 1.0, n - k + 1.0)
            - k * math.log(q)
            - (n - k) * math.log1p(-q)
        )
        return result

    def srm(self, challenger: int, total: int, level: float) -> bool:
        """Anytime-valid sample-ratio check at the current counts.

        Args:
            challenger: Number of units assigned to the challenger.
            total: Number of units assigned.
            level: Level of the check, in (0, 1).

        Returns:
            True if the log Bayes factor has reached `-log(level)`, that is the
            assignment counts are inconsistent with `probability`.
        """
        value = self.weigh(challenger, total)
        return bool(value >= -math.log(level))

    def transform(
        self,
        arm: ArrayLike,
        outcome: ArrayLike,
        center: ArrayLike | None = None,
    ) -> NDArray[numpy.float64]:
        """Computes `z = a (y - c) / q - (1 - a) (y - c) / (1 - q)`.

        The mean of `z` is the mean difference between the arms.

        Args:
            arm: 1 for the challenger, 0 for the champion.
            outcome: The metric rescaled to `[0, 1]`.
            center: Per-unit centres in `[0, 1]` fixed before each outcome, or
                None for no centring.

        Returns:
            Pseudo-outcomes with the shape of `outcome` and the mean
            difference as their mean; without a centre they lie in
            `[-1 / (1 - q), 1 / q]`.

        Raises:
            ValueError: If `probability` is not strictly between 0 and 1,
                `arm` and `outcome` differ in shape or are not 1-d or 2-d,
                `arm` holds a value other than 0 and 1, `outcome` is not
                finite or lies outside `[0, 1]`, or `center` differs in shape
                from `outcome` or lies outside `[0, 1]` (a non-finite `center`
                is not checked).
        """
        q = qualification.Field(name="assignment_prob").finite(self.probability)
        if not 0.0 < q < 1.0:
            raise errors.InputError(
                "assignment_prob must be strictly between 0 and 1"
            )
        a = numpy.asarray(arm, dtype=float)
        y = numpy.asarray(outcome, dtype=float)
        if a.shape != y.shape or a.ndim not in (1, 2):
            raise errors.InputError(
                "arm and outcome must be arrays of equal shape (1-d or 2-d)"
            )
        if not numpy.isin(a, (0.0, 1.0)).all():
            raise errors.InputError("arm must hold only 0 and 1")
        if (y < 0).any() or (y > 1).any() or not numpy.isfinite(y).all():
            raise errors.InputError("outcome must lie in [0, 1]")
        c = (
            numpy.zeros_like(y)
            if center is None
            else numpy.asarray(center, dtype=float)
        )
        if c.shape != y.shape or (c < 0).any() or (c > 1).any():
            raise errors.InputError(
                "center must lie in [0, 1] and match the outcome"
            )
        shifted = y - c
        result: NDArray[numpy.float64] = a * shifted / q - (
            1.0 - a
        ) * shifted / (1.0 - q)
        return result

    @staticmethod
    def centers(
        outcome: ArrayLike,
        prior: float = 0.5,
        strength: float = 2.0,
        carry: tuple[float, int] = (0.0, 0),
    ) -> NDArray[numpy.float64]:
        """Computes centres from earlier outcomes only: a shrunken running mean.

        `c_i = (prior * strength + sum_{j < i} y_j) / (strength + (i - 1))`,
        along the last axis; `carry` is the `(sum, count)` of outcomes seen in
        earlier batches. Each centre is fixed before its own unit is
        observed, which is all the validity argument needs.

        Args:
            outcome: The metric rescaled to `[0, 1]`.
            prior: Value the centre shrinks toward.
            strength: Weight of `prior`, in pseudo-observations. It is not
                validated; zero with no carried outcomes gives NaN for the
                first centre.
            carry: The `(sum, count)` of outcomes seen in earlier batches.

        Returns:
            The centre for each outcome, same shape as `outcome`.
        """
        y = numpy.asarray(outcome, dtype=float)
        total, seen = carry
        before = numpy.cumsum(y, axis=-1) - y + total
        count = numpy.arange(y.shape[-1], dtype=float) + seen
        result: NDArray[numpy.float64] = (prior * strength + before) / (
            strength + count
        )
        return result

    def recentre(
        self,
        arm: ArrayLike,
        outcome: ArrayLike,
        null: float,
        *,
        kind: type[anytime.Stream] = anytime.Upper,
        sign: float = 1.0,
    ) -> NDArray[numpy.float64]:
        """Computes log e-process paths of the centred pseudo-outcomes.

        The result has shape `(T,)` or `(R, T)`, like `outcome`; the centre of
        each unit is `centers` of the outcomes before it.

        Args:
            arm: 1 for the challenger, 0 for the champion.
            outcome: The metric rescaled to `[0, 1]`.
            null: The null mean of the (signed) difference in rescaled units.
            kind: `anytime.Upper` or `anytime.Lower`, the side tested.
            sign: `-1` to test the negated difference (a lower-is-worse
                metric).

        Returns:
            The log e-value after each observation, with the shape of
            `outcome`.
        """
        y = numpy.asarray(outcome, dtype=float)
        z = sign * self.transform(arm, y, self.centers(y))
        return kind.deviations(self.probability, null).accumulate(z)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Control:
    """The control arm's rate of a binary outcome, which sizes a rollout.

    Attributes:
        rate: Control proportion, in (0, 1).
    """

    rate: float

    def size(
        self,
        delta: float,
        *,
        alpha: float,
        power: float,
        design_effect: float = 1.0,
    ) -> int:
        """Total units of a fixed-horizon two-arm test of a proportion.

        Uses the pooled-variance closed form per arm, doubled, and inflated by
        the design effect when the randomisation unit is a cluster.

        Args:
            delta: Difference in proportion to detect; `rate + delta` must
                lie in (0, 1) and differ from `rate`.
            alpha: Two-sided significance level, in (0, 1).
            power: Power of the test, in (0, 1).
            design_effect: Variance inflation from cluster randomisation; at
                least 1.

        Returns:
            The total number of units over both arms.

        Raises:
            ValueError: If `design_effect` is below 1. Invalid proportions,
                level or power are rejected by
                `feasibility.Design.proportions` with a `ValueError`.
        """
        if design_effect < 1.0:
            raise errors.InputError("design_effect must be at least 1")
        each = feasibility.Design(
            alpha=alpha, quota=1, power=power
        ).proportions(self.rate, self.rate + delta)
        return math.ceil(2 * each * design_effect)

    def simulate(
        self,
        plan: decision.Experiment,
        effect: float,
        runs: int,
        seed: int,
        level: float | None = None,
    ) -> dict[str, Any]:
        """Expected sample number of the primary e-process by simulation.

        Binary outcomes with control rate `rate` and a true mean difference
        `effect`; peeking after every unit up to `n_max`. A `runs` that is not
        an integer of at least 1 is rejected by `qualification.Field.count`
        with a `ValueError`.

        Args:
            plan: The rollout plan giving the assignment probability, metric
                range, smallest worthwhile improvement, level and `n_max`.
            effect: True difference in mean outcome between challenger and
                control.
            runs: Number of simulated experiments.
            seed: Seed of the random generator.
            level: Level of the e-process crossing; the rollout plan's
                promote level when None.

        Returns:
            The share of runs that crossed `1 / level`, the mean and median
            number of units at the crossing over the runs that crossed (None
            if none crossed), `n_max` and `runs`.
        """
        qualification.Field(name="runs").count(runs, minimum=1)
        chosen = float(plan.promotion) if level is None else level
        rng = randomness.Stream(
            seed=seed, component="decision.design.esn", index=0
        ).spawn()
        q = plan.assignment
        arm = (rng.random((runs, plan.limit)) < q).astype(float)
        y = (rng.random((runs, plan.limit)) < self.rate + effect * arm).astype(
            float
        )
        scaled = plan.delta / (plan.high - plan.low)
        paths = Allocation(probability=q).recentre(arm, y, scaled)
        hit = paths >= -math.log(chosen)
        crossed = hit.any(axis=1)
        when = numpy.where(crossed, hit.argmax(axis=1) + 1, plan.limit)
        logger.debug("simulated %d runs of the rollout design", runs)
        return {
            "crossed_share": float(crossed.mean()),
            "mean_units": float(when[crossed].mean())
            if crossed.any()
            else None,
            "median_units": (
                float(numpy.median(when[crossed])) if crossed.any() else None
            ),
            "n_max": plan.limit,
            "runs": runs,
        }
