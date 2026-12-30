"""D17: how often random noise of the attack's size changes a decision.

The random part of D17 (plan/research/ml_testing.md section 2.4) runs
in-house, without ART, in every project: each target row is moved to
random corners of the L-infinity ball of radius `epsilon` (a tenth of a
standard deviation in every mutable feature), projected onto the feasible
set, and the share of moves that change the decision is the row's flip
rate. Goodfellow et al. [84] show why this is the baseline for an attack:
a near-linear model in many dimensions resists random noise yet yields to
the worst-case direction of the same norm, so an attack's success means
something only beyond this rate (`evasion.Excess`).
"""

import functools
import logging
from typing import ClassVar

import numpy

from scmle.evaluation import diagnostics
from scmle.evaluation.adversarial import constraints
from scmle.evaluation.adversarial import decisions
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict

logger = logging.getLogger(__name__)


class Noise(probe.Probe):
    """D17 random part: the decision flip rate under random noise [84].

    The statistic is the mean flip rate over the target rows (correctly
    classified rows for classification, every complete row for a
    thresholded decision), with a bootstrap interval over evaluation rows
    (whole groups when the data has entities). It fails when the interval's
    lower bound exceeds `fragile`.

    Attributes:
        epsilon: L-infinity radius in standard deviations, 0.1. Derivation:
            section 2.4 sets the default budget to the declared
            measurement-noise standard deviation, otherwise 0.1 SD.
        fragile: Ceiling on the mean flip rate, 0.10. Derivation: the
            existing corruption-robustness bar (`robustness.FRAGILE_DROP`,
            section 3.2 `fragile`): perturbations the size of measurement
            noise that change more than one decision in ten make the
            model fragile; kept as a variable.
        draws: Random corners per row, 20. Derivation: a row's flip rate
            then moves in steps of 0.05, half the `fragile` bar, and the
            mean over 100 or more rows has Monte Carlo SD at most
            sqrt(0.25 / 2000) = 0.011.
        sample: The most target rows, 400. Derivation: at 400 rows a flip
            rate near `fragile` has binomial SD sqrt(0.1 * 0.9 / 400) =
            0.015, small beside the 0.10 bar, at 8000 predictions.
        chunk: Rows per unit of work between deadline checks, 50.
    """

    name = "evasion_noise"
    ids = ("D17",)
    axis = verdict.Axis.EVASION
    cost = verdict.Cost.CHEAP
    citations = ("[84]",)
    tasks = decisions.DECIDED
    family = "evasion"
    passes = 21.0
    units = 8
    epsilon: ClassVar[float] = 0.1
    fragile: ClassVar[float] = 0.10
    draws: ClassVar[int] = 20
    sample: ClassVar[int] = 400
    chunk: ClassVar[int] = 50

    def flips(
        self,
        decision: decisions.Decision,
        rules: constraints.Constraints,
        matrix: numpy.ndarray,
        clean: numpy.ndarray,
        rng: numpy.random.Generator,
        epsilon: float,
    ) -> numpy.ndarray:
        """The share of random feasible moves that change each row's decision.

        Args:
            decision: The decision perturbed.
            rules: The feasibility filter.
            matrix: The rows, in scaled units.
            clean: Their unperturbed decided class.
            rng: The source of randomness.
            epsilon: The L-infinity radius of the moves (an attack's own
                budget when the rate is its baseline).

        Returns:
            One flip rate per row, in steps of 1 / `draws`. A move counts
            only while its repaired row stays within `epsilon`, the rule
            an attack's success is held to (`decisions.Strikes.successes`):
            rounding an integral column can carry a move past the budget.
        """
        rows = len(matrix)
        stacked = numpy.repeat(matrix, self.draws, axis=0)
        moved = stacked + epsilon * rules.directions(len(stacked), rng)
        repaired = rules.repair(stacked, moved)
        labels = decision.labels(repaired)
        inside = numpy.abs(repaired - stacked).max(axis=1) <= (
            decisions.Strikes.within(epsilon)
        )
        changed = (labels != numpy.repeat(clean, self.draws)) & inside
        return changed.reshape(rows, self.draws).mean(axis=1)

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Measures the random-noise flip rate and holds it to `fragile`.

        Args:
            inputs: The fitted candidate and evaluation data.

        Returns:
            Pass, fail, truncated (with the partial rate) or unassessable
            (no decision, no mutable column, or no target row).
        """
        decision = decisions.Decision.build(inputs)
        if reason := decision.problem():
            return self.refuse(reason)
        rules = constraints.Constraints.infer(decision.space, inputs)
        if all(rules.fixed):
            return self.refuse("no mutable numeric column to perturb")
        rng = numpy.random.default_rng(inputs.seed)
        targets = decisions.Targets.pick(inputs, decision, self.sample, rng)
        if not len(targets):
            return self.refuse("no complete, correctly decided row to perturb")
        detail = {
            "decision": decision.meaning,
            "epsilon": self.epsilon,
            "draws": self.draws,
            "rows": len(targets),
            "mutable": int(rules.mask().sum()),
        }
        rates: list[numpy.ndarray] = []
        for start in range(0, len(targets), self.chunk):
            if inputs.expired():
                partial = numpy.concatenate(rates) if rates else None
                return self.truncate(
                    done=start,
                    planned=len(targets),
                    statistic=None
                    if partial is None
                    else float(partial.mean()),
                    threshold=self.bar(),
                    detail=detail,
                )
            block = slice(start, start + self.chunk)
            rates.append(
                self.flips(
                    decision,
                    rules,
                    targets.matrix[block],
                    targets.clean[block],
                    rng,
                    self.epsilon,
                )
            )
        values = numpy.concatenate(rates)
        statistic = functools.partial(targets.average, values)
        interval = probe.Interval.resample(inputs, statistic)
        logger.debug(
            "noise flip rate %.3f on %d rows", values.mean(), len(values)
        )
        return self.decide(interval, self.bar(), detail)

    def bar(self) -> verdict.Ceiling:
        """The named threshold.

        Returns:
            The `fragile` ceiling.
        """
        return verdict.Ceiling(name="fragile", value=self.fragile)
