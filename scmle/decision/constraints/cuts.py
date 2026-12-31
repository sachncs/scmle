"""Group thresholds that meet a fairness constraint on development data.

`Thresholds.equalize` fits one cut per group so that the criterion's rate
matches across groups and the development gap stays within the bound;
`Thresholds.frontier` sweeps the bound and `Toll` prices the constraint in net
benefit.
"""

from collections.abc import Sequence
import dataclasses
import logging
from typing import Any
from typing import Self

import numpy
from numpy.typing import ArrayLike
from numpy.typing import NDArray

from scmle.assurance.charter import decision
from scmle.assurance.framing import costs
from scmle.contracts import errors
from scmle.decision import netbenefit
from scmle.decision.constraints import rates
from scmle.runtime import randomness

logger = logging.getLogger(__name__)

GRID = 99


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Thresholds:
    """Group-specific cuts chosen on development data.

    AIF360 gap: AIF360's post-processors (equalized odds, calibrated
    equalized odds, reject option) do not maximise net benefit at a
    decision threshold within a charter's declared gap bound, so this
    search is scmle's; the gaps it is held to are AIF360's counts
    (`rates.Cohort.tabulate`).

    Attributes:
        cuts: Cut on the score for each group label.
        target: The common rate the cuts were matched to.
        benefit: Development net benefit of the rule at `t`.
        gap: Largest development gap in the criterion.
        constrained: False when the unconstrained common cut already met the
            development bound.
    """

    cuts: dict[str, float]
    target: float | None
    benefit: float
    gap: float
    constrained: bool

    def act(
        self, scores: ArrayLike, groups: ArrayLike
    ) -> NDArray[numpy.float64]:
        """Applies each group's cut.

        Args:
            scores: Score per row.
            groups: Group label per row; each must be a key of `cuts` once
                converted to text.

        Returns:
            1.0 where the score reaches its group's cut, otherwise 0.0.
        """
        s = numpy.asarray(scores, dtype=float)
        g = numpy.asarray(groups)
        cut = numpy.array([self.cuts[str(x)] for x in g])
        return (s >= cut).astype(float)

    @classmethod
    def sweep(
        cls,
        rows: tuple[
            NDArray[numpy.float64], NDArray[numpy.float64], NDArray[Any]
        ],
        names: list[str],
        criterion: str,
        t: float,
        bound: float,
    ) -> Self | None:
        """The best group cuts over a grid of `GRID` common target rates.

        Args:
            rows: Development scores, outcomes and group labels.
            names: The groups, as text.
            criterion: The fairness criterion.
            t: The Bayes threshold, also the weight point of the net benefit.
            bound: The largest development gap allowed.

        Returns:
            The cuts with the best development net benefit among the target
            rates whose development gap meets `bound`, or None when none does.
        """
        s, outcomes, labels = rows
        kind = rates.Criterion.named(criterion)
        best: Self | None = None
        for rate in numpy.linspace(0.01, 0.99, GRID):
            cuts = kind.align(s, outcomes, labels, names, rate)
            if cuts is None:
                continue
            acts = cls(
                cuts=cuts, target=rate, benefit=0.0, gap=0.0, constrained=True
            ).act(s, labels)
            achieved = rates.Cohort(
                outcomes=outcomes, actions=acts, groups=labels
            ).contrast(criterion)
            if achieved > bound:
                continue
            value = costs.Outcomes(outcomes).benefit(acts, t)
            if best is None or value > best.benefit:
                best = cls(
                    cuts=cuts,
                    target=float(rate),
                    benefit=value,
                    gap=achieved,
                    constrained=True,
                )
        return best

    @classmethod
    def equalize(
        cls,
        scores: ArrayLike,
        y: ArrayLike,
        groups: ArrayLike,
        constraint: decision.Constraint,
        t: float,
        *,
        margin: float = 0.5,
    ) -> Self:
        """Fits group cuts that maximise net benefit within `margin * max_gap`.

        The development bound is `margin * constraint.max_gap`. The common cut
        at the Bayes threshold `t` is used when its development gap already
        meets the bound. Otherwise a common target rate (selection rate, or
        true-positive rate for `equal_opportunity` and `equalized_odds`) is
        swept over a grid of 99 values from 0.01 to 0.99 and each group takes
        the score quantile that gives it that rate; the best net benefit
        among the sweep points whose development gap (over all rates of the
        criterion) meets the bound wins. Predictive parity and unreachable
        bounds raise.

        Args:
            scores: Development scores.
            y: Development outcomes, 0 or 1.
            groups: Group label per row.
            constraint: The declared criterion and gap bound.
            t: The Bayes threshold, also the weight point of the net benefit.
            margin: Fraction of `max_gap` that the development gap may use.

        Returns:
            The group cuts, keyed by the group label as text. When the common
            cut at `t` already meets the bound, every group gets `t`,
            `target` is None and `constrained` is False.

        Raises:
            InfeasibleError: If no sweep point meets the bound.
            ValueError: If the criterion is predictive parity, which group
                thresholds cannot move. Invalid inputs are also rejected with
                a `ValueError` by `rates.Cohort.prepare`.
        """
        s = numpy.asarray(scores, dtype=float)
        prepared = rates.Cohort.prepare(y, numpy.zeros_like(s), groups)
        outcomes, labels = prepared.outcomes, prepared.groups
        if not rates.Criterion.named(constraint.criterion).adjustable:
            raise errors.InputError(
                "group thresholds cannot target predictive parity"
            )
        bound = margin * constraint.gap
        common = (s >= t).astype(float)
        names = sorted(str(g) for g in numpy.unique(labels))
        gap = rates.Cohort(
            outcomes=outcomes, actions=common, groups=labels
        ).contrast(constraint.criterion)
        if gap <= bound:
            return cls(
                cuts=dict.fromkeys(names, t),
                target=None,
                benefit=costs.Outcomes(outcomes).benefit(common, t),
                gap=gap,
                constrained=False,
            )
        best = cls.sweep(
            (s, outcomes, labels), names, constraint.criterion, t, bound
        )
        if best is None:
            logger.debug("refused: no group thresholds meet the bound")
            raise rates.InfeasibleError(
                "no group thresholds meet the development bound "
                f"{bound:.4f} for {constraint.criterion}"
            )
        logger.info("group thresholds fitted for %s", constraint.criterion)
        return best

    @classmethod
    def frontier(
        cls,
        scores: ArrayLike,
        y: ArrayLike,
        groups: ArrayLike,
        constraint: decision.Constraint,
        t: float,
        gaps: Sequence[float],
    ) -> list[dict[str, Any]]:
        """Fits group thresholds along a sweep of `max_gap` bounds.

        Args:
            scores: Development scores.
            y: Development outcomes, 0 or 1.
            groups: Group label per row.
            constraint: The declared criterion; its `max_gap` is replaced by
                each value of `gaps`.
            t: The Bayes threshold.
            gaps: The gap bounds to sweep.

        Returns:
            One record per bound, in the order of `gaps`, with `max_gap` and
            `feasible`; a feasible point also carries its development
            `net_benefit` and `development_gap`. The default `margin` of
            `equalize` is used. Errors other than infeasibility, including
            the refusal of predictive parity, propagate from `equalize`.
        """
        rows = []
        for gap in gaps:
            trial = dataclasses.replace(constraint, gap=gap)
            try:
                fitted = cls.equalize(scores, y, groups, trial, t)
            except rates.InfeasibleError:
                # handled: recorded as infeasible row
                rows.append({"max_gap": gap, "feasible": False})
                continue
            rows.append(
                {
                    "max_gap": gap,
                    "feasible": True,
                    "net_benefit": fitted.benefit,
                    "development_gap": fitted.gap,
                }
            )
        return rows


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Toll:
    """The net benefit a fairness constraint gives up at one threshold.

    Attributes:
        threshold: Threshold probability `t` of the net benefit.
    """

    threshold: float

    @staticmethod
    def price(
        means: NDArray[numpy.float64], odds: float
    ) -> NDArray[numpy.float64]:
        """Net benefit of the free rule minus that of the constrained rule.

        Args:
            means: Row means of the four statistics (free and constrained
                true and false positives) on the last axis.
            odds: The odds `t / (1 - t)` weighting false positives.

        Returns:
            The difference, one value per leading index.
        """
        return (means[..., 0] - odds * means[..., 1]) - (
            means[..., 2] - odds * means[..., 3]
        )

    def measure(
        self,
        y: ArrayLike,
        unconstrained: ArrayLike,
        constrained: ArrayLike,
        *,
        clusters: ArrayLike | None = None,
        replicates: int = 500,
        seed: int = 0,
    ) -> dict[str, float]:
        """Computes `NB(unconstrained) - NB(constrained)` with a 95% interval.

        Args:
            y: Outcomes, 0 or 1.
            unconstrained: Actions of the rule without the constraint.
            constrained: Actions of the constrained rule.
            clusters: Cluster label per row, or None for independent rows.
            replicates: Number of bootstrap replicates.
            seed: Seed of the bootstrap stream.

        Returns:
            The `price` (net benefit given up, per row) and the `lower` and
            `upper` ends of its 95% percentile bootstrap interval (resampling
            clusters when `clusters` is given, otherwise rows). Invalid inputs
            are refused with a `ValueError` by `costs.Outcomes.pair`,
            `costs.Outcomes.odds` and `netbenefit.Clusters.factorize`.
        """
        outcomes, free = costs.Outcomes(y).pair(unconstrained)
        bound = costs.Outcomes(y).pair(constrained)[1]
        odds = costs.Outcomes.odds(self.threshold)
        matrix = numpy.column_stack(
            [
                free * outcomes,
                free * (1 - outcomes),
                bound * outcomes,
                bound * (1 - outcomes),
            ]
        )
        rng = randomness.Stream(
            seed=seed, component="decision.constraints.price", index=0
        ).spawn()
        boot = self.price(
            netbenefit.Clusters.factorize(clusters).redraw(
                matrix, replicates, rng
            ),
            odds,
        )
        return {
            "price": float(self.price(matrix.mean(axis=0), odds)),
            "lower": float(numpy.quantile(boot, 0.025)),
            "upper": float(numpy.quantile(boot, 0.975)),
        }
