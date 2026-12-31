"""C17: the optimal-transport projection test of equal opportunity.

Si, Murthy, Blanchet and Nguyen ([52]) test whether a classifier meets
equal opportunity by the transport cost of projecting the empirical
distribution onto the set of distributions under which it does. AIF360
has no such test (its `ot_distance`, which C16 reads, compares score
distributions, not a projection onto a fairness constraint), so the
projection, its linear programme and its null calibration are scmle's
(decision L3). The equal opportunity difference the projection closes is
AIF360's (`ClassificationMetric.equal_opportunity_difference`), read on
the observed positives and on every bootstrap resample.
"""

import dataclasses
import logging
from typing import ClassVar
from typing import Self

import numpy
from scipy import optimize
from scipy import spatial

from scmle.contracts import errors
from scmle.evaluation import diagnostics
from scmle.evaluation.fairness import audit
from scmle.evaluation.fairness import dataset
from scmle.evaluation.fairness import individual
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Cells:
    """The positives of one comparison: features, group and decision.

    The equal opportunity difference is AIF360's
    (`ClassificationMetric.equal_opportunity_difference` through the
    dataset bridge), on the observed positives and on every resample.
    AIF360 gap: AIF360 holds no transport projection, so the moves and the
    linear programme over them (`moves`, `project`) are scmle's.

    Attributes:
        matrix: Standardized non-sensitive features of the positives.
        bridge: The AIF360 datasets of the positives, in `matrix` order.
        attribute: The sensitive attribute compared.
        rows: Evaluation rows the empirical distribution is over.
    """

    matrix: numpy.ndarray
    bridge: dataset.Bridge
    attribute: dataset.Attribute
    rows: int

    @property
    def inside(self) -> numpy.ndarray:
        """Whether each positive is in the unprivileged group.

        Returns:
            One flag per positive.
        """
        truth = self.bridge.truth
        column = truth.protected_attribute_names.index(self.attribute.name)
        return (
            truth.protected_attributes[:, column] != self.attribute.privileged
        )

    @property
    def decided(self) -> numpy.ndarray:
        """Whether each positive is predicted favourable.

        Returns:
            One flag per positive.
        """
        return self.bridge.predicted.labels.ravel() == 1.0

    def gap(self) -> float | None:
        """AIF360's equal opportunity difference, unprivileged minus privileged.

        Returns:
            The true positive rate gap, None when a group has no positive.
        """
        metric = self.bridge.metric(self.attribute)
        counts = [
            metric.num_positives(privileged=side) for side in (True, False)
        ]
        if min(counts) == 0:
            return None
        # The bridge holds positives only, so the negative-based rates
        # AIF360 computes beside the true positive rate divide 0 by 0.
        with numpy.errstate(invalid="ignore", divide="ignore"):
            return float(metric.equal_opportunity_difference())

    def moves(self, shift: float) -> tuple[numpy.ndarray, numpy.ndarray]:
        """The cheapest move of each point that lowers the gap by `shift`.

        A point can only move within its own group and label (the cost of
        changing either is infinite in [52]); moving it onto the nearest
        point of its cell with the other decision flips its decision.
        To lower the gap (unprivileged minus privileged rate), unprivileged
        favourable points move to unfavourable ones and privileged
        unfavourable points to favourable ones; the other way round to
        raise it.

        Args:
            shift: The signed amount the gap must fall by.

        Returns:
            The movable points and their squared distance to the nearest
            point with the other decision; empty when no point can move.
        """
        inside, decided = self.inside, self.decided
        movers, costs = [], []
        for group in (True, False):
            cell = numpy.flatnonzero(inside == group)
            # The higher group's favourable points move down, the lower
            # group's unfavourable points move up.
            source = (shift > 0) == group
            start = cell[decided[cell] == source]
            end = cell[decided[cell] != source]
            if not len(start) or not len(end):
                continue
            tree = spatial.cKDTree(self.matrix[end])
            distance = tree.query(self.matrix[start])[0]
            movers.append(start)
            costs.append(numpy.asarray(distance, dtype=float) ** 2)
        if not movers:
            return numpy.array([], dtype=int), numpy.array([], dtype=float)
        return numpy.concatenate(movers), numpy.concatenate(costs)

    def project(self, centre: float = 0.0) -> float | None:
        """The projection cost of moving the gap to `centre`.

        The linear programme: minimise sum_i c_i m_i over 0 <= m_i <= 1/n
        subject to sum_i m_i / P_g(i) = |gap - centre|, where m_i is the
        mass point i moves onto its nearest point with the other decision,
        c_i the squared distance, and P_g the mass of its cell (positives
        of its group over all rows), so each unit of moved mass changes
        its group's rate by 1 / P_g. At `centre` 0 it is the projection
        onto equal opportunity.

        Args:
            centre: The gap to move to.

        Returns:
            n times the minimal cost (the scaled statistic of [52]); None
            when a group has no positive or no feasible move reaches it.
        """
        gap = self.gap()
        if gap is None:
            return None
        shift = gap - centre
        if shift == 0.0:
            return 0.0
        movers, costs = self.moves(shift)
        if not len(movers):
            return None
        inside = self.inside
        share = numpy.where(inside[movers], inside.sum(), (~inside).sum())
        share = share.astype(float)
        found = optimize.linprog(
            costs,
            A_eq=(self.rows / share)[numpy.newaxis, :],
            b_eq=[abs(shift)],
            bounds=[(0.0, 1.0 / self.rows)] * len(movers),
            method="highs",
        )
        if not found.success:
            return None
        return float(self.rows * found.fun)

    def subset(self, positions: numpy.ndarray, rows: int) -> Self:
        """The cells restricted to some positives.

        Args:
            positions: Positions among the positives (repeats allowed).
            rows: Evaluation rows of the resample.

        Returns:
            The cells over those positives.
        """
        return dataclasses.replace(
            self,
            matrix=self.matrix[positions],
            bridge=self.bridge.subset(positions),
            rows=rows,
        )


class Projection(audit.Audit):
    """C17: transport projection test of equal opportunity ([52]).

    AIF360 gap: AIF360 has no projection test, so the linear programme
    (`Cells.project`, scipy `linprog`) and its null are scmle's; the gap it
    closes is AIF360's equal opportunity difference (`Cells.gap`).

    Catalogue C17 [52]: for each sensitive attribute, the positives of the
    evaluation rows are placed in the standardized non-sensitive feature
    space (`individual.Space`). The statistic is n times the least
    squared-distance transport cost that closes the true positive rate gap
    by moving points within their group and label (`Cells.project`). It is
    calibrated by a centred bootstrap: each draw resamples the rows and
    takes the cost of moving the draw's gap back to the observed gap, the
    bootstrap analogue of moving the observed gap to zero under the null.
    (Drawing from the projected distribution instead empties the cheap
    moves near the decision boundary, so its null costs run high and the
    test loses its power.) The p-value is (1 + draws at or above the
    observed statistic) / (1 + draws), carried as the exact
    Clopper-Pearson interval of that share; a draw whose projection is
    infeasible counts as at or above it (conservative). With several
    attributes the smallest p-value decides, at `alpha` over their number
    (Bonferroni). Threshold: `alpha` (floor on the p-value interval), with
    the C19 size on the positives of each group.

    Attributes:
        draws: Null draws, `probe.RESAMPLES` (400): each Clopper-Pearson
            tail of the p-value at 0.05 is then about 0.02 wide.
    """

    name = "fairness_projection"
    ids = ("C17",)
    citations = ("[52]",)
    cost = verdict.Cost.OPTIN
    tasks = diagnostics.BINARY_ONLY
    draws: ClassVar[int] = probe.RESAMPLES

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Projects each attribute's positives and calibrates the cost.

        Args:
            inputs: The fitted binary classifier and evaluation data.

        Returns:
            The verdict; unassessable without a usable sensitive column, a
            feature beside it, or a feasible projection; truncated when the
            deadline cuts the null draws.
        """
        try:
            space = individual.Space.read(inputs.features, inputs.sensitive)
            panel = self.tabulate(inputs)
        except errors.InputError as error:
            # handled: an unassessable verdict that carries the reason
            return self.refuse(str(error))
        bridge = panel.bridges[0]
        truth = bridge.truth.labels.ravel() == bridge.truth.favorable_label
        positives = numpy.flatnonzero(truth)
        rng = numpy.random.default_rng(inputs.seed)
        smallest = self.draws
        detail: dict[str, float | int | str] = {}
        for number, item in enumerate(panel.attributes, start=1):
            cells = Cells(
                matrix=space.matrix[positives],
                bridge=bridge.subset(positives),
                attribute=item,
                rows=len(truth),
            )
            observed = cells.project()
            if observed is None:
                return self.refuse(
                    "the projection is infeasible: a group has no positive "
                    "or no positive with the other decision"
                )
            reached, done = self.calibrate(inputs, cells, observed, rng)
            if done < self.draws:
                return self.truncate(
                    done=done, planned=self.draws, statistic=observed
                )
            smallest = min(smallest, reached)
            detail[f"statistic{number}"] = observed
            detail[f"gap{number}"] = float(cells.gap() or 0.0)
        tests = len(panel.attributes)
        # The observed statistic counts as one draw of its own null, so
        # the p-value is (1 + reached) / (1 + draws) and never 0.
        exact = probe.Interval.exact(smallest + 1, self.draws + 1)
        interval = probe.Interval(
            estimate=min(1.0, tests * float(exact.estimate or 0.0)),
            low=min(1.0, tests * float(exact.low or 0.0)),
            high=min(1.0, tests * float(exact.high or 0.0)),
        )
        detail.update({"reached": smallest, "attributes": tests})
        sizes = self.rule().check(self.counts(panel))
        threshold = verdict.Floor(name="alpha", value=self.alpha)
        return self.settle(interval, threshold, sizes, detail)

    def calibrate(
        self,
        inputs: diagnostics.Input,
        cells: Cells,
        observed: float,
        rng: numpy.random.Generator,
    ) -> tuple[int, int]:
        """Counts centred draws whose statistic reaches the observed one.

        Args:
            inputs: The evaluation data, with its deadline.
            cells: The positives of one attribute.
            observed: The observed statistic.
            rng: The seeded source of the draws.

        Returns:
            The count, and the draws made before the deadline.
        """
        centre = float(cells.gap() or 0.0)
        reached = 0
        for done in range(self.draws):
            if inputs.expired():
                return reached, done
            # A draw resamples all rows: the positives among them carry
            # the statistic, the negatives only fix the scale n.
            positives = len(cells.matrix)
            count = rng.binomial(cells.rows, positives / cells.rows)
            picked = rng.integers(0, positives, size=count)
            null = cells.subset(picked, cells.rows).project(centre)
            reached += null is None or null >= observed
        return reached, self.draws

    def counts(
        self, panel: dataset.Panel
    ) -> list[tuple[float, float, float, float]]:
        """True positives and positives by group, for the C19 rule.

        Args:
            panel: The panel on all rows.

        Returns:
            One comparison per attribute.
        """
        bridge = panel.bridges[0]
        found = []
        for item in panel.attributes:
            metric = bridge.metric(item)
            found.append(
                (
                    metric.num_true_positives(privileged=False),
                    metric.num_positives(privileged=False),
                    metric.num_true_positives(privileged=True),
                    metric.num_positives(privileged=True),
                )
            )
        return found
