"""Intersectional audits: cells of the crossed sensitive columns.

Every point value is an AIF360 metric (plan/responsible_ml_plan.md
decision L2), bootstrapped by `probe.Interval.resample` as in
`audit.Gap`. Here a comparison is an intersectional cell of every
sensitive column crossed, so a gap hidden by the marginal rates (a cell
disadvantaged on two attributes at once) is seen:

- `Differential` (C10): the smoothed empirical differential fairness.
- `Amplification` (C11): how much the model widens the label's epsilon.
- `Entropy` (C7, C8): the between-group Theil index of the benefit.
- `Simultaneous` (C18): every cell against the rest at once, with a
  max-type simultaneous bootstrap bound.
- `Adequacy` (C19): whether every group and cell meets the power rule.
"""

import logging
import math
from typing import ClassVar

import numpy

from scmle.contracts import errors
from scmle.evaluation import diagnostics
from scmle.evaluation.fairness import audit
from scmle.evaluation.fairness import dataset
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict

logger = logging.getLogger(__name__)


class Intersection(audit.Gap):
    """A gap read over the intersections of every sensitive column.

    An intermediate base: one comparison per class, whose AIF360 metric
    walks every intersectional cell itself; the C19 rule checks every cell
    against the rest, at size `alpha` over the number of cells.
    """

    def compared(
        self, panel: dataset.Panel
    ) -> list[tuple[dataset.Bridge, dataset.Attribute]]:
        """One comparison per class.

        Args:
            panel: The panel.

        Returns:
            Each bridge with the first attribute (the metric reads all).
        """
        return [(bridge, panel.attributes[0]) for bridge in panel.bridges]

    def counts(
        self, bridge: dataset.Bridge, attribute: dataset.Attribute
    ) -> list[tuple[float, float, float, float]]:
        """Selection counts of every cell against the other cells.

        Args:
            bridge: One binary task.
            attribute: Unused; every attribute is crossed.

        Returns:
            One comparison per cell.
        """
        del attribute
        cells = bridge.cells()
        found = []
        # Two cells give one comparison, not two mirrored ones.
        for cell in cells[: 1 if len(cells) == dataset.BINARY else len(cells)]:
            metric = bridge.versus(cell, cells)
            found.append(
                (
                    metric.num_pred_positives(privileged=False),
                    metric.num_instances(privileged=False),
                    metric.num_pred_positives(privileged=True),
                    metric.num_instances(privileged=True),
                )
            )
        return found


class Differential(Intersection):
    """C10: smoothed empirical differential fairness over intersections.

    Catalogue C10 [47]: the AIF360 smoothed EDF epsilon of the predicted
    labels (Dirichlet concentration `concentration`), over every cell of
    the crossed sensitive columns. Threshold: `epsilon` = log(1 /
    `impact`), 0.223 at the default 0.80 (ceiling), as the catalogue row
    states: the four-fifths rule on the ratio of every outcome's rate
    between any two cells. Epsilon-differential fairness [47] bounds the
    ratio of each outcome's probability, so AIF360's epsilon is the larger
    of the selection-rate and the rejection-rate log ratios, and the bar
    holds both: cells selected at 0.90 and 0.85 meet the rule on selection
    (ratio 0.94) but not on rejection (0.10 against 0.15, ratio 0.67), and
    fail. AIF360 returns only the larger of the two, so `parts` splits
    them in-house and the verdict reports both (`selection`, `rejection`),
    naming which outcome decided.

    Attributes:
        concentration: Dirichlet smoothing, 1.0 (AIF360's default; the
            catalogue asks the verdict to be stable over a sweep for cells
            of 50 rows or more).
    """

    name = "fairness_differential"
    ids = ("C10",)
    citations = ("[47]",)
    concentration: ClassVar[float] = 1.0

    @property
    def epsilon(self) -> float:
        """The bar on epsilon: the four-fifths rule on every outcome's rate.

        Returns:
            log(1 / `impact`).
        """
        return math.log(1.0 / self.impact)

    def measure(
        self, bridge: dataset.Bridge, attribute: dataset.Attribute
    ) -> float:
        """Smoothed EDF of the predicted labels.

        Args:
            bridge: One binary task.
            attribute: Unused; every attribute is crossed.

        Returns:
            Epsilon.
        """
        del attribute
        labelled = bridge.labelled()
        return float(
            labelled.smoothed_empirical_differential_fairness(
                self.concentration
            )
        )

    def parts(self, bridge: dataset.Bridge) -> dict[str, float]:
        """The selection-rate and rejection-rate parts of epsilon.

        In-house: AIF360's `smoothed_empirical_differential_fairness`
        returns only the larger part. The smoothing is AIF360's, the
        Dirichlet prior `concentration` / 2 per outcome on each cell's
        weighted counts (`num_pred_positives`, `num_instances`).

        Args:
            bridge: One binary task.

        Returns:
            `selection` and `rejection`, the largest absolute log ratio of
            the smoothed selection and rejection rates over any two cells;
            empty with fewer than two cells.
        """
        cells = bridge.cells()
        if len(cells) < dataset.BINARY:
            return {}
        rates = []
        for cell in cells:
            metric = bridge.versus(cell, cells)
            rates.append(
                (
                    metric.num_pred_positives(privileged=False)
                    + self.concentration / dataset.BINARY
                )
                / (metric.num_instances(privileged=False) + self.concentration)
            )
        chosen = numpy.log(numpy.asarray(rates, dtype=float))
        refused = numpy.log1p(-numpy.asarray(rates, dtype=float))
        return {
            "selection": float(chosen.max() - chosen.min()),
            "rejection": float(refused.max() - refused.min()),
        }

    def report(
        self, panel: dataset.Panel
    ) -> dict[str, float | int | bool | str]:
        """Both parts of the first class's epsilon.

        Args:
            panel: The panel on all rows.

        Returns:
            `selection` and `rejection` (`parts`).
        """
        return dict(self.parts(panel.bridges[0]))

    def threshold(self) -> verdict.Threshold:
        """The `epsilon` ceiling.

        Returns:
            The threshold.
        """
        return verdict.Ceiling(name="epsilon", value=self.epsilon)


class Amplification(Differential):
    """C11: differential fairness bias amplification (model minus data).

    Catalogue C11 [47]: the AIF360
    `differential_fairness_bias_amplification`, the smoothed EDF of the
    predictions minus that of the true labels. It flags when the interval's
    lower bound is above 0 (the model widens the label gap), so the
    three-way rule does not apply (`strict` False). Threshold:
    `amplification` = 0.0 (ceiling), as the catalogue row states.
    """

    name = "fairness_amplification"
    ids = ("C11",)
    citations = ("[47]",)
    cost = verdict.Cost.OPTIN
    strict = False
    amplification: ClassVar[float] = 0.0

    def measure(
        self, bridge: dataset.Bridge, attribute: dataset.Attribute
    ) -> float:
        """Epsilon of the predictions minus epsilon of the labels.

        Args:
            bridge: One binary task.
            attribute: The attribute the metric object is built with.

        Returns:
            The amplification.
        """
        metric = bridge.metric(attribute)
        return float(
            metric.differential_fairness_bias_amplification(self.concentration)
        )

    def threshold(self) -> verdict.Threshold:
        """The `amplification` ceiling.

        Returns:
            The threshold.
        """
        return verdict.Ceiling(name="amplification", value=self.amplification)


class Entropy(Intersection):
    """C7 and C8: between-group Theil index of the benefit yhat - y + 1.

    Catalogue C7 and C8 [45]: the AIF360 `between_all_groups_theil_index`
    over the cells of the crossed sensitive columns decides; the total
    `theil_index` and the within-group part (total minus between, Theil
    being additively decomposable) are reported. Threshold: `entropy` =
    `parity`^2 / 8 (ceiling), 0.00125 at the default `parity` 0.10 and
    read from `fairness.parity` when configured: two equal groups whose
    mean benefits (near 1) differ by `parity` have a between-group Theil
    index of about (parity / 2)^2 / 2.
    """

    name = "fairness_entropy"
    ids = ("C7", "C8")
    citations = ("[45]",)
    cost = verdict.Cost.OPTIN

    @property
    def entropy(self) -> float:
        """The bar on the between-group Theil index.

        Returns:
            `parity`^2 / 8, the index of two equal groups whose mean
            benefits differ by `parity`.
        """
        return self.parity**2 / 8

    def measure(
        self, bridge: dataset.Bridge, attribute: dataset.Attribute
    ) -> float:
        """Between-group Theil index of one class.

        Args:
            bridge: One binary task.
            attribute: The attribute the metric object is built with.

        Returns:
            The index.
        """
        return float(bridge.metric(attribute).between_all_groups_theil_index())

    def report(
        self, panel: dataset.Panel
    ) -> dict[str, float | int | bool | str]:
        """Total and within-group Theil of the first class.

        Args:
            panel: The panel on all rows.

        Returns:
            `total` and `within`.
        """
        metric = panel.bridges[0].metric(panel.attributes[0])
        total = float(metric.theil_index())
        return {
            "total": total,
            "within": total - float(metric.between_all_groups_theil_index()),
        }

    def threshold(self) -> verdict.Threshold:
        """The `entropy` ceiling.

        Returns:
            The threshold.
        """
        return verdict.Ceiling(name="entropy", value=self.entropy)


class Simultaneous(Intersection):
    """C18: every cell against the rest, with a simultaneous bound.

    Catalogue C18 [41] [53] [54]: for every intersectional cell, the AIF360
    `statistical_parity_difference` of that cell against all other cells.
    The bound is the max-type bootstrap of [53] (`audit.Gap.simultaneous`),
    so the ceiling fails when some cell's simultaneous bound clears
    `parity` and passes only when every cell's does. Threshold: `parity`
    (0.10, ceiling).
    """

    name = "fairness_simultaneous"
    ids = ("C18",)
    citations = ("[41]", "[53]", "[54]")

    def measure(
        self, bridge: dataset.Bridge, attribute: dataset.Attribute
    ) -> float:
        """The largest |cell SPD| of one class (unused by the bound).

        Args:
            bridge: One binary task.
            attribute: Unused; every attribute is crossed.

        Returns:
            The largest absolute cell-against-rest parity difference.
        """
        del attribute
        cells = bridge.cells()
        return max(
            abs(bridge.versus(cell, cells).statistical_parity_difference())
            for cell in cells
        )

    def vector(
        self, panel: dataset.Panel, positions: numpy.ndarray
    ) -> numpy.ndarray:
        """The signed SPD of every cell of every class on some rows.

        The cells are those of all rows, so a resample that misses one
        gives a NaN and is not scored.

        Args:
            panel: The panel on all rows.
            positions: Zero-based row positions.

        Returns:
            One signed difference per (class, cell).
        """
        values = []
        for bridge in panel.bridges:
            cells = bridge.cells()
            part = bridge.subset(positions)
            values += [
                part.versus(cell, cells).statistical_parity_difference()
                for cell in cells
            ]
        return numpy.array(values, dtype=float)

    def worst(self, values: numpy.ndarray) -> float:
        """The largest absolute difference.

        Args:
            values: Signed differences.

        Returns:
            max |value|.
        """
        return float(numpy.max(numpy.abs(values)))

    def conclude(
        self, recorder: audit.Recorder, interval: probe.Interval
    ) -> probe.Interval:
        """The simultaneous bound over the cells.

        Args:
            recorder: The signed differences.
            interval: The percentile interval of the worst.

        Returns:
            `audit.Gap.simultaneous`.
        """
        return self.simultaneous(recorder, interval)

    def threshold(self) -> verdict.Threshold:
        """The `parity` ceiling.

        Returns:
            The threshold.
        """
        return verdict.Ceiling(name="parity", value=self.parity)


class Adequacy(audit.Audit):
    """C19: whether every group and cell is large enough to be judged.

    Catalogue C19 [55] [41]: the sample-size rule of `dataset.Power` over
    the selection rates of every attribute (privileged against the rest)
    and of every intersectional cell (against the other cells), at size
    `alpha` over the number of comparisons, power `power` and effect
    `parity`. Deterministic: pass when every group meets its size,
    otherwise unassessable naming the smallest group, never fail (an
    under-powered audit blocks a "fair" claim, not a release, section 3.2).
    With one sensitive column the cells are its levels, already counted.
    The Chen bias, variance and noise split [55] is not computed in R1.
    Threshold: `adequacy` = 1.0 (floor), the smallest ratio of a group's
    rows to the rows it needs.
    """

    name = "fairness_adequacy"
    ids = ("C19",)
    citations = ("[55]", "[41]")
    tasks = diagnostics.CLASSIFICATION
    adequacy: ClassVar[float] = 1.0

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Checks every group and cell against the power rule.

        Args:
            inputs: The fitted classifier and evaluation data.

        Returns:
            Pass when every group is powered, else unassessable.
        """
        try:
            panel = self.tabulate(inputs)
        except errors.InputError as error:
            # handled: an unassessable verdict that carries the reason
            return self.refuse(str(error))
        counts = []
        for bridge in panel.bridges:
            pairs = [bridge.metric(item) for item in panel.attributes]
            cells = bridge.cells()
            if len(panel.attributes) > 1:
                pairs += [bridge.versus(cell, cells) for cell in cells]
            counts += [
                (
                    metric.num_pred_positives(privileged=False),
                    metric.num_instances(privileged=False),
                    metric.num_pred_positives(privileged=True),
                    metric.num_instances(privileged=True),
                )
                for metric in pairs
            ]
        sizes = self.rule().check(counts)
        threshold = verdict.Floor(name="adequacy", value=self.adequacy)
        ratio = sizes.smallest
        if sizes.powered:
            return self.issue(
                verdict.Status.PASS,
                statistic=ratio,
                low=ratio,
                high=ratio,
                threshold=threshold,
                detail=sizes.encode(),
            )
        reason = sizes.describe(self.power, self.parity)
        logger.debug("probe %s unassessable: %s", self.name, reason)
        return self.issue(
            verdict.Status.UNASSESSABLE,
            statistic=ratio,
            low=ratio,
            high=ratio,
            threshold=threshold,
            reason=reason,
            detail=sizes.encode(),
        )
