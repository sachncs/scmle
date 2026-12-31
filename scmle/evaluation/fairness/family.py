"""Families of fairness gaps: every confusion rate, and a base-rate grid.

- `Family` (C5): the full confusion-rate family of AIF360's
  `ClassificationMetric` as differences (ratios reported), held to the bar
  with a Holm step-down over bootstrap p-values.
- `Shift` (C20): the statistical parity difference under a grid of
  base-rate moves, by AIF360 instance weights, worst case over the grid.
"""

import functools
import logging
from typing import ClassVar

import numpy

from scmle.contracts import errors
from scmle.evaluation import diagnostics
from scmle.evaluation.fairness import audit
from scmle.evaluation.fairness import dataset
from scmle.evaluation.holistic import multiplicity
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict

logger = logging.getLogger(__name__)

# The rates of the family, in the order `Family.rates` returns them.
RATES = ("selection", "fpr", "fnr", "fdr", "for", "ppv", "npv", "error")


class Family(audit.Gap):
    """C5: the full confusion-rate family, Holm-corrected.

    Catalogue C5 [42] [43]: the AIF360 differences of selection rate, FPR,
    FNR, FDR, FOR, PPV, NPV and error rate for every comparison (PPV and
    NPV mirror FDR and FOR; they stay, as the catalogue lists them, at the
    cost of a little power). For each, the bootstrap p-value of "|gap| <=
    `parity`" is (1 + resamples at or under the bar) / (1 + resamples);
    Holm adjusts them (`multiplicity.Holm`). Fail when some adjusted
    p-value is below `alpha`; pass when every Bonferroni-level upper bound
    (quantile 1 - alpha / m) is under the bar and the groups are powered;
    else unassessable. When the base rates differ by more than the bar the
    detail says the trade-off holds: equal PPV and equal FPR and FNR
    cannot all hold at once [42] [43]. Threshold: `parity` (0.10, ceiling).
    """

    name = "fairness_family"
    ids = ("C5",)
    citations = ("[42]", "[43]")

    def rates(
        self, bridge: dataset.Bridge, attribute: dataset.Attribute
    ) -> list[float]:
        """The signed AIF360 difference of every rate of one comparison.

        Args:
            bridge: One binary task.
            attribute: The attribute.

        Returns:
            One difference per name in `RATES`.
        """
        metric = bridge.metric(attribute)
        return [
            metric.statistical_parity_difference(),
            metric.false_positive_rate_difference(),
            metric.false_negative_rate_difference(),
            metric.false_discovery_rate_difference(),
            metric.false_omission_rate_difference(),
            metric.difference(metric.positive_predictive_value),
            metric.difference(metric.negative_predictive_value),
            metric.error_rate_difference(),
        ]

    def measure(
        self, bridge: dataset.Bridge, attribute: dataset.Attribute
    ) -> float:
        """The largest |difference| of one comparison.

        Args:
            bridge: One binary task.
            attribute: The attribute.

        Returns:
            max |difference| over the family.
        """
        return float(numpy.max(numpy.abs(self.rates(bridge, attribute))))

    def vector(
        self, panel: dataset.Panel, positions: numpy.ndarray
    ) -> numpy.ndarray:
        """Every |difference| of every comparison on some rows.

        Args:
            panel: The panel on all rows.
            positions: Zero-based row positions.

        Returns:
            len(RATES) values per comparison, comparison by comparison.
        """
        part = panel.subset(positions)
        values = [
            self.rates(bridge, item) for bridge, item in self.compared(part)
        ]
        return numpy.abs(numpy.array(values, dtype=float).ravel())

    def counts(
        self, bridge: dataset.Bridge, attribute: dataset.Attribute
    ) -> list[tuple[float, float, float, float]]:
        """The numerator and denominator of every rate, by group.

        Args:
            bridge: One binary task.
            attribute: The attribute.

        Returns:
            One comparison per rate.
        """
        metric = bridge.metric(attribute)
        found = []
        for side in (False, True):
            matrix = metric.binary_confusion_matrix(privileged=side)
            positive, negative = (
                matrix["TP"] + matrix["FN"],
                matrix["FP"] + matrix["TN"],
            )
            chosen, rejected = (
                matrix["TP"] + matrix["FP"],
                matrix["FN"] + matrix["TN"],
            )
            rows = positive + negative
            found.append(
                [
                    (chosen, rows),
                    (matrix["FP"], negative),
                    (matrix["FN"], positive),
                    (matrix["FP"], chosen),
                    (matrix["FN"], rejected),
                    (matrix["TP"], chosen),
                    (matrix["TN"], rejected),
                    (matrix["FP"] + matrix["FN"], rows),
                ]
            )
        return [
            (*first, *second)
            for first, second in zip(found[0], found[1], strict=True)
        ]

    def threshold(self) -> verdict.Threshold:
        """The `parity` ceiling.

        Returns:
            The threshold.
        """
        return verdict.Ceiling(name="parity", value=self.parity)

    @staticmethod
    def label(count: int) -> list[str]:
        """The name of every entry of the family vector.

        Args:
            count: Entries: len(RATES) per comparison.

        Returns:
            The rate names alone for one comparison; with several, each
            suffixed by its comparison's position (class, then attribute,
            as `Gap.compared` orders them), so no entry hides another.
        """
        size = len(RATES)
        if count <= size:
            return list(RATES[:count])
        return [
            f"{RATES[index % size]}.{index // size}" for index in range(count)
        ]

    def report(
        self, panel: dataset.Panel
    ) -> dict[str, float | int | bool | str]:
        """The base-rate gap of the first comparison, and the trade-off.

        Args:
            panel: The panel on all rows.

        Returns:
            `baserate`, and `tradeoff` when it exceeds the bar.
        """
        bridge, item = panel.pairs()[0]
        gap = abs(float(bridge.observed(item).statistical_parity_difference()))
        found: dict[str, float | int | bool | str] = {"baserate": gap}
        if gap > self.parity:
            found["tradeoff"] = (
                "base rates differ: equal PPV and equal FPR and FNR "
                "cannot all hold [42] [43]"
            )
        return found

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Bootstraps the family and applies Holm.

        Args:
            inputs: The fitted classifier and evaluation data.

        Returns:
            The verdict, deciding on the rate with the smallest adjusted
            p-value.
        """
        try:
            panel = self.tabulate(inputs)
        except errors.InputError as error:
            # handled: an unassessable verdict that carries the reason
            return self.refuse(str(error))
        threshold = self.threshold()
        recorder = audit.Recorder(
            functools.partial(self.vector, panel), numpy.max
        )
        interval = probe.Interval.resample(
            inputs, recorder, planned=self.planned
        )
        sizes = self.tally(panel)
        reported = self.report(panel)
        if (
            interval.truncated
            or recorder.first is None
            or len(recorder.draws) < probe.FEWEST
        ):
            return self.settle(interval, threshold, sizes, reported)
        first, draws = recorder.first, numpy.array(recorder.draws)
        count = len(first)
        pvalues = (1 + (draws <= self.parity).sum(axis=0)) / (1 + len(draws))
        adjusted = multiplicity.Holm().adjust(pvalues)
        lows = numpy.quantile(draws, self.alpha / count, axis=0)
        highs = numpy.quantile(draws, 1 - self.alpha / count, axis=0)
        names = self.label(count)
        index = (
            int(numpy.argmin(adjusted))
            if adjusted.min() < self.alpha
            else int(numpy.argmax(highs))
        )
        detail = {
            **reported,
            "pvalue": float(adjusted.min()),
            "rates": {name: float(first[i]) for i, name in enumerate(names)},
            "adjusted": {
                name: float(adjusted[i]) for i, name in enumerate(names)
            },
            "deciding": names[index],
        }
        bound = probe.Interval(
            estimate=float(first[index]),
            low=float(lows[index]),
            high=float(highs[index]),
            planned=interval.planned,
            attempted=interval.attempted,
            kept=interval.kept,
        )
        if adjusted.min() < self.alpha:
            return self.issue(
                verdict.Status.FAIL,
                statistic=bound.estimate,
                low=bound.low,
                high=bound.high,
                threshold=threshold,
                detail={**detail, **sizes.encode(), **bound.counts()},
            )
        return self.settle(bound, threshold, sizes, detail)


class Shift(audit.Gap):
    """C20: statistical parity under a grid of base-rate moves.

    Catalogue C20 [56] [57], the stress-grid arm: every intersectional
    cell's base rate is moved by the same delta over a grid from -`stress`
    to +`stress` in `steps` steps each way, by instance weights
    (`dataset.Bridge.shifted`), and the AIF360
    `statistical_parity_difference` is read under each; the statistic is
    the largest |SPD| over the grid. A model whose error rates differ by
    group shows a gap once the population moves even if it has none today.
    The importance-weighted arm (a domain classifier between development
    and deployment rows) needs a declared deployment sample and is not
    built in R1. Threshold: `parity` (0.10, ceiling).

    Attributes:
        stress: The largest base-rate move, 0.20: twice the parity bar; a
            population whose base rate moves further is a different
            deployment, which the shift axis flags first.
        steps: Grid steps on each side of 0, 2.
    """

    name = "fairness_shift"
    ids = ("C20",)
    citations = ("[56]", "[57]")
    cost = verdict.Cost.OPTIN
    planned = 200
    stress: ClassVar[float] = 0.20
    steps: ClassVar[int] = 2

    def measure(
        self, bridge: dataset.Bridge, attribute: dataset.Attribute
    ) -> float:
        """The largest |SPD| over the grid for one comparison.

        Args:
            bridge: One binary task.
            attribute: The attribute.

        Returns:
            The worst gap.
        """
        grid = numpy.linspace(-self.stress, self.stress, 2 * self.steps + 1)
        return max(
            abs(
                bridge.shifted(float(delta))
                .metric(attribute)
                .statistical_parity_difference()
            )
            for delta in grid
        )

    def threshold(self) -> verdict.Threshold:
        """The `parity` ceiling.

        Returns:
            The threshold.
        """
        return verdict.Ceiling(name="parity", value=self.parity)

    def report(
        self, panel: dataset.Panel
    ) -> dict[str, float | int | bool | str]:
        """The grid.

        Args:
            panel: Unused.

        Returns:
            `stress` and `steps`.
        """
        del panel
        return {"stress": self.stress, "steps": self.steps}
