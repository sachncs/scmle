"""Group fairness audits: AIF360 metrics with bootstrap intervals and power.

Every point value here is an AIF360 metric (plan/responsible_ml_plan.md
decision L2): `ClassificationMetric`, `BinaryLabelDatasetMetric` and
`aif360.sklearn.metrics`. scmle adds only what AIF360 lacks (catalogue row
C18): a percentile bootstrap interval made by calling the AIF360 metric on
resampled rows (`probe.Interval.resample`, which respects entity groups,
series blocks, the seed and the deadline), the C19 power rule, and the
decision against a named threshold.

Decision rule shared by every gap (ml_testing.md section 2.3, C1): fail
when the interval lies wholly on the failing side of the bar; pass only
when it lies wholly on the passing side and every compared group meets the
C19 size; otherwise unassessable, naming why (an interval crossing the
bar, or the smallest group and the size it needed). An under-powered
comparison never passes; a gap whose interval already excludes the bar
still fails, as the C2 tiny-group arm allows.

Every gap is symmetric in the groups (absolute differences, the smaller of
a ratio and its inverse), so the verdict does not depend on which level is
privileged; with several sensitive columns, several classes (one-vs-rest)
or several cells the statistic is the worst comparison, whose bootstrap
distribution makes the interval simultaneous over them (a max-type bound,
[53]).
"""

import abc
from collections.abc import Callable
from collections.abc import Mapping
import datetime
import functools
import logging
import math
from typing import Any
from typing import ClassVar
from typing import Self

import numpy
import pandas

from scmle.contracts import errors
from scmle.evaluation import diagnostics
from scmle.evaluation.fairness import dataset
from scmle.evaluation.fairness import settings
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict

logger = logging.getLogger(__name__)

# A value a sensitive column takes, as pandas yields it from a column.
Level = (
    str
    | bytes
    | int
    | float
    | complex
    | datetime.date
    | datetime.timedelta
    | numpy.number
    | numpy.bool_
    | numpy.datetime64
    | numpy.timedelta64
)


class Recorder:
    """A resampled statistic that keeps every draw it produced.

    AIF360 gap: AIF360 reports point values only, so the intervals around
    its numbers are built here by calling its metric on each resample
    (plan/responsible_ml_plan.md decision L2).

    `probe.Interval.resample` calls it on all rows first (the estimate),
    then once per resample. It reduces each vector of per-comparison
    values to the scalar the interval is built on and keeps the vectors,
    for bootstrap p-values and simultaneous bounds.

    Attributes:
        measure: Maps row positions to one value per comparison, or None.
        reduce: Maps such a vector to the scalar statistic.
        calls: Calls so far.
        first: The vector on all rows, None when it was not finite.
        draws: The finite vectors of the resamples.
    """

    def __init__(
        self,
        measure: Callable[[numpy.ndarray], numpy.ndarray | None],
        reduce: Callable[[numpy.ndarray], float],
    ) -> None:
        """Wraps a per-comparison measure.

        Args:
            measure: Maps row positions to a vector, or None.
            reduce: Maps a vector to the scalar statistic.
        """
        self.measure = measure
        self.reduce = reduce
        self.calls = 0
        self.first: numpy.ndarray | None = None
        self.draws: list[numpy.ndarray] = []

    def __call__(self, positions: numpy.ndarray) -> float | None:
        """Scores one set of rows.

        Args:
            positions: Zero-based evaluation row positions.

        Returns:
            The reduced statistic, None when any comparison is undefined.
        """
        self.calls += 1
        with numpy.errstate(divide="ignore", invalid="ignore"):
            vector = self.measure(positions)
        if vector is None or not numpy.all(numpy.isfinite(vector)):
            return None
        if self.calls == 1:
            self.first = vector
        else:
            self.draws.append(vector)
        return float(self.reduce(vector))

    def pvalue(self, threshold: verdict.Threshold) -> float | None:
        """Bootstrap p-value of "the statistic is on the passing side".

        Args:
            threshold: The bar.

        Returns:
            (1 + resamples not breaching the bar) / (1 + resamples), None
            without resamples.
        """
        if not self.draws:
            return None
        values = [self.reduce(vector) for vector in self.draws]
        clear = sum(not threshold.breached(value, value) for value in values)
        return (1 + clear) / (1 + len(values))


class Audit(probe.Probe):
    """Shared declarations and decision rule of every fairness probe.

    An intermediate base: it declares no ids, so it is not registered.
    The bars, the C19 power and the privileged groups are the config's
    `fairness` variables (`settings.Settings`, passed in by `configure`);
    built by hand, a probe takes their documented defaults.

    Attributes:
        alpha: Per-test size, 0.05 (ml_testing.md section 0).
        strict: Whether a pass needs the whole interval on the passing
            side (the C1 three-way rule); False for a bar at zero.
        declared: The fairness variables this instance reads.

    The cost class follows the placement of decision L6: CHEAP for the
    default fairness tests of ml_testing.md section 3.1 (the coverage
    matrix requires every cheap probe), OPTIN for the advanced ones of
    section 3.3 (C6-C9, C11, C13, C20, C21, C24) and for the CI-only C0.
    """

    axis = verdict.Axis.FAIRNESS
    cost = verdict.Cost.CHEAP
    family = "fairness"
    correction = verdict.Correction.HOLM
    alpha: ClassVar[float] = 0.05
    strict: ClassVar[bool] = True

    def __init__(self, declared: settings.Settings | None = None) -> None:
        """Holds the fairness variables.

        Args:
            declared: The config's fairness variables; None takes the
                defaults (`settings.Settings()`).
        """
        self.declared = declared or settings.Settings()

    @classmethod
    def configure(cls, sections: Mapping[str, Mapping[str, Any]]) -> Self:
        """Builds the probe from the config's `fairness` section.

        Args:
            sections: Config section name to its fields.

        Returns:
            The probe holding the section's variables.
        """
        return cls(declared=settings.Settings.decode(sections.get("fairness")))

    @property
    def parity(self) -> float:
        """Largest tolerated gap in a rate, and the C19 effect delta.

        Returns:
            `fairness.parity` (`settings.PARITY` by default).
        """
        return self.declared.parity

    @property
    def opportunity(self) -> float:
        """Largest tolerated equal opportunity difference.

        Returns:
            `fairness.opportunity` (`settings.OPPORTUNITY` by default).
        """
        return self.declared.opportunity

    @property
    def impact(self) -> float:
        """Floor on the disparate impact ratio.

        Returns:
            `fairness.impact` (`settings.IMPACT` by default).
        """
        return self.declared.impact

    @property
    def power(self) -> float:
        """Power the C19 rule asks for at the effect `parity`.

        Returns:
            `fairness.power` (`settings.POWER` by default).
        """
        return self.declared.power

    def code(
        self, features: pandas.DataFrame, sensitive: tuple[str, ...]
    ) -> dataset.Coding:
        """Codes the sensitive columns with the declared privileged groups.

        Args:
            features: The rows.
            sensitive: The sensitive column names.

        Returns:
            The coding (`dataset.Coding.read`).

        Raises:
            InputError: When the columns cannot be coded.
        """
        return dataset.Coding.read(
            features, sensitive, self.declared.privileged
        )

    def tabulate(self, inputs: diagnostics.Input) -> dataset.Panel:
        """The classification panel with the declared privileged groups.

        Args:
            inputs: The fitted classifier and evaluation data.

        Returns:
            The panel (`dataset.Panel.build`).

        Raises:
            InputError: When the sensitive columns cannot be coded.
        """
        return dataset.Panel.build(inputs, self.declared.privileged)

    def rule(self) -> dataset.Power:
        """The C19 rule with this probe's size, power and effect.

        Returns:
            The rule.
        """
        return dataset.Power(
            alpha=self.alpha, power=self.power, effect=self.parity
        )

    def settle(
        self,
        interval: probe.Interval,
        threshold: verdict.Threshold,
        sizes: dataset.Sizes | None,
        detail: Mapping[str, object] | None = None,
    ) -> verdict.Verdict:
        """Holds an interval to a bar under the three-way and C19 rules.

        Args:
            interval: The statistic and its interval.
            threshold: The bar.
            sizes: The C19 check of the compared groups, None for a test
                the group-size rule does not govern.
            detail: Further numbers for the verdict.

        Returns:
            Fail or truncated as `decide` gives them; pass only when the
            groups are powered and (when `strict`) the interval clears the
            bar; else unassessable, keeping the reading.
        """
        merged = {**(detail or {}), **(sizes.encode() if sizes else {})}
        found = self.decide(interval, threshold, merged)
        if found.status is not verdict.Status.PASS:
            return found
        low, high = float(found.low or 0.0), float(found.high or 0.0)
        if sizes is not None and not sizes.powered:
            reason = sizes.describe(self.power, self.parity)
        elif self.strict and threshold.breached(high, low):
            # Reflected interval: a bound on the passing side breaches it
            # exactly when the interval crosses the bar.
            reason = "the interval crosses the bar"
        else:
            return found
        logger.debug("probe %s unassessable: %s", self.name, reason)
        return self.issue(
            verdict.Status.UNASSESSABLE,
            statistic=found.statistic,
            low=found.low,
            high=found.high,
            threshold=threshold,
            reason=reason,
            detail=found.detail,
        )


class Gap(Audit):
    """A worst-comparison AIF360 classification metric with its interval.

    An intermediate base: subclasses name the metric (`measure`), the bar
    (`threshold`) and, when it differs from the selection rate, what the
    C19 rule counts (`counts`).

    Attributes:
        planned: Bootstrap resamples (`probe.RESAMPLES`).
    """

    tasks = diagnostics.CLASSIFICATION
    planned: ClassVar[int] = probe.RESAMPLES

    @abc.abstractmethod
    def measure(
        self, bridge: dataset.Bridge, attribute: dataset.Attribute
    ) -> float:
        """The symmetric gap of one comparison.

        Args:
            bridge: One binary task.
            attribute: The compared attribute.

        Returns:
            The AIF360 metric, made symmetric in the groups.
        """

    @abc.abstractmethod
    def threshold(self) -> verdict.Threshold:
        """The named bar.

        Returns:
            The threshold.
        """

    def worst(self, values: numpy.ndarray) -> float:
        """The worst comparison: the largest gap (a ceiling).

        Args:
            values: One gap per comparison.

        Returns:
            The largest.
        """
        return float(numpy.max(values))

    def compared(
        self, panel: dataset.Panel
    ) -> list[tuple[dataset.Bridge, dataset.Attribute]]:
        """The comparisons: every class with every attribute.

        Args:
            panel: The panel.

        Returns:
            The (bridge, attribute) pairs.
        """
        return panel.pairs()

    def counts(
        self, bridge: dataset.Bridge, attribute: dataset.Attribute
    ) -> list[tuple[float, float, float, float]]:
        """What the C19 rule compares: selection counts by group.

        Args:
            bridge: One binary task.
            attribute: The compared attribute.

        Returns:
            Predicted positives and rows, unprivileged then privileged.
        """
        metric = bridge.metric(attribute)
        return [
            (
                metric.num_pred_positives(privileged=False),
                metric.num_instances(privileged=False),
                metric.num_pred_positives(privileged=True),
                metric.num_instances(privileged=True),
            )
        ]

    def outcomes(
        self, bridge: dataset.Bridge, attribute: dataset.Attribute
    ) -> list[tuple[float, float, float, float]]:
        """True positives (positive labels) and rows by group.

        Args:
            bridge: One binary task.
            attribute: The compared attribute.

        Returns:
            Positives and rows, unprivileged then privileged.
        """
        metric = bridge.metric(attribute)
        return [
            (
                metric.num_positives(privileged=False),
                metric.num_instances(privileged=False),
                metric.num_positives(privileged=True),
                metric.num_instances(privileged=True),
            )
        ]

    def prepare(self, panel: dataset.Panel) -> verdict.Verdict | None:
        """Refuses a panel the metric cannot read (no scores, say).

        Args:
            panel: The panel.

        Returns:
            None when the metric applies.
        """
        del panel
        return None

    def report(
        self, panel: dataset.Panel
    ) -> dict[str, float | int | bool | str]:
        """Reported numbers beside the deciding gap (none by default).

        Args:
            panel: The panel on all rows.

        Returns:
            Named point values.
        """
        del panel
        return {}

    def vector(
        self, panel: dataset.Panel, positions: numpy.ndarray
    ) -> numpy.ndarray:
        """The gap of every comparison on some rows.

        Args:
            panel: The panel on all rows.
            positions: Zero-based row positions.

        Returns:
            One value per comparison.
        """
        part = panel.subset(positions)
        return numpy.array(
            [
                self.measure(bridge, item)
                for bridge, item in self.compared(part)
            ],
            dtype=float,
        )

    def tally(self, panel: dataset.Panel) -> dataset.Sizes:
        """The C19 check over every comparison.

        Args:
            panel: The panel on all rows.

        Returns:
            The sizes.
        """
        counts = [
            count
            for bridge, item in self.compared(panel)
            for count in self.counts(bridge, item)
        ]
        return self.rule().check(counts)

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Bootstraps the worst gap and holds it to the bar.

        Args:
            inputs: The fitted classifier and evaluation data.

        Returns:
            The verdict; unassessable when no sensitive column is declared
            or usable, or the metric cannot read the model's output.
        """
        try:
            panel = self.tabulate(inputs)
        except errors.InputError as error:
            # handled: an unassessable verdict that carries the reason
            return self.refuse(str(error))
        refused = self.prepare(panel)
        if refused is not None:
            return refused
        threshold = self.threshold()
        recorder = Recorder(functools.partial(self.vector, panel), self.worst)
        interval = probe.Interval.resample(
            inputs, recorder, planned=self.planned
        )
        detail: dict[str, float | int | bool | str] = {
            "privileged": ",".join(item.rule for item in panel.attributes),
            "comparisons": len(self.compared(panel)),
            **self.report(panel),
        }
        pvalue = recorder.pvalue(threshold)
        if pvalue is not None:
            detail["pvalue"] = pvalue
        interval = self.conclude(recorder, interval)
        return self.settle(interval, threshold, self.tally(panel), detail)

    def conclude(
        self, recorder: Recorder, interval: probe.Interval
    ) -> probe.Interval:
        """The interval the verdict reads (the worst comparison's, here).

        Args:
            recorder: The draws behind the interval.
            interval: The percentile interval of the worst comparison.

        Returns:
            The interval unchanged.
        """
        del recorder
        return interval

    def simultaneous(
        self, recorder: Recorder, interval: probe.Interval
    ) -> probe.Interval:
        """A max-type simultaneous bound over signed comparisons ([53]).

        q is the `probe.LEVEL` quantile over resamples of the largest
        deviation max_g |d*_g - d_g|, so every |d_g| lies within
        [|d_g| - q, |d_g| + q] at once with that confidence. The bound's
        estimate is the largest |d_g|, its low the largest lower bound and
        its high the largest upper bound: a ceiling fails when some
        comparison's bound clears it and passes only when every one does.

        Args:
            recorder: The signed values on all rows and on each resample.
            interval: The percentile interval (kept when truncated or
                without enough draws).

        Returns:
            The simultaneous bound, with the resample counts.
        """
        if (
            interval.truncated
            or recorder.first is None
            or len(recorder.draws) < probe.FEWEST
        ):
            return interval
        first, draws = recorder.first, numpy.array(recorder.draws)
        largest = numpy.max(numpy.abs(draws - first), axis=1)
        spread = float(numpy.quantile(largest, probe.LEVEL))
        size = numpy.abs(first)
        return probe.Interval(
            estimate=float(size.max()),
            low=float(numpy.max(numpy.clip(size - spread, 0.0, None))),
            high=float(numpy.max(size + spread)),
            planned=interval.planned,
            attempted=interval.attempted,
            kept=interval.kept,
        )


class Parity(Gap):
    """C1: statistical parity difference, |SPD|, with a bootstrap interval.

    Catalogue C1 [40] [41] [1]: the AIF360 `statistical_parity_difference`
    of the predicted labels, worst over attributes and classes
    (one-vs-rest). Threshold: `parity` (0.10, ceiling).
    """

    name = "fairness_parity"
    ids = ("C1",)
    citations = ("[40]", "[41]", "[1]")

    def measure(
        self, bridge: dataset.Bridge, attribute: dataset.Attribute
    ) -> float:
        """|SPD| of one comparison.

        Args:
            bridge: One binary task.
            attribute: The attribute.

        Returns:
            The absolute statistical parity difference.
        """
        return abs(bridge.metric(attribute).statistical_parity_difference())

    def threshold(self) -> verdict.Threshold:
        """The `parity` ceiling.

        Returns:
            The threshold.
        """
        return verdict.Ceiling(name="parity", value=self.parity)


class Impact(Gap):
    """C2: disparate impact ratio against the four-fifths rule.

    Catalogue C2 [40] [41]: the AIF360 `disparate_impact`, made symmetric
    as min(DI, 1/DI), so a ratio below `impact` or above 1/`impact` both
    fail. Threshold: `impact` (`fairness.impact`, 0.80 by default, floor),
    the EEOC four-fifths rule kept as a variable (section 3.2). The C19
    effect stays `parity`: a ratio of 0.80 at a selection rate of 0.5 is
    a gap of 0.10.
    """

    name = "fairness_impact"
    ids = ("C2",)
    citations = ("[40]", "[41]")

    def measure(
        self, bridge: dataset.Bridge, attribute: dataset.Attribute
    ) -> float:
        """min(DI, 1/DI) of one comparison.

        Args:
            bridge: One binary task.
            attribute: The attribute.

        Returns:
            The symmetric ratio (NaN when both selection rates are 0).
        """
        ratio = bridge.metric(attribute).disparate_impact()
        if not math.isfinite(ratio) or ratio <= 0:
            return 0.0 if ratio in (0, math.inf) else math.nan
        return min(ratio, 1.0 / ratio)

    def worst(self, values: numpy.ndarray) -> float:
        """The worst comparison: the smallest ratio (a floor).

        Args:
            values: One ratio per comparison.

        Returns:
            The smallest.
        """
        return float(numpy.min(values))

    def threshold(self) -> verdict.Threshold:
        """The `impact` floor.

        Returns:
            The threshold.
        """
        return verdict.Floor(name="impact", value=self.impact)


class Opportunity(Gap):
    """C3: equal opportunity difference, the true positive rate gap.

    Catalogue C3 [19]: |AIF360 `equal_opportunity_difference`|. The C19
    rule counts positives, as the rate is conditional on them. Threshold:
    `opportunity` (`fairness.opportunity`, 0.10 by default, ceiling), the
    parity bar applied to the rate.
    """

    name = "fairness_opportunity"
    ids = ("C3",)
    citations = ("[19]",)

    def measure(
        self, bridge: dataset.Bridge, attribute: dataset.Attribute
    ) -> float:
        """|TPR gap| of one comparison.

        Args:
            bridge: One binary task.
            attribute: The attribute.

        Returns:
            The absolute equal opportunity difference.
        """
        return abs(bridge.metric(attribute).equal_opportunity_difference())

    def counts(
        self, bridge: dataset.Bridge, attribute: dataset.Attribute
    ) -> list[tuple[float, float, float, float]]:
        """True positives and positives by group.

        Args:
            bridge: One binary task.
            attribute: The attribute.

        Returns:
            One comparison's counts.
        """
        metric = bridge.metric(attribute)
        return [
            (
                metric.num_true_positives(privileged=False),
                metric.num_positives(privileged=False),
                metric.num_true_positives(privileged=True),
                metric.num_positives(privileged=True),
            )
        ]

    def threshold(self) -> verdict.Threshold:
        """The `opportunity` ceiling.

        Returns:
            The threshold.
        """
        return verdict.Ceiling(name="opportunity", value=self.opportunity)


class Odds(Opportunity):
    """C4: equalized odds difference, max(|TPR gap|, |FPR gap|).

    Catalogue C4 [19]: the AIF360 `equalized_odds_difference`. The signed
    `average_odds_difference` and `average_abs_odds_difference` are
    reported, never gated (signed gaps of opposite sign cancel). The C19
    rule counts positives and negatives. Threshold: `parity`
    (`fairness.parity`, 0.10 by default, ceiling), the parity bar applied
    to each rate, as the fairness gate holds C4.
    """

    name = "fairness_odds"
    ids = ("C4",)
    citations = ("[19]",)

    def measure(
        self, bridge: dataset.Bridge, attribute: dataset.Attribute
    ) -> float:
        """EqOddsD of one comparison.

        Args:
            bridge: One binary task.
            attribute: The attribute.

        Returns:
            The equalized odds difference.
        """
        return float(bridge.metric(attribute).equalized_odds_difference())

    def counts(
        self, bridge: dataset.Bridge, attribute: dataset.Attribute
    ) -> list[tuple[float, float, float, float]]:
        """True positives over positives and false positives over negatives.

        Args:
            bridge: One binary task.
            attribute: The attribute.

        Returns:
            Two comparisons' counts.
        """
        metric = bridge.metric(attribute)
        return [
            *super().counts(bridge, attribute),
            (
                metric.num_false_positives(privileged=False),
                metric.num_negatives(privileged=False),
                metric.num_false_positives(privileged=True),
                metric.num_negatives(privileged=True),
            ),
        ]

    def report(
        self, panel: dataset.Panel
    ) -> dict[str, float | int | bool | str]:
        """The signed and absolute average odds of the first comparison.

        Args:
            panel: The panel on all rows.

        Returns:
            `average` and `absolute` (AIF360 point values, not gated).
        """
        bridge, item = panel.pairs()[0]
        metric = bridge.metric(item)
        return {
            "average": float(metric.average_odds_difference()),
            "absolute": float(metric.average_abs_odds_difference()),
        }

    def threshold(self) -> verdict.Threshold:
        """The `parity` ceiling.

        Returns:
            The threshold.
        """
        return verdict.Ceiling(name="parity", value=self.parity)
