"""Survival fairness gaps, in-house: AIF360 has no survival support.

AIF360 offers no metric for censored outcomes (plan/responsible_ml_plan.md
decision L3), so both gaps here are scmle's own arithmetic, said so in
every verdict (`detail["inhouse"]`), on scmle's censoring estimators
(`ipcw.Censoring`, `estimators.Curve`). Catalogue C28
(plan/research/ml_testing.md section 2.3) and the per-group calibration
at a horizon of section 4.2:

- `Concordance`: the gap in Uno's IPCW concordance between the privileged
  group and the rest, each group with its own censoring curve, so
  censoring that depends on the group does not bias it; the naive
  Harrell gap is reported beside it.
- `Horizon`: the gap in calibration at a horizon, the Kaplan-Meier
  event-free share minus the mean predicted survival, between the groups.

Both are bootstrapped over the evaluation rows (`probe.Interval.resample`)
and judged by the fairness rules (`audit.Audit.settle`): fail when the
interval's low bound exceeds `parity`, pass only when its high bound is
under it and the groups meet the C19 size.
"""

import abc
from collections.abc import Mapping
import dataclasses
import functools
import logging
from typing import Any
from typing import ClassVar
from typing import Self

import numpy

from scmle.contracts import errors
from scmle.contracts import tasks
from scmle.evaluation import concordance
from scmle.evaluation import diagnostics
from scmle.evaluation import ipcw
from scmle.evaluation import survival
from scmle.evaluation.fairness import audit
from scmle.evaluation.fairness import dataset
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict
from scmle.models.survival import estimators

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Cohort:
    """The evaluation rows of a survival task, with their groups.

    AIF360 gap: AIF360 has no survival task (no censoring, no time to
    event), so the rows survival fairness reads are held here.

    Attributes:
        duration: Follow-up time of each row.
        event: Whether each row's event was observed.
        risk: The model's risk score (larger means sooner).
        privileged: Per sensitive attribute, whether each row is in its
            privileged group.
        moment: A quantile of the observed event times of all rows, the
            time the statistics are read at.
        predicted: Each row's predicted survival at `moment`, None when
            not asked for.
    """

    duration: numpy.ndarray
    event: numpy.ndarray
    risk: numpy.ndarray
    privileged: tuple[numpy.ndarray, ...]
    moment: float
    predicted: numpy.ndarray | None = None

    @classmethod
    def read(
        cls,
        inputs: diagnostics.Input,
        quantile: float,
        curves: bool,
        privileged: Mapping[str, tuple[Any, ...]] | None = None,
    ) -> Self:
        """Reads the follow-up, events, risks, groups and the time.

        Args:
            inputs: A fitted survival estimator (`event_column`, and
                `predict_survival` when `curves`) and its evaluation rows;
                the target is the follow-up time.
            quantile: The quantile of the event times that fixes `moment`.
            curves: Whether to predict each row's survival at `moment`.
            privileged: Declared privileged values per sensitive column.

        Returns:
            The cohort.

        Raises:
            InputError: Without an event column or an observed event, or
                when the sensitive columns cannot be coded.
        """
        column = getattr(inputs.estimator, "event_column", None)
        if column is None or column not in inputs.features:
            logger.debug(
                "refused: the survival estimator names no event column"
            )
            raise errors.InputError(
                "the survival estimator names no event column"
            )
        event = inputs.features[column].to_numpy(dtype=float) > 0
        if not event.any():
            logger.debug("refused: no event observed")
            raise errors.InputError("no event observed in the evaluation rows")
        coding = dataset.Coding.read(
            inputs.features, inputs.sensitive, privileged
        )
        duration = numpy.asarray(inputs.target, dtype=float)
        moment = float(numpy.quantile(duration[event], quantile))
        predicted = None
        if curves:
            predicted = numpy.asarray(
                inputs.estimator.predict_survival(inputs.features, [moment]),
                dtype=float,
            )[:, 0]
        return cls(
            duration=duration,
            event=event,
            risk=numpy.asarray(
                inputs.estimator.predict(inputs.features), float
            ),
            privileged=tuple(
                coding.frame[item.name].to_numpy() == item.privileged
                for item in coding.attributes
            ),
            moment=moment,
            predicted=predicted,
        )

    def halves(
        self, positions: numpy.ndarray
    ) -> list[tuple[numpy.ndarray, numpy.ndarray]]:
        """Each attribute's privileged and other rows among some positions.

        Args:
            positions: Zero-based row positions (repeats allowed).

        Returns:
            Per attribute, the positions in its privileged group and the
            positions in the rest.
        """
        return [
            (positions[inside[positions]], positions[~inside[positions]])
            for inside in self.privileged
        ]

    def events(self) -> list[tuple[int, int]]:
        """Observed events in each attribute's two groups.

        Returns:
            Per attribute, the privileged group's events and the rest's.
        """
        everything = numpy.arange(len(self.duration))
        return [
            (int(self.event[first].sum()), int(self.event[second].sum()))
            for first, second in self.halves(everything)
        ]


class Gap(audit.Audit):
    """A survival gap between the privileged group and the rest.

    AIF360 gap: AIF360 has no survival metric, so the group gaps of C28
    are computed in-house (plan/responsible_ml_plan.md decision L3).

    An intermediate base: a subclass names the per-group statistic
    (`score`), the C19 check (`sizes`), the reported numbers and the
    quantile of the event times its statistic is read at. Threshold:
    `parity` = 0.10 (ceiling): both statistics are probabilities (of a
    correct ordering, of surviving the horizon), so the parity bar on a
    rate applies.

    Attributes:
        quantile: Quantile of the observed event times fixing the time.
        curves: Whether the statistic reads predicted survival curves.
        fewest: Fewest observed events for a group's statistic to be
            scored, 2: a scoreability guard, not a power rule (the C19
            check in `sizes` decides power). With one event a group's
            concordance rests on a single event time and its Kaplan-Meier
            curve has a single step, so the resample is scored undefined
            and dropped from the interval, never read as a gap.
    """

    tasks = frozenset({tasks.Task.SURVIVAL})
    quantile: ClassVar[float]
    curves: ClassVar[bool] = False
    fewest: ClassVar[int] = 2

    @abc.abstractmethod
    def score(self, cohort: Cohort, rows: numpy.ndarray) -> float:
        """The statistic of one group.

        Args:
            cohort: The cohort.
            rows: The group's positions.

        Returns:
            The statistic, NaN when the group cannot be scored.
        """

    @abc.abstractmethod
    def sizes(self, cohort: Cohort) -> dataset.Sizes:
        """The C19 check of every comparison.

        Args:
            cohort: The cohort.

        Returns:
            The sizes.
        """

    def report(self, cohort: Cohort) -> Mapping[str, Any]:
        """Numbers reported beside the gap (none by default).

        Args:
            cohort: The cohort.

        Returns:
            Named point values.
        """
        del cohort
        return {}

    def vector(self, cohort: Cohort, positions: numpy.ndarray) -> numpy.ndarray:
        """The absolute gap of every attribute on some rows.

        Args:
            cohort: The cohort.
            positions: Zero-based row positions.

        Returns:
            One gap per attribute (NaN when a group cannot be scored).
        """
        return numpy.array(
            [
                abs(self.score(cohort, first) - self.score(cohort, second))
                for first, second in cohort.halves(positions)
            ],
            dtype=float,
        )

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Bootstraps the worst gap and holds it to `parity`.

        Args:
            inputs: The fitted survival estimator and its evaluation rows.

        Returns:
            The verdict; unassessable without an event column, an observed
            event or a usable sensitive column.
        """
        try:
            cohort = Cohort.read(
                inputs, self.quantile, self.curves, self.declared.privileged
            )
        except errors.InputError as error:
            # handled: an unassessable verdict that carries the reason
            return self.refuse(str(error))
        recorder = audit.Recorder(
            functools.partial(self.vector, cohort), numpy.max
        )
        interval = probe.Interval.resample(inputs, recorder)
        detail = {"inhouse": True, **self.report(cohort)}
        threshold = verdict.Ceiling(name="parity", value=self.parity)
        return self.settle(interval, threshold, self.sizes(cohort), detail)


class Concordance(Gap):
    """C28: the group gap in IPCW concordance (Uno's C), in-house.

    AIF360 gap: AIF360 has no censored concordance, so Uno's C per group
    is scmle's (`ipcw.Censoring.uno`).

    Catalogue C28 [66] [67]: Uno's concordance truncated at tau
    (`ipcw.Censoring.uno`) within the privileged group and within the
    rest, each weighted by its own Kaplan-Meier censoring curve; the gap
    is their absolute difference, worst over the sensitive columns. tau
    is the `quantile` of the observed event times of all evaluation
    rows, fixed before any resample. The naive (Harrell) gap
    is reported as `naive`: censoring that depends on the group moves it
    and not the IPCW gap. The C19 rule counts observed events, with the
    variance of two concordances at 0.5 (0.25 each), the largest.

    Attributes:
        quantile: Quantile of the event times where the concordance is
            truncated, `survival.HIGHEST_QUANTILE` (0.9): the top of the
            evaluation grid of the survival metrics, where the censoring
            curve is still estimable.
    """

    name = "fairness_concordance"
    ids = ("C28",)
    citations = ("[66]", "[67]")
    quantile = survival.HIGHEST_QUANTILE

    def score(self, cohort: Cohort, rows: numpy.ndarray) -> float:
        """Uno's concordance of one group, with its own censoring curve.

        Args:
            cohort: The cohort.
            rows: The group's positions.

        Returns:
            The concordance, NaN with fewer than `fewest` events.
        """
        event = cohort.event[rows]
        if event.sum() < self.fewest:
            return float("nan")
        duration = cohort.duration[rows]
        weights = ipcw.Censoring.reweight(duration, event)
        return weights.uno(duration, event, cohort.risk[rows], cohort.moment)

    def sizes(self, cohort: Cohort) -> dataset.Sizes:
        """The C19 rule on observed events per group.

        Args:
            cohort: The cohort.

        Returns:
            The sizes.
        """
        entries = [
            (0.5, float(first), float(second))
            for first, second in cohort.events()
        ]
        return self.rule().judge(entries)

    def report(self, cohort: Cohort) -> Mapping[str, Any]:
        """The naive Harrell gap and the truncation time tau.

        Args:
            cohort: The cohort.

        Returns:
            `naive` (worst Harrell gap) and `tau`.
        """
        everything = numpy.arange(len(cohort.duration))
        gaps = [
            abs(
                concordance.Cindex.harrell(
                    cohort.duration[first],
                    cohort.event[first],
                    cohort.risk[first],
                )
                - concordance.Cindex.harrell(
                    cohort.duration[second],
                    cohort.event[second],
                    cohort.risk[second],
                )
            )
            for first, second in cohort.halves(everything)
        ]
        return {"naive": probe.Interval.finite(max(gaps)), "tau": cohort.moment}


class Horizon(Gap):
    """C28: the group gap in calibration at a horizon, in-house.

    AIF360 gap: AIF360 has no survival calibration, so the per-group
    Kaplan-Meier error at the horizon is scmle's.

    The per-group calibration at a horizon of ml_testing.md section 4.2:
    within each group, the Kaplan-Meier event-free share at the horizon
    (`estimators.Curve`) minus the mean predicted survival there; the gap
    is the absolute difference of the two groups' errors, worst over the
    sensitive columns. The horizon is the `quantile` of the observed event
    times of all rows. The C19 rule compares the groups' event-free shares
    as rates over their rows.

    Attributes:
        quantile: Quantile of the event times used as the horizon, 0.5:
            the median, where both groups still hold rows at risk (the
            horizon the survival calibration test uses).
    """

    name = "fairness_horizon"
    ids = ("C28",)
    citations = ("[66]", "[67]")
    passes = 2.0
    quantile = 0.5
    curves = True

    def score(self, cohort: Cohort, rows: numpy.ndarray) -> float:
        """One group's calibration error at the horizon.

        Args:
            cohort: The cohort.
            rows: The group's positions.

        Returns:
            Kaplan-Meier survival minus mean predicted survival, NaN with
            fewer than `fewest` events.
        """
        event = cohort.event[rows]
        if cohort.predicted is None or event.sum() < self.fewest:
            return float("nan")
        curve = estimators.Curve.estimate(cohort.duration[rows], event)
        observed = float(curve.at([cohort.moment], 1.0)[0])
        return observed - float(numpy.mean(cohort.predicted[rows]))

    def sizes(self, cohort: Cohort) -> dataset.Sizes:
        """The C19 rule on the groups' event-free shares at the horizon.

        Args:
            cohort: The cohort.

        Returns:
            The sizes.
        """
        everything = numpy.arange(len(cohort.duration))
        counts = []
        for first, second in cohort.halves(everything):
            shares = [
                (cohort.duration[rows] > cohort.moment).mean()
                if len(rows)
                else 0
                for rows in (first, second)
            ]
            counts.append(
                (
                    shares[0] * len(first),
                    float(len(first)),
                    shares[1] * len(second),
                    float(len(second)),
                )
            )
        return self.rule().check(counts)

    def report(self, cohort: Cohort) -> Mapping[str, Any]:
        """The horizon.

        Args:
            cohort: The cohort.

        Returns:
            `horizon`.
        """
        return {"horizon": cohort.moment}
