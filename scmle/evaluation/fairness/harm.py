"""CM13: whether a fairness mitigation cut its audited gap, and the cost.

`Harm` runs one mitigation of `mitigation` or `training` and compares its
predictions with the candidate's on the same bootstrap resamples, with
the audit classes of `audit` (plan/research/ml_testing.md section 2.3,
CM13): the reduction of the gap the mitigation targets, the accuracy it
cost, and a Holm-corrected test that no other gap got worse.
"""

import functools
import logging
import operator
from typing import ClassVar

import numpy

from scmle.contracts import errors
from scmle.evaluation import diagnostics
from scmle.evaluation.fairness import audit
from scmle.evaluation.fairness import dataset
from scmle.evaluation.fairness import mitigation
from scmle.evaluation.fairness import settings
from scmle.evaluation.holistic import multiplicity
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict

logger = logging.getLogger(__name__)


class Harm(audit.Audit):
    """CM13: whether a mitigation cut its audited gap, and at what cost.

    AIF360 gap: AIF360 compares no mitigated model with its candidate, so
    the paired bootstrap and the Holm test over AIF360's gaps are scmle's;
    every gap and the accuracy are AIF360's.

    Catalogue CM13 [45] [48]: a paired bootstrap over the evaluation rows,
    each resample scoring the candidate's and the mitigated predictions on
    the same rows with the audit classes: the reduction of the target gap
    (before minus after), the accuracy drop (AIF360's `accuracy`, before
    minus after) and the increase of every other gap in `audits`. Each
    other gap's bootstrap p-value of "no increase beyond `harm`" is
    (1 + resamples at or under it) / (1 + resamples), Holm-adjusted
    (`multiplicity.Holm`). Fail when an adjusted p-value is below `alpha`
    (a gap the mitigation did not target got worse), when the reduction's
    upper bound is below zero (the targeted gap rose, whether or not the
    candidate breached its bar), or when the candidate's gap breaches the
    target's bar and the reduction's upper bound is at or below zero;
    unassessable when that reduction's interval covers zero, or when a
    group misses the C19 size of the target gap (an under-powered
    comparison never passes); else pass. The accuracy drop and its interval are
    reported, not gated: the performance floor (A1) governs accuracy.

    Attributes:
        method: The mitigation checked by default, `mitigation.Equalized`
            (cheap and always installed).
        chosen: The mitigation this instance checks: the one the remedy
            stage ran, else `method`.
        audits: The gap family, AIF360's SPD, EOD and EqOddsD audits.
        harm: The tolerated increase, 0.0: the catalogue sets it at the
            increase's own interval half-width, which the bootstrap test
            already demands; a declared margin loosens it.
    """

    name = "mitigation_harm"
    ids = ("CM13",)
    citations = ("[45]", "[48]")
    tasks = diagnostics.BINARY_ONLY
    cost = verdict.Cost.OPTIN
    family = "mitigation"
    passes = 4.0
    units = 2
    method: ClassVar[type[mitigation.Mitigation]] = mitigation.Equalized
    audits: ClassVar[tuple[type[audit.Gap], ...]] = (
        audit.Parity,
        audit.Opportunity,
        audit.Odds,
    )
    harm: ClassVar[float] = 0.0

    def __init__(
        self,
        chosen: mitigation.Mitigation | None = None,
        declared: settings.Settings | None = None,
    ) -> None:
        """Names the mitigation to check and holds the fairness variables.

        Args:
            chosen: The mitigation that ran; None checks a `method`.
            declared: The config's fairness variables; None takes the
                chosen mitigation's (the defaults without one).
        """
        if declared is None and chosen is not None:
            declared = chosen.declared
        super().__init__(declared)
        self.chosen = self.method(self.declared) if chosen is None else chosen

    def vector(
        self,
        gaps: list[audit.Gap],
        before: dataset.Panel,
        after: dataset.Panel,
        positions: numpy.ndarray,
    ) -> numpy.ndarray:
        """The paired differences on some rows.

        Args:
            gaps: The target gap first, then the others.
            before: The candidate's predictions.
            after: The mitigated predictions.
            positions: Zero-based evaluation row positions.

        Returns:
            The reduction of the target gap, the accuracy drop, then the
            increase of each other gap.
        """
        values = [
            gap.worst(gap.vector(after, positions))
            - gap.worst(gap.vector(before, positions))
            for gap in gaps
        ]
        drop = mitigation.Mitigation.accuracy(before.subset(positions))
        drop -= mitigation.Mitigation.accuracy(after.subset(positions))
        return numpy.array([-values[0], drop, *values[1:]], dtype=float)

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Mitigates, then bootstraps the paired differences.

        Args:
            inputs: The candidate and both halves of the rows.

        Returns:
            The verdict on the reduction of the target gap, failing on a
            significant harm to another gap.
        """
        try:
            split, outcome = self.chosen.prepare(inputs)
        except errors.InputError as error:
            # handled: an unassessable verdict that carries the reason
            return self.refuse(str(error))
        cut = self.cutoff(inputs, done=1, planned=2)
        if cut is not None:
            return cut
        gaps = [self.chosen.target(self.declared)]
        gaps += [
            kind(self.declared)
            for kind in self.audits
            if kind is not self.chosen.target
        ]
        before = mitigation.Mitigation.panel(split, None)
        after = mitigation.Mitigation.panel(split, outcome)
        recorder = audit.Recorder(
            functools.partial(self.vector, gaps, before, after),
            operator.itemgetter(0),
        )
        interval = probe.Interval.resample(inputs, recorder)
        threshold = verdict.Floor(name="reduction", value=0.0)
        if interval.truncated or not interval.bounded:
            return self.decide(interval, threshold)
        return self.weigh(inputs, gaps, before, recorder, interval)

    def weigh(
        self,
        inputs: diagnostics.Input,
        gaps: list[audit.Gap],
        before: dataset.Panel,
        recorder: audit.Recorder,
        interval: probe.Interval,
    ) -> verdict.Verdict:
        """Applies the harm test and the reduction rule.

        Args:
            inputs: The evaluation rows.
            gaps: The target gap first, then the others.
            before: The candidate's predictions.
            recorder: The paired differences of every resample.
            interval: The reduction's interval.

        Returns:
            The verdict.
        """
        draws = numpy.array(recorder.draws)
        clear = (draws[:, 2:] <= self.harm).sum(axis=0)
        adjusted = multiplicity.Holm().adjust((1 + clear) / (1 + len(draws)))
        worse = [
            gap.name
            for gap, value in zip(gaps[1:], adjusted, strict=True)
            if value < self.alpha
        ]
        target = gaps[0]
        everything = numpy.arange(len(inputs.target))
        start = target.worst(target.vector(before, everything))
        gapped = target.threshold().breached(start, start)
        tail = (1.0 - probe.LEVEL) / 2.0
        detail = {
            "before": probe.Interval.finite(start),
            "gapped": gapped,
            "worse": ",".join(worse),
            "drop": float(numpy.asarray(recorder.first)[1]),
            "droplow": float(numpy.quantile(draws[:, 1], tail)),
            "drophigh": float(numpy.quantile(draws[:, 1], 1.0 - tail)),
            **{
                gap.name: float(value)
                for gap, value in zip(gaps[1:], adjusted, strict=True)
            },
            **interval.counts(),
        }
        sizes = target.tally(before)
        detail.update(sizes.encode())
        status, reason = self.judge(worse, gapped, interval, sizes)
        logger.debug("probe %s: %s %s", self.name, status, reason)
        return self.issue(
            status,
            statistic=interval.estimate,
            low=interval.low,
            high=interval.high,
            threshold=verdict.Floor(name="reduction", value=0.0),
            reason=reason,
            detail=detail,
        )

    def judge(
        self,
        worse: list[str],
        gapped: bool,
        interval: probe.Interval,
        sizes: dataset.Sizes,
    ) -> tuple[verdict.Status, str]:
        """The status of the harm test and the reduction rule.

        Args:
            worse: The other gaps the Holm test found significantly worse.
            gapped: Whether the candidate's target gap breaches its bar.
            interval: The reduction's interval (bounded).
            sizes: The C19 check of the target gap on the candidate.

        Returns:
            The status and its reason ("" for a pass).
        """
        low, high = float(interval.low or 0.0), float(interval.high or 0.0)
        if worse:
            return (
                verdict.Status.FAIL,
                f"made {', '.join(worse)} significantly worse (Holm)",
            )
        if high < 0.0:
            return verdict.Status.FAIL, "the targeted gap rose significantly"
        if gapped and high <= 0.0:
            return verdict.Status.FAIL, "the targeted gap did not fall"
        if gapped and low <= 0.0:
            return (
                verdict.Status.UNASSESSABLE,
                "the reduction's interval covers zero",
            )
        if not sizes.powered:
            return (
                verdict.Status.UNASSESSABLE,
                sizes.describe(self.power, self.parity),
            )
        return verdict.Status.PASS, ""
