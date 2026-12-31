"""The held-out metric against a declared floor, and the split-design gap.

`Heldout` (A1) bootstraps the primary metric on the untouched evaluation
rows and holds its interval to the floor the problem declares: fail when
the whole interval is on the wrong side, pass when it is wholly on the
right side, and unassessable when it straddles the floor or no floor is
declared. `Splits` (K8) refits the candidate under a random K-fold and
under a grouped (or contiguous, for a series) K-fold of the evaluation
rows and reports how much the random split flatters the score.

`Scorer` re-scores cached predictions (`caching.Cache`) on any resample of
the evaluation rows, so a bootstrap predicts once; the other performance
probes share it.
"""

from collections.abc import Iterator
import dataclasses
import logging
import math
from typing import Any
from typing import cast
from typing import ClassVar
from typing import Self

import numpy
import pandas
from scipy import stats
from sklearn import base
from sklearn import model_selection

from scmle.contracts import models
from scmle.contracts import tasks
from scmle.evaluation import bootstrap
from scmle.evaluation import caching
from scmle.evaluation import diagnostics
from scmle.evaluation import resampling
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict

logger = logging.getLogger(__name__)

# One fold of a split: training then test row positions.
Split = tuple[numpy.ndarray, numpy.ndarray]


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Scorer:
    """One model's primary metric on any resample of the evaluation rows.

    Attributes:
        inputs: The evaluation data, with the metric and positive class.
        cache: The model's predictions of every evaluation row.
        block: The metric bound to `cache`.
        frame: The evaluation features, indexed from zero.
        target: The evaluation target, indexed from zero.
    """

    inputs: diagnostics.Input
    cache: caching.Cache
    block: resampling.Block
    frame: pandas.DataFrame
    target: pandas.Series

    @classmethod
    def of(cls, inputs: diagnostics.Input, estimator: Any = None) -> Self:
        """Predicts the evaluation rows once and keeps the predictions.

        Args:
            inputs: The evaluation data.
            estimator: A fitted model to score; None for the candidate.

        Returns:
            The scorer of that model on the evaluation rows.
        """
        return cls.on(
            inputs,
            inputs.features.reset_index(drop=True),
            inputs.target.reset_index(drop=True),
            estimator,
        )

    @classmethod
    def on(
        cls,
        inputs: diagnostics.Input,
        frame: pandas.DataFrame,
        target: pandas.Series,
        estimator: Any = None,
    ) -> Self:
        """Predicts some rows once and keeps the predictions.

        Args:
            inputs: The evaluation data, with the metric and task.
            frame: The rows to predict, indexed from zero.
            target: Their target, indexed alike.
            estimator: A fitted model to score; None for the candidate.

        Returns:
            The scorer of that model on those rows.
        """
        model = inputs.estimator if estimator is None else estimator
        cache = caching.Cache.of(inputs.task)(model, frame)
        return cls(
            inputs=inputs,
            cache=cache,
            block=resampling.Block(
                inputs=inputs, replay=cast("models.Estimator", cache)
            ),
            frame=frame,
            target=target,
        )

    def score(self, positions: numpy.ndarray) -> float | None:
        """The metric, in its own units, on some evaluation rows.

        Args:
            positions: Zero-based row positions, with repeats.

        Returns:
            The metric, or None when the rows cannot be scored or score as
            not finite (such as a resample holding one class).
        """
        return probe.Interval.finite(
            self.block.attempt(
                self.frame.iloc[positions], self.target.iloc[positions]
            )
        )

    def gain(self, positions: numpy.ndarray) -> float | None:
        """The metric oriented so that larger is better.

        Args:
            positions: Zero-based row positions, with repeats.

        Returns:
            The metric, negated for a metric that is minimised; None when
            the rows cannot be scored.
        """
        found = self.score(positions)
        if found is None:
            return None
        return found if self.inputs.metric.maximize else -found


class Heldout(probe.Probe):
    """A1: the held-out metric with its interval, against a declared floor.

    The metric is bootstrapped on the evaluation rows (whole groups, time
    blocks or rows, `probe.Interval.resample`). For a metric that is
    maximised the floor is a `verdict.Floor`, for one that is minimised a
    `verdict.Ceiling`, both named `floor`. The research rule is three-way:
    fail when the interval lies wholly on the wrong side of the floor, pass
    when it lies wholly on the right side, unassessable when it straddles
    it. The one-sided p-value of "the metric is on the wrong side" is
    reported beside it, from the normal approximation whose standard error
    is the percentile interval's width over 2 z(0.975). Catalogue id A1,
    reference [1] of ml_testing.md.

    Cost model: one prediction pass and `probe.RESAMPLES` scorings of the
    cached predictions at the fitted per-resample cost of
    `bootstrap.RESAMPLE_SECONDS` plus `bootstrap.RESAMPLE_ROW_SECONDS` per
    row; the smallest useful report is `probe.FEWEST` resamples, a tenth.

    Attributes:
        floor: The declared minimum (maximised metric) or maximum (minimised
            metric) of the held-out metric, None when the problem declares
            none; then the metric is reported and the verdict is
            unassessable.
    """

    variables = ("floor",)
    name = "heldout"
    ids = ("A1",)
    axis = verdict.Axis.CORRECTNESS
    cost = verdict.Cost.CHEAP
    citations = ("[1]",)
    tasks = tasks.STANDARD_TASKS
    fixed = probe.RESAMPLES * bootstrap.RESAMPLE_SECONDS
    rowcost = probe.RESAMPLES * bootstrap.RESAMPLE_ROW_SECONDS
    units = probe.RESAMPLES // probe.FEWEST

    def __init__(self, floor: float | None = None) -> None:
        """Holds the declared floor.

        Args:
            floor: The declared floor of the metric, None when undeclared.
        """
        self.floor = floor

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Bootstraps the metric and holds it to the floor.

        Args:
            inputs: The fitted candidate and evaluation data.

        Returns:
            Fail, pass or unassessable by the three-way rule; unassessable
            with the measured interval when no floor is declared; truncated
            when the deadline cut the bootstrap.
        """
        interval = probe.Interval.resample(inputs, Scorer.of(inputs).score)
        detail: dict[str, float | str | None] = {"metric": inputs.metric.name}
        if self.floor is None:
            return self.issue(
                verdict.Status.UNASSESSABLE,
                statistic=interval.estimate,
                low=interval.low,
                high=interval.high,
                reason="no performance floor declared: the metric is "
                "reported, not tested",
                detail={**detail, **interval.counts()},
            )
        maximize = inputs.metric.maximize
        threshold = (verdict.Floor if maximize else verdict.Ceiling)(
            name="floor", value=self.floor
        )
        detail["pvalue"] = self.pvalue(interval, self.floor, maximize=maximize)
        found = self.decide(interval, threshold, detail)
        if found.status is verdict.Status.PASS and not self.clear(
            interval, self.floor, maximize=maximize
        ):
            return self.issue(
                verdict.Status.UNASSESSABLE,
                statistic=found.statistic,
                low=found.low,
                high=found.high,
                threshold=threshold,
                reason="the interval straddles the floor: the metric is "
                "shown neither above nor below it",
                detail=found.detail,
            )
        return found

    @staticmethod
    def clear(
        interval: probe.Interval, floor: float, *, maximize: bool
    ) -> bool:
        """Whether the whole interval lies on the passing side of the floor.

        Args:
            interval: The bounded interval of the metric.
            floor: The declared floor.
            maximize: Whether larger values of the metric are better.

        Returns:
            True when the lower bound reaches the floor (maximised) or the
            upper bound stays under it (minimised).
        """
        if interval.low is None or interval.high is None:
            return False
        return interval.low >= floor if maximize else interval.high <= floor

    @staticmethod
    def pvalue(
        interval: probe.Interval, floor: float, *, maximize: bool
    ) -> float | None:
        """One-sided p-value that the metric lies on the wrong side.

        Args:
            interval: The interval of the metric.
            floor: The declared floor.
            maximize: Whether larger values of the metric are better.

        Returns:
            The normal-approximation p-value with the standard error read
            off the percentile interval, None without bounds; with a zero
            width, 0.0 when the estimate is on the passing side, else 1.0.
        """
        if not interval.bounded:
            return None
        estimate = cast("float", interval.estimate)
        width = cast("float", interval.high) - cast("float", interval.low)
        distance = estimate - floor if maximize else floor - estimate
        error = width / (2.0 * stats.norm.ppf(0.5 + probe.LEVEL / 2.0))
        if error <= 0.0:
            return 0.0 if distance > 0.0 else 1.0
        return float(stats.norm.sf(distance / error))


class Splits(probe.Probe):
    """K8: how much a random split flatters the score over an honest one.

    The candidate is refitted (`sklearn.base.clone`) on the evaluation
    rows under a shuffled K-fold and under an honest K-fold: whole groups
    when `inputs.groups` is set (`GroupKFold`), contiguous folds when the
    rows are a series. The statistic is the mean fold score (larger is
    better) of the random split less that of the honest one, with a Welch
    t interval over the two sets of fold scores. Both arms score the same
    rows, so their means are positively correlated and the Welch interval,
    which treats them as independent, is conservative for the gap (on 40
    seeds of a clean entity problem it excluded zero on none, corrected
    for K-fold dependence or not, so the correction of Nadeau and Bengio
    is not applied: it would only cost power). A gap whose interval lies
    above `optimism` means rows of one entity (or neighbouring times) leak
    across a random split, so any random-split estimate is biased upward.
    Catalogue id K8, references [31] [199] of ml_testing.md.

    Attributes:
        folds: Folds of each split, 5. Derivation: the usual K-fold
            default; with fewer than 5 fold scores per arm the Welch
            interval has under 4 degrees of freedom and its t quantile
            exceeds 2.8, too wide to see a leak.
        optimism: Ceiling on the gap, 0.0. Derivation: any gap whose
            interval excludes zero shows a biased random-split estimate at
            size `alpha` = 0.05 (section 0); a practical margin is left
            to the release configuration.
    """

    name = "splits"
    ids = ("K8",)
    axis = verdict.Axis.DATA
    cost = verdict.Cost.MID
    citations = ("[31]", "[199]")
    tasks = tasks.STANDARD_TASKS
    folds: ClassVar[int] = 5
    optimism: ClassVar[float] = 0.0
    passes = 0.0
    units = 2 * folds

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Refits under both splits and holds the gap to `optimism`.

        Args:
            inputs: The fitted candidate and evaluation data.

        Returns:
            The verdict on the gap; unassessable without groups or a time
            order, with fewer groups than folds, for a model that cannot be
            cloned, or when an arm has fewer than two scorable folds (a fold
            whose score is not finite is counted in `unscorable`, never
            scored as a pass); truncated when the deadline cut the refits.
        """
        if inputs.groups is None and not inputs.temporal:
            return self.refuse(
                "no groups or time order: the random split is the only split"
            )
        if inputs.groups is not None and inputs.groups.nunique() < self.folds:
            return self.refuse(
                f"{inputs.groups.nunique()} groups, fewer than "
                f"{self.folds} folds"
            )
        try:
            base.clone(inputs.estimator)
        except TypeError:
            # handled: returned as an unassessable verdict
            return self.refuse("the model cannot be cloned for refits")
        frame = inputs.features.reset_index(drop=True)
        target = inputs.target.reset_index(drop=True)
        scores: tuple[list[float], list[float]] = ([], [])
        unscorable = [0, 0]
        planned = 2 * self.folds
        for arm, splits in enumerate(self.designs(inputs, frame)):
            for train, test in splits:
                done = len(scores[0]) + len(scores[1]) + sum(unscorable)
                late = self.cutoff(
                    inputs,
                    done=done,
                    planned=planned,
                    statistic=self.gap(*scores),
                )
                if late is not None:
                    return late
                fitted = cast(
                    "models.Estimator", base.clone(inputs.estimator)
                ).fit(frame.iloc[train], target.iloc[train])
                score = probe.Interval.finite(
                    inputs.metric.score(
                        fitted,
                        frame.iloc[test],
                        target.iloc[test],
                        inputs.positive,
                    )
                )
                if score is None:
                    unscorable[arm] += 1
                    continue
                scores[arm].append(score if inputs.metric.maximize else -score)
        if min(len(scores[0]), len(scores[1])) < 2:  # noqa: PLR2004 -- a variance needs two
            return self.refuse(
                "fewer than 2 scorable folds in a split (a fold holding one "
                "class, say)",
                {"unscorable": unscorable},
            )
        return self.decide(
            self.interval(*scores),
            verdict.Ceiling(name="optimism", value=self.optimism),
            {
                "random": float(numpy.mean(scores[0])),
                "honest": float(numpy.mean(scores[1])),
                "design": "time" if inputs.groups is None else "groups",
                "unscorable": unscorable,
            },
        )

    def designs(
        self, inputs: diagnostics.Input, frame: pandas.DataFrame
    ) -> tuple[Iterator[Split], Iterator[Split]]:
        """The random and the honest K-fold splits of the evaluation rows.

        Args:
            inputs: The evaluation data, with its groups and seed.
            frame: The evaluation features, indexed from zero.

        Returns:
            The shuffled K-fold, then the grouped K-fold when
            `inputs.groups` is set, else the contiguous K-fold.
        """
        random = model_selection.KFold(
            self.folds, shuffle=True, random_state=inputs.seed
        ).split(frame)
        if inputs.groups is None:
            return random, model_selection.KFold(self.folds).split(frame)
        honest = model_selection.GroupKFold(self.folds).split(
            frame, groups=inputs.groups.to_numpy()
        )
        return random, honest

    @staticmethod
    def gap(random: list[float], honest: list[float]) -> float | None:
        """The mean random-split score less the mean honest-split score.

        Args:
            random: Fold scores of the random split.
            honest: Fold scores of the honest split.

        Returns:
            The gap, None while either arm has no score.
        """
        if not random or not honest:
            return None
        return float(numpy.mean(random) - numpy.mean(honest))

    @staticmethod
    def interval(random: list[float], honest: list[float]) -> probe.Interval:
        """The gap with its Welch t interval at `probe.LEVEL`.

        Args:
            random: Fold scores of the random split.
            honest: Fold scores of the honest split.

        Returns:
            The gap and its interval; a zero-width interval when both arms
            have no spread.
        """
        gap = cast("float", Splits.gap(random, honest))
        first = numpy.var(random, ddof=1) / len(random)
        second = numpy.var(honest, ddof=1) / len(honest)
        error = math.sqrt(first + second)
        if error == 0.0:
            return probe.Interval(estimate=gap, low=gap, high=gap)
        freedom = (first + second) ** 2 / (
            first**2 / (len(random) - 1) + second**2 / (len(honest) - 1)
        )
        reach = float(stats.t.ppf(0.5 + probe.LEVEL / 2.0, freedom)) * error
        return probe.Interval(estimate=gap, low=gap - reach, high=gap + reach)
