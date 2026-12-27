"""The bootstrap interval of the primary test metric.

`Uncertainty` resamples the evaluation rows (whole groups, time blocks or
rows) and re-scores cached predictions (`caching.Cache`), so a bootstrap of
thousands of resamples predicts once. ROC AUC, PR AUC, RMSE, the label
metrics (accuracy, balanced accuracy, F1, macro F1) and, over whole
queries, the ranking metrics get a studentized (bootstrap-t) interval with
a standard error clustered by unit (`Sample.studentize`); other metrics get the
percentile interval. A series is resampled in circular blocks of the
Politis-White length of the metric's influence series, with the block
shrinkage of the variance undone (`resampling`). Its cost model sizes the
resamples to the time left (`Cost`).
"""

import dataclasses
import logging
import math
from typing import Any
from typing import cast
from typing import ClassVar
from typing import Self

import numpy
import pandas

from scmle.contracts import models
from scmle.contracts import tasks
from scmle.evaluation import caching
from scmle.evaluation import diagnostics
from scmle.evaluation import influence
from scmle.evaluation import resampling

logger = logging.getLogger(__name__)

# Share of the planned resamples that must be scorable for an interval.
# Policy: below half, the percentiles come from a selected set of resamples
# (those that kept every class), so the interval is reported as None.
KEPT = 0.5
# Bootstrap seconds per resample, classification: `RESAMPLE_SECONDS +
# RESAMPLE_ROW_SECONDS * t + RESAMPLE_CLASS_ROW_SECONDS * t * (C - 2)` for
# t evaluation rows and C > 2 classes (the cached predictions make it
# independent of the model and of the feature count). Fitted on the 21
# classification runs described at `diagnostics.MARGIN` (t 250..26,018,
# C 2..8); measured over fitted 0.72..1.35.
RESAMPLE_SECONDS = 5.3e-4
RESAMPLE_ROW_SECONDS = 2.0e-6
RESAMPLE_CLASS_ROW_SECONDS = 3.1e-7
# Regression bootstrap seconds per resample: `REGRESSION_RESAMPLE_SECONDS +
# REGRESSION_RESAMPLE_ROW_SECONDS * t`, fitted on the 10 regression runs
# described there (t 303..4,592); measured over fitted 0.92..1.13.
REGRESSION_RESAMPLE_SECONDS = 3.6e-4
REGRESSION_RESAMPLE_ROW_SECONDS = 3.5e-8


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Resampler:
    """Draws bootstrap resamples that respect the data's dependence.

    Attributes:
        rows: Number of evaluation rows.
        groups: Entity labels, if rows are clustered by entity.
        temporal: Whether to draw contiguous blocks; ignored when `groups`
            is given.
        rng: Source of randomness.
        block: Rows per block; None for `resampling.Block.fixed(rows)`.
    """

    rows: int
    groups: pandas.Series | None
    temporal: bool
    rng: numpy.random.Generator
    block: int | None = None

    def draw(self) -> tuple[numpy.ndarray, numpy.ndarray]:
        """Draws one bootstrap resample.

        Returns:
            Row positions of the resample: whole groups drawn with
            replacement (its length varies with the group sizes), or
            circular blocks (`resampling.Blocks.circle`) truncated to
            `rows`, or `rows` positions drawn with replacement. Beside them,
            the independent unit of each position: each drawn copy of a
            group or block is its own unit, and each drawn row is its own
            unit.
        """
        rows, groups, rng = self.rows, self.groups, self.rng
        if groups is not None:
            members = (
                groups.reset_index(drop=True).groupby(groups.to_numpy()).indices
            )
            labels = list(members)
            drawn = rng.integers(0, len(labels), len(labels))
            parts = [members[labels[i]] for i in drawn]
        elif self.temporal:
            size = (
                resampling.Block.fixed(rows)
                if self.block is None
                else self.block
            )
            return resampling.Blocks(rows=rows, block=min(size, rows)).circle(
                rng
            )
        else:
            return rng.integers(0, rows, rows), numpy.arange(rows)
        positions = numpy.concatenate(parts)
        units = numpy.repeat(numpy.arange(len(parts)), [len(p) for p in parts])
        return positions, units


# Metrics with a closed-form influence, so the interval is studentized.
# Measured with benchmarks/evidence/coverage.py (trials 0..299 per family,
# percentile -> studentized): ROC AUC on 60 groups 265 -> 279 of 300, RMSE
# on 300 rows 281 -> 286, ROC AUC on 300 rows 284 -> 281; over 882 trials
# 816 -> 836, 818 -> 827 and 848 -> 845. The percentile interval missed
# because its spread moves with the estimate; dividing each resample by its
# own standard error removes that. Each such metric is an
# `influence.Influence` subclass, registered in `influence.Influence.registry`
# by name; the ranking metrics, means of per-query scores, are studentized
# when whole queries are resampled (`influence.Queries`).


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Sample:
    """The evaluation rows indexed from zero, with their cached predictions.

    Attributes:
        inputs: The fitted candidate and evaluation data, with the seed and
            the deadline.
        cache: The replay of the candidate's predictions.
        features: The sourced features with the role columns the scorers
            read (`caching.Cache.columns`).
        target: The evaluation target.
        groups: The evaluation groups, None without groups.
    """

    inputs: diagnostics.Input
    cache: caching.Cache
    features: pandas.DataFrame
    target: pandas.Series
    groups: pandas.Series | None

    @classmethod
    def align(cls, inputs: diagnostics.Input) -> Self:
        """Indexes the evaluation rows from zero and caches the predictions.

        Args:
            inputs: The fitted candidate and evaluation data.

        Returns:
            The sample of the candidate's evaluation rows.
        """
        present = [
            name
            for name in caching.Cache.columns(inputs.estimator)
            if name in inputs.features.columns
        ]
        kept = list(dict.fromkeys([*inputs.plan.sourced, *present]))
        features = inputs.features[kept].reset_index(drop=True)
        replay = (
            caching.Regressor
            if inputs.task is tasks.Task.REGRESSION
            else caching.Replay
        )
        return cls(
            inputs=inputs,
            cache=replay(inputs.estimator, features),
            features=features,
            target=inputs.target.reset_index(drop=True),
            groups=None
            if inputs.groups is None
            else inputs.groups.reset_index(drop=True),
        )

    def replay(self) -> models.Estimator:
        """The cache typed as the estimator the scorers expect.

        Returns:
            The cache; scorers only call predict and predict_proba on it.
        """
        return cast("models.Estimator", self.cache)

    @staticmethod
    def studentize(
        name: str,
        values: numpy.ndarray,
        truth: numpy.ndarray,
        units: numpy.ndarray,
    ) -> tuple[float, float] | None:
        """A metric and its standard error clustered by independent unit.

        Args:
            name: Metric name; only those in `influence.Influence.registry`
                are supported.
            values: The first array of `expose`: positive-class scores (ROC
                AUC), predictions (RMSE, the label metrics) or query scores
                (ranking).
            truth: Its second: positive flags (ROC AUC), observed values or
                labels, or row weights (ranking).
            units: Independent unit of each row.

        Returns:
            The metric and `sqrt(K / (K - 1) * sum_k (sum of influences in
            unit k)^2)` over K units; None for an unsupported metric, a
            metric the rows cannot score, or fewer than two units.
        """
        kinds = influence.Influence.registry
        found = kinds[name].measure(values, truth) if name in kinds else None
        labels, codes = numpy.unique(units, return_inverse=True)
        if found is None or len(labels) < 2:  # noqa: PLR2004 -- K - 1 divides
            return None
        count = len(labels)
        sums = numpy.bincount(codes, weights=found[1])
        error = float(numpy.sqrt(count / (count - 1) * (sums**2).sum()))
        return found[0], error

    @staticmethod
    def divide(difference: float, error: float) -> float:
        """A resample's studentized difference.

        Args:
            difference: Resample metric minus the full-sample metric.
            error: The resample's standard error.

        Returns:
            `difference / error`; with a zero error, 0.0 for no difference
            and a signed infinity otherwise (which leaves the percentile
            interval).
        """
        if error > 0:
            return difference / error
        if difference == 0:
            return 0.0
        return float(numpy.copysign(numpy.inf, difference))

    @staticmethod
    def expose(
        replay: caching.Cache,
        target: pandas.Series,
        name: str,
        positive: Any = None,
    ) -> tuple[numpy.ndarray, numpy.ndarray] | None:
        """The cached responses and truth a studentized metric reads.

        Args:
            replay: Cached predictions of the evaluation rows.
            target: Their labels, in the same order.
            name: Metric name.
            positive: The positive class of `f1` and `pr_auc`; None for
                `classes_[1]`.

        Returns:
            Predictions and values for `rmse`; a classifier's predicted and
            true labels for `f1_macro`, `accuracy` and `balanced_accuracy`,
            and its predicted and true positive flags for a binary `f1`;
            positive-class probabilities and positive flags for binary
            `roc_auc` and `pr_auc`; None otherwise (a ranking metric's
            arrays come from `influence.Queries.gather`).
        """
        if name == "rmse":
            return replay.predictions.to_numpy(float), target.to_numpy(float)
        classes = replay.classes_
        binary = classes is not None and len(classes) == 2  # noqa: PLR2004 -- two classes
        if (
            classes is None
            or replay.predictions.ndim > 1
            or name not in influence.Influence.registry
        ):
            return None
        if name in ("roc_auc", "pr_auc"):
            if replay.probabilities is None or not binary:
                return None
            chosen = (
                classes[1]
                if positive is None or name == "roc_auc"
                else positive
            )
            column = list(classes).index(chosen)
            return (
                replay.probabilities.to_numpy()[:, column],
                (target == chosen).to_numpy(),
            )
        if name == "f1" and binary:
            chosen = classes[1] if positive is None else positive
            return (
                (replay.predictions == chosen).to_numpy(),
                (target == chosen).to_numpy(),
            )
        return replay.predictions.to_numpy(), target.to_numpy()

    def anchor(
        self,
    ) -> tuple[
        tuple[numpy.ndarray, numpy.ndarray] | None, tuple[float, float] | None
    ]:
        """The closed-form inputs and full-sample statistic of a bootstrap-t.

        Blocks overlap and the full sample has no blocks to cluster by, so a
        temporal bootstrap keeps the percentile interval (both are None). A
        ranking metric has a closed form only when groups are resampled and
        every query lies within one group (`influence.Queries.nested`), so
        that whole queries are drawn; a bootstrap of rows splits queries.

        Returns:
            `expose`'s arrays (`influence.Queries.gather`'s for a ranking
            metric; None when the metric has no closed form) and
            `studentize`'s full-sample estimate and standard error.
        """
        inputs, target, groups = self.inputs, self.target, self.groups
        name = inputs.metric.name
        exposed = (
            None
            if inputs.temporal
            else influence.Queries.gather(
                inputs, self.cache.predictions, target, groups
            )
            if name in influence.Queries.names
            else self.expose(self.cache, target, name, inputs.positive)
        )
        units = (
            numpy.arange(len(target)) if groups is None else groups.to_numpy()
        )
        centre = (
            None if exposed is None else self.studentize(name, *exposed, units)
        )
        return exposed, centre

    def resample(
        self,
        exposed: tuple[numpy.ndarray, numpy.ndarray] | None,
        centre: tuple[float, float] | None,
        planned: int,
        block: int | None = None,
    ) -> tuple[list[float], list[float], int]:
        """Scores up to `planned` resamples of the evaluation rows.

        The deadline is checked before each resample. A resample with a
        closed form (`exposed`) is studentized; any other is scored by the
        metric (`attempt`), and one the metric cannot score is skipped.

        Args:
            exposed: `anchor`'s closed-form arrays, or None.
            centre: `anchor`'s full-sample statistic, or None.
            planned: The most resamples to draw.
            block: Rows per block of a temporal resample (`Resampler`).

        Returns:
            The metric of each scored resample, the pivot of each
            studentized one, and the number of resamples attempted.
        """
        inputs, target, groups = self.inputs, self.target, self.groups
        replay = self.replay()
        query = getattr(self.cache, "query_column", None)
        scores: list[float] = []
        ratios: list[float] = []
        resampler = Resampler(
            rows=len(target),
            groups=groups,
            temporal=inputs.temporal,
            rng=numpy.random.default_rng(inputs.seed),
            block=block,
        )
        attempted = 0
        for replicate in range(planned):  # noqa: B007
            if inputs.expired():
                break
            picked, units = resampler.draw()
            attempted += 1
            if exposed is not None and centre is not None:
                found = self.studentize(
                    inputs.metric.name,
                    exposed[0][picked],
                    exposed[1][picked],
                    units,
                )
                if found is not None:
                    scores.append(found[0])
                    ratios.append(self.divide(found[0] - centre[0], found[1]))
                continue
            frame = self.features.iloc[picked]
            if groups is not None:
                frame = influence.Queries.separate(frame, query, units)
            score = resampling.Block(inputs=inputs, replay=replay).attempt(
                frame, target.iloc[picked]
            )
            if score is not None:
                scores.append(score)
        return scores, ratios, attempted

    def unit(self) -> str:
        """The resampling unit of the evaluation rows.

        Returns:
            `groups` with groups, else `blocks` for a series, else `rows`.
        """
        if self.groups is not None:
            return "groups"
        return "blocks" if self.inputs.temporal else "rows"


class Cost:
    """Seconds of one bootstrap resample, by task family.

    The base prices a classifier; a subclass registers the tasks it prices
    through `__init_subclass__`, and `of` picks it for an input.

    Attributes:
        inputs: The evaluation data and task.
        kinds: The tasks a subclass prices.
        registry: The subclass of each registered task.
    """

    kinds: ClassVar[tuple[tasks.Task, ...]] = ()
    registry: ClassVar[dict[tasks.Task, type["Cost"]]] = {}

    def __init__(self, inputs: diagnostics.Input) -> None:
        """Keeps the evaluation data.

        Args:
            inputs: The evaluation data and task.
        """
        self.inputs = inputs

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Registers the subclass under each of its tasks.

        Args:
            **kwargs: Passed on to `object.__init_subclass__`.
        """
        super().__init_subclass__(**kwargs)
        for task in cls.kinds:
            Cost.registry[task] = cls

    @classmethod
    def of(cls, inputs: diagnostics.Input) -> "Cost":
        """The cost model of an input's task.

        Args:
            inputs: The evaluation data and task.

        Returns:
            The registered model of the task, else the classifier's.
        """
        return Cost.registry.get(inputs.task, Cost)(inputs)

    def seconds(self) -> float:
        """Predicts the seconds of one resample (upper envelope).

        Returns:
            `diagnostics.MARGIN` times the fitted per-resample cost of a
            classifier for the number of evaluation rows and classes.
        """
        rows = len(self.inputs.features)
        labels = getattr(self.inputs.estimator, "classes_", None)
        classes = 0 if labels is None else len(labels)
        return diagnostics.MARGIN * (
            RESAMPLE_SECONDS
            + RESAMPLE_ROW_SECONDS * rows
            + RESAMPLE_CLASS_ROW_SECONDS * rows * max(classes - 2, 0)
        )


class Regression(Cost):
    """The regression cost model."""

    kinds = (tasks.Task.REGRESSION,)

    def seconds(self) -> float:
        """Predicts the seconds of one resample (upper envelope).

        Returns:
            `diagnostics.MARGIN` times the fitted regression cost for the
            number of evaluation rows.
        """
        return diagnostics.MARGIN * (
            REGRESSION_RESAMPLE_SECONDS
            + REGRESSION_RESAMPLE_ROW_SECONDS * len(self.inputs.features)
        )


class Survival(Cost):
    """The survival cost model: a classifier's plus one timed prediction."""

    kinds = (tasks.Task.SURVIVAL,)

    def seconds(self) -> float:
        """Predicts the seconds of one resample (upper envelope).

        Returns:
            The classifier's cost plus `diagnostics.MARGIN` times one timed
            prediction (`pace`), since survival curves are predicted per
            resample (`caching.Cache`).
        """
        pace = diagnostics.MARGIN * (self.inputs.pace or 0.0)
        return pace + super().seconds()


class Uncertainty(diagnostics.Diagnostic):
    """Bootstrap confidence interval for the primary test metric.

    Resampling follows the independent units of observation: whole groups
    for clustered data, contiguous blocks for temporal data, and rows
    otherwise, so intervals are not falsely narrow. A series is drawn in
    circular blocks of the Politis-White length of the metric's influence
    series (`resampling.Block.choose`), and the interval's half-widths are
    scaled by `resampling.Blocks.widen` and `resampling.Blocks.student`; a
    percentile interval of rows or groups is scaled by the small-sample
    factor of its units (`correct`).
    """

    name = "metric_uncertainty"
    resamples = 2000
    floor = 200
    budget = 4_000_000
    confidence = 95

    def replicates(self, rows: int) -> int:
        """Chooses how many bootstrap resamples to draw.

        Few resamples make the interval ends noisy and the interval too
        narrow (a simulation of ROC AUC on 200 rows covered the true value in
        91 percent of 400 runs with 200 resamples and 92.8 percent with
        2,000), so small evaluation sets get `resamples` and large ones fewer,
        so that the rows scored stay within `budget`.

        Args:
            rows: Number of evaluation rows.

        Returns:
            A count between `floor` and `resamples`.
        """
        affordable = self.budget // max(rows, 1)
        return min(self.resamples, max(self.floor, affordable))

    def estimate(self, inputs: diagnostics.Input) -> float:
        """Predicts the seconds of the full bootstrap.

        Args:
            inputs: The evaluation data, with `pace` when it was timed.

        Returns:
            Two predictions (labels and probabilities, cached once), the
            block length (`lead`) and `replicates` resamples.
        """
        return (
            diagnostics.MARGIN * 2 * (inputs.pace or 0.0)
            + self.lead(inputs)
            + self.replicates(len(inputs.features)) * Cost.of(inputs).seconds()
        )

    def lead(self, inputs: diagnostics.Input) -> float:
        """Predicts the seconds of choosing a temporal block length.

        Args:
            inputs: The evaluation data.

        Returns:
            For an ungrouped series, one scoring per row of the influence
            stretch (`resampling.STRETCH`), each priced as a resample of
            all rows (an upper envelope); 0 otherwise.
        """
        if not inputs.temporal or inputs.groups is not None:
            return 0.0
        rows = min(len(inputs.features), resampling.STRETCH)
        return rows * Cost.of(inputs).seconds()

    def least(self, inputs: diagnostics.Input) -> float:
        """Predicts the seconds of a bootstrap of `floor`.

        Args:
            inputs: The evaluation data, with `pace` when it was timed.

        Returns:
            Two predictions, the block length and `floor` resamples.
        """
        return (
            diagnostics.MARGIN * 2 * (inputs.pace or 0.0)
            + self.lead(inputs)
            + self.floor * Cost.of(inputs).seconds()
        )

    def compute(self, inputs: diagnostics.Input) -> dict[str, Any]:
        """Bootstraps the primary metric on the evaluation rows.

        ROC AUC and PR AUC (binary), RMSE, the label metrics and, over
        whole queries, the ranking metrics (`influence.Influence`), resampled
        by rows or groups, get the studentized (bootstrap-t) interval: each
        resample is scored in closed form (`Sample.studentize`) together
        with its standard error, which is also cheaper than the scorer. Other
        metrics, and temporal blocks, get the percentile interval of the
        scorer's values.

        The number of resamples is `replicates`, cut to what `Cost` says
        fits before the deadline; below `floor` (too few for an interval
        that is not too narrow) the bootstrap is skipped, and the deadline
        is checked again before each resample.

        Args:
            inputs: The fitted candidate and evaluation data.

        Returns:
            The metric name, its point estimate, the interval of `bound`
            widened by `resampling.Blocks.expand` and
            `resampling.Blocks.edge` (key `ci_` plus the confidence; None
            when every resample failed or too few ran), the resampling unit,
            the number of resamples `planned`, the number kept (one that
            fails with a `ValueError`, such as one missing a class, counts
            in `dropped`), the number of evaluation rows and of independent
            units (groups, else rows); for an ungrouped series, its
            `block_length`. Too little time for `floor` gives `skipped`.
        """
        sample = Sample.align(inputs)
        features, target, groups = sample.features, sample.target, sample.groups
        replay = sample.replay()
        metric, positive = inputs.metric, inputs.positive
        estimate = metric.score(replay, features, target, positive)
        exposed, centre = sample.anchor()
        block = resampling.Block(inputs=inputs, replay=replay).choose(
            features, target
        )
        each = Cost.of(inputs).seconds()
        planned = self.replicates(len(target))
        if inputs.deadline is not None:
            planned = min(planned, max(int(inputs.left() // each), 0))
        scores, ratios, attempted = sample.resample(
            exposed, centre, planned if planned >= self.floor else 0, block
        )
        units = int(groups.nunique()) if groups is not None else len(target)
        interval = self.finish(
            (scores, ratios, attempted),
            centre,
            float(estimate),
            (len(target), units, block),
            metric.name,
        )
        report = {
            "metric": metric.name,
            "estimate": float(estimate),
            f"ci_{self.confidence}": interval,
            "resampling_unit": sample.unit(),
            "planned": planned,
            "resamples": len(scores),
            "dropped": attempted - len(scores),
            "evaluation_rows": len(target),
            "independent_units": units,
            **({} if block is None else {"block_length": block}),
        }
        if attempted < self.floor:
            reason = (
                f"time for {attempted} of the minimum {self.floor} resamples"
                f" (about {each:.4f} s each) before the deadline"
            )
            logger.info(
                "bootstrap skipped: %d of %d resamples", attempted, self.floor
            )
            return {**report, **diagnostics.Diagnostic.skipped(reason)}
        return report

    def finish(
        self,
        found: tuple[list[float], list[float], int],
        centre: tuple[float, float] | None,
        estimate: float,
        sizes: tuple[int, int, int | None],
        name: str,
    ) -> list[float] | None:
        """The reported interval from the resamples.

        Args:
            found: `Sample.resample`'s scores, pivots and resamples attempted.
            centre: `Sample.anchor`'s full-sample statistic, or None.
            estimate: The full-sample metric.
            sizes: Evaluation rows, independent units (groups, else rows)
                and rows per block (None unless a series).
            name: Metric name.

        Returns:
            None unless `floor` resamples were attempted and a `KEPT`
            share of them scored; else `bound`, widened for a series
            (`resampling.Blocks.expand`), for a percentile interval of rows or
            groups (`correct`) and at a bound of the metric's range
            (`resampling.Blocks.edge`).
        """
        scores, ratios, attempted = found
        rows, units, block = sizes
        if attempted < self.floor or len(scores) < attempted * KEPT:
            return None
        level = self.confidence
        interval = self.bound(scores, ratios, centre, name)
        interval = resampling.Blocks(rows=rows, block=block).expand(
            interval, estimate, level, name
        )
        if block is None and not self.studentized(ratios, centre):
            interval = self.correct(interval, estimate, units, name)
        return resampling.Blocks(rows=units, block=block).edge(
            interval, estimate, level, name
        )

    def studentized(
        self, ratios: list[float], centre: tuple[float, float] | None
    ) -> bool:
        """Whether `bound` gives the bootstrap-t interval.

        Args:
            ratios: The studentized resamples (`Sample.resample`).
            centre: The full-sample metric and its standard error, or None.

        Returns:
            True when `centre` has a positive error and every ratio is
            finite.
        """
        return (
            centre is not None
            and centre[1] > 0
            and bool(numpy.isfinite(ratios).all())
        )

    def correct(
        self, interval: list[float], estimate: float, units: int, name: str
    ) -> list[float]:
        """Widens a percentile interval of `K` independent units.

        The percentile interval of a mean of `K` resampled units spreads
        as the plug-in standard deviation, `sqrt((K - 1) / K)` of the
        unbiased standard error, and is read against `z` rather than
        `t_(K-1)`; for a smooth metric the same holds to first order. So
        its half-widths are scaled by `sqrt(K / (K - 1)) t_(K-1) / z`
        (`resampling.Blocks.student`). For `K = 15` the unscaled interval covers
        about `P(|t_14| < 1.96 sqrt(14 / 15)) = 0.921`; on the mean of 15
        Beta(5, 2) units (2,000 trials, 1,000 resamples each) it covered
        0.918 unscaled and 0.947 scaled. At `K = 60` groups the factor is
        1.03, at 300 rows 1.005. The bootstrap-t interval needs no factor:
        its pivot quantiles are resampled, and on the same units it
        covered 0.960 alone and 0.971 with the factor.

        Args:
            interval: The percentile interval, low then high.
            estimate: The full-sample metric.
            units: Independent units, groups or rows, `K`.
            name: Metric name, whose `RANGES` entry bounds the result.

        Returns:
            `estimate - c (estimate - low)` and `estimate + c (high -
            estimate)` for that factor `c`, clipped to the metric's
            `RANGES` (unclipped for a metric not listed); `interval`
            itself for fewer than `resampling.LEAST` units.
        """
        if units < resampling.LEAST:
            return interval
        scale = math.sqrt(units / (units - 1)) * resampling.Blocks.student(
            units, self.confidence
        )
        low, high = interval
        floor, ceiling = resampling.RANGES.get(name, (-numpy.inf, numpy.inf))
        return [
            float(max(estimate - scale * (estimate - low), floor)),
            float(min(estimate + scale * (high - estimate), ceiling)),
        ]

    def bound(
        self,
        scores: list[float],
        ratios: list[float],
        centre: tuple[float, float] | None,
        name: str,
    ) -> list[float]:
        """The interval of `confidence` percent from the resamples.

        Args:
            scores: The metric on each kept resample.
            ratios: For a studentized metric, each resample's
                `(score - estimate) / its standard error`; else empty.
            centre: The full-sample metric and its standard error, or None.
            name: Metric name.

        Returns:
            The bootstrap-t interval `estimate - q_high * error, estimate -
            q_low * error` clipped to `resampling.RANGES`, when `centre`
            has a positive error and every ratio is finite; otherwise the
            percentile interval of `scores`.
        """
        tail = (100 - self.confidence) / 2
        low, high = numpy.percentile(scores, [tail, 100 - tail])
        if centre is not None and self.studentized(ratios, centre):
            top, bottom = numpy.percentile(ratios, [100 - tail, tail])
            floor, ceiling = resampling.RANGES[name]
            low = max(centre[0] - top * centre[1], floor)
            high = min(centre[0] - bottom * centre[1], ceiling)
        return [float(low), float(high)]
