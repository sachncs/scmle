"""The base class of every holistic test, and the helpers they share.

A holistic test is a `Probe`: a `diagnostics.Diagnostic` whose `compute`
returns the encoded `verdict.Verdict` mapping, so the existing
`pipeline.suite.Suite` runs it unchanged. A concrete subclass declares its
catalogue ids (plan/research/ml_testing.md section 2), axis, cost class,
citations and task coverage, and implements `assess`. Declaring `ids` in
the class body registers it in `Probe.registry` under each id; the coverage
matrix reads that registry.

The shared helpers keep every builder from writing its own:

- `Interval.resample` resamples the evaluation rows with
  `bootstrap.Resampler` (whole groups, circular blocks for a series, or
  rows, as the primary-metric bootstrap does) and applies a statistic to
  each resample's row positions, checking the deadline before each.
- `Interval.exact` is the Clopper-Pearson interval of a count
  (`coverage.Binomial`).
- `Probe.decide` turns an interval and a named threshold into a verdict;
  `Probe.cutoff` and `Probe.truncate` report a deadline cut as `truncated`,
  never silently; `Probe.refuse` reports a test the data cannot decide.
"""

import abc
from collections.abc import Callable
from collections.abc import Mapping
import dataclasses
import io
import logging
import math
from typing import Any
from typing import ClassVar

import joblib
import numpy

from scmle.contracts import errors
from scmle.contracts import records
from scmle.evaluation import bootstrap
from scmle.evaluation import coverage
from scmle.evaluation import diagnostics
from scmle.evaluation.holistic import verdict

logger = logging.getLogger(__name__)

# Confidence level of every interval. Derivation: one minus the per-test
# size `alpha` = 0.05 of ml_testing.md section 0.
LEVEL = 0.95
# Bootstrap resamples planned. Derivation: each 2.5% tail of a 0.95
# percentile interval then holds 10 resamples, and the Monte Carlo standard
# deviation of a tail share is sqrt(0.025 * 0.975 / 400) = 0.008, so an
# endpoint's realised tail lies within 0.025 +/- 0.016 (two deviations),
# while one AIF360 metric call per resample stays inside a cheap budget.
RESAMPLES = 400
# Fewest scorable resamples for a percentile interval. Derivation: at level
# 0.95 each tail is 2.5% wide, so 40 resamples are the fewest that put one
# resample in each tail.
FEWEST = 40
# The low false-positive operating point of the membership attacks (G1, G6)
# and of the privacy release gate. Derivation: ml_testing.md section 2.7
# sets `fpr` in {1e-2, 1e-3}; 1e-2 is resolved by 300 non-members (3 / f),
# which the default suite has, while 1e-3 needs 3000.
FPR = 0.01
# Multiple of the achieved false-positive rate the TPR's Clopper-Pearson
# lower bound may not exceed, read by the membership probes and the privacy
# release gate alike. Derivation: section 3.2, "TPR@1% CP lower bound > 10
# x FPR": an attack that finds members ten times as often as it accuses
# non-members leaks beyond chance.
MULTIPLE = 10.0
# The smallest per-unit personal-data hit rate the PII scan (G20) and the
# identifiers release gate must flag. Derivation: ml_testing.md section 2.7
# (G20) plants personal data in 1% of rows, and section 3.2 sets `pii` =
# 0.01; the scan derives its sample size from it (`pii.Scan.size`).
PII = 0.01
# Upper bound on the share of clean cells (no personal data) the in-house
# recognizers misread as personal. Derivation: measured by
# tests/unit/test_privacy_pii.py::TestClean on a generated corpus of 22
# clean column kinds (integers, decimals, prices, percentages, dates, times,
# versions, postcodes, product and order codes, hex digests, UUIDs,
# coordinates, phrases and more), 4000 cells each: no kind had a hit, so
# the worst kind's two-sided 95% Clopper-Pearson upper bound is
# 1 - 0.025^(1/4000) = 0.000922, rounded up. Four-part version numbers
# read as IPv4 addresses, a systematic false hit no rate covers; the test
# keeps that limitation visible.
CLEAN = 0.00093
# Ceiling on a unit's hit-rate lower bound that the scan and the gate both
# hold. Derivation: any ceiling at or above `CLEAN` keeps a clean unit's
# false alarm under alpha / 2 (its Clopper-Pearson lower bound exceeds its
# true rate that rarely), and the further the ceiling sits below `PII`,
# the fewer cells flag a unit at `PII` (a ceiling at `PII` itself never
# could: the lower bound lies below the rate). The midpoint of [`CLEAN`,
# `PII`] splits that margin evenly, leaving room for real columns that
# misread more often than the generated corpus: 0.005465.
NOISE = (CLEAN + PII) / 2.0


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Interval:
    """A statistic with its interval and how many resamples made it.

    Attributes:
        estimate: The statistic on all rows, None when it is undefined.
        low: Lower bound, None when too few resamples were scorable.
        high: Upper bound, None likewise.
        planned: Resamples planned (0 for an exact interval).
        attempted: Resamples drawn before the deadline.
        kept: Resamples the statistic could score.
    """

    estimate: float | None
    low: float | None = None
    high: float | None = None
    planned: int = 0
    attempted: int = 0
    kept: int = 0

    @property
    def truncated(self) -> bool:
        """Whether the deadline stopped the resampling early.

        Returns:
            True when fewer resamples were drawn than planned.
        """
        return self.attempted < self.planned

    @property
    def bounded(self) -> bool:
        """Whether there is an estimate and both bounds.

        Returns:
            True when `estimate`, `low` and `high` are all set.
        """
        return None not in (self.estimate, self.low, self.high)

    def counts(self) -> dict[str, int]:
        """The resample counts, for a verdict's detail.

        Returns:
            `planned`, `attempted` and `kept`; empty for an exact interval.
        """
        if self.planned == 0:
            return {}
        return {
            "planned": self.planned,
            "attempted": self.attempted,
            "kept": self.kept,
        }

    @classmethod
    def resample(
        cls,
        inputs: diagnostics.Input,
        statistic: Callable[[numpy.ndarray], float | None],
        *,
        planned: int = RESAMPLES,
        level: float = LEVEL,
    ) -> "Interval":
        """Percentile bootstrap interval of a statistic of evaluation rows.

        Resamples whole groups when `inputs.groups` is set, circular blocks
        when `inputs.temporal`, else rows (`bootstrap.Resampler`), seeded by
        `inputs.seed`. The deadline is checked before each resample.

        Args:
            inputs: The evaluation data, with groups, temporal flag, seed
                and deadline.
            statistic: Maps zero-based positions of evaluation rows (with
                repeats) to the statistic, or None (or a non-finite value)
                when a resample cannot score it, such as a resample missing
                a group. It is called on all positions for the estimate.
            planned: Resamples to plan.
            level: Confidence level.

        Returns:
            The estimate and the percentile interval; the bounds are None
            when fewer than `FEWEST` resamples, or fewer than
            `bootstrap.KEPT` of those drawn, were scorable.
        """
        rows = len(inputs.target)
        estimate = cls.finite(statistic(numpy.arange(rows)))
        groups = inputs.groups
        resampler = bootstrap.Resampler(
            rows=rows,
            groups=None if groups is None else groups.reset_index(drop=True),
            temporal=inputs.temporal,
            rng=numpy.random.default_rng(inputs.seed),
        )
        scores: list[float] = []
        attempted = 0
        while attempted < planned and not inputs.expired():
            positions = resampler.draw()[0]
            attempted += 1
            score = cls.finite(statistic(positions))
            if score is not None:
                scores.append(score)
        enough = len(scores) >= max(
            FEWEST, math.ceil(bootstrap.KEPT * attempted)
        )
        low = high = None
        if estimate is not None and enough:
            tail = (1.0 - level) / 2.0
            low = float(numpy.quantile(scores, tail))
            high = float(numpy.quantile(scores, 1.0 - tail))
        return cls(
            estimate=estimate,
            low=low,
            high=high,
            planned=planned,
            attempted=attempted,
            kept=len(scores),
        )

    @classmethod
    def exact(
        cls, successes: int, trials: int, level: float = LEVEL
    ) -> "Interval":
        """Clopper-Pearson interval of a proportion.

        Args:
            successes: The count.
            trials: Out of this many.
            level: Confidence level.

        Returns:
            The share and its exact two-sided interval
            (`coverage.Binomial`); the estimate is None (and the interval
            (0, 1)) when there are no trials.
        """
        low, high = coverage.Binomial(covered=successes, rows=trials).interval(
            level=level
        )
        share = successes / trials if trials else None
        return cls(estimate=share, low=low, high=high)

    @staticmethod
    def finite(value: float | None) -> float | None:
        """A statistic as a float, None when undefined or not finite.

        Args:
            value: What a statistic returned.

        Returns:
            The float, or None.
        """
        if value is None:
            return None
        number = float(value)
        return number if math.isfinite(number) else None


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Stored:
    """A fitted model as a bundle stores it.

    Attributes:
        estimator: The fitted model.
    """

    estimator: Any

    def reload(self) -> Any:
        """The model read back from the bytes a bundle stores it as.

        The one deserialisation of the holistic probes (A7 compares the
        stored path with the native model, H23 re-scores counterfactuals
        with the deployed copy). It is a round trip: the bytes are dumped
        into an empty in-process buffer here and never leave the process,
        so `scmle.security.deserialisation` lists it as `roundtrip`.

        Returns:
            The copy, loaded from the joblib bytes of the model.
        """
        buffer = io.BytesIO()
        joblib.dump(self.estimator, buffer)
        buffer.seek(0)
        return joblib.load(buffer)  # nosec B301 -- bytes dumped just above


class Probe(diagnostics.Diagnostic):
    """One holistic test: a diagnostic that ends in a `verdict.Verdict`.

    A subclass that declares `ids` in its own body is concrete and is
    registered under each id; an intermediate base that does not declare
    them is not. Every threshold a subclass holds is a named ClassVar with
    its derivation in the class docstring.

    Attributes:
        ids: Catalogue ids the test implements (for example ("C1",)).
        axis: The axis of the holistic matrix.
        cost: The cost class.
        citations: Reference numbers in ml_testing.md, as "[n]".
        family: The multiplicity family ("" when the test stands alone).
        correction: The correction applied across the family.
        registry: Every concrete subclass, by catalogue id.
    """

    ids: ClassVar[tuple[str, ...]]
    axis: ClassVar[verdict.Axis]
    cost: ClassVar[verdict.Cost]
    citations: ClassVar[tuple[str, ...]]
    family: ClassVar[str] = ""
    correction: ClassVar[verdict.Correction] = verdict.Correction.NONE
    registry: ClassVar[dict[str, list[type["Probe"]]]] = {}

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Registers a subclass that declares `ids`, under each of them.

        A subclass defined again (a module reloaded) replaces its earlier
        entry rather than being listed twice.

        Args:
            **kwargs: Passed on to `Diagnostic.__init_subclass__`.

        Raises:
            ConfigError: When a concrete subclass lacks a name, ids, an
                axis, a cost class or citations.
        """
        super().__init_subclass__(**kwargs)
        if "ids" not in vars(cls):
            return
        cls.check()
        label = f"{cls.__module__}.{cls.__qualname__}"
        for name in cls.ids:
            kept = [
                member
                for member in Probe.registry.get(name, [])
                if f"{member.__module__}.{member.__qualname__}" != label
            ]
            Probe.registry[name] = [*kept, cls]
        logger.debug("registered probe %s under %s", label, cls.ids)

    @classmethod
    def check(cls) -> None:
        """Checks a concrete subclass's declarations.

        Raises:
            ConfigError: When the name, ids, axis, cost class or citations
                are missing or of the wrong kind.
        """
        kinds = {"name": str, "axis": verdict.Axis, "cost": verdict.Cost}
        problems = [
            key
            for key, kind in kinds.items()
            if not isinstance(getattr(cls, key, None), kind)
        ]
        problems += [k for k in ("ids", "citations") if not getattr(cls, k, ())]
        if problems:
            logger.debug("refused: probe %s lacks %s", cls.__name__, problems)
            raise errors.ConfigError(
                f"probe {cls.__name__} must declare {', '.join(problems)}"
            )

    @abc.abstractmethod
    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Runs the test on a task it covers, inside its deadline.

        Args:
            inputs: The fitted candidate and evaluation data.

        Returns:
            The verdict.
        """

    def compute(self, inputs: diagnostics.Input) -> records.Layout:
        """Runs the test and encodes its verdict for the Suite.

        A task outside `tasks` is unassessable; a deadline that leaves no
        time for the smallest useful report (`starts`) is skipped.

        Args:
            inputs: The fitted candidate and evaluation data.

        Returns:
            The encoded verdict (`verdict.Verdict.encode`).
        """
        if inputs.task not in self.tasks:
            found = self.refuse(
                f"no method is defined for the {inputs.task.value} task"
            )
        elif not self.starts(inputs):
            found = self.issue(
                verdict.Status.SKIPPED,
                reason=f"budget: needs about {self.least(inputs):.2f} s, "
                f"{max(inputs.left(), 0.0):.2f} s left",
            )
        else:
            found = self.assess(inputs)
        logger.info("probe %s %s: %s", self.name, self.ids, found.status)
        return found.encode()

    def issue(
        self,
        status: verdict.Status,
        *,
        statistic: float | None = None,
        low: float | None = None,
        high: float | None = None,
        threshold: verdict.Threshold | None = None,
        reason: str = "",
        detail: Mapping[str, object] | None = None,
    ) -> verdict.Verdict:
        """Builds a verdict carrying this test's declarations.

        Args:
            status: The outcome.
            statistic: The deciding statistic.
            low: Lower interval bound.
            high: Upper interval bound.
            threshold: The named bar.
            reason: Why it is not a plain pass or fail.
            detail: Test-specific numbers (no row values or levels).

        Returns:
            The verdict, with the ids, axis, cost, family, correction and
            citations of the class.
        """
        return verdict.Verdict(
            status=status,
            ids=self.ids,
            axis=self.axis,
            cost=self.cost,
            statistic=statistic,
            low=low,
            high=high,
            threshold=threshold,
            family=self.family,
            correction=self.correction,
            citations=self.citations,
            reason=reason,
            detail=dict(detail or {}),
        )

    def refuse(
        self, reason: str, detail: Mapping[str, object] | None = None
    ) -> verdict.Verdict:
        """Builds the verdict of a test the data or setup cannot decide.

        Args:
            reason: The named reason (a group under the power rule, a task
                with no method, a missing dependency).
            detail: Test-specific numbers.

        Returns:
            An unassessable verdict.
        """
        logger.debug("probe %s unassessable: %s", self.name, reason)
        return self.issue(
            verdict.Status.UNASSESSABLE, reason=reason, detail=detail
        )

    def truncate(
        self,
        *,
        done: int,
        planned: int,
        statistic: float | None = None,
        low: float | None = None,
        high: float | None = None,
        threshold: verdict.Threshold | None = None,
        detail: Mapping[str, object] | None = None,
    ) -> verdict.Verdict:
        """Builds the verdict of a test the deadline cut short.

        Args:
            done: Units of work finished.
            planned: Units of work planned.
            statistic: The partial statistic, if any.
            low: Its partial lower bound.
            high: Its partial upper bound.
            threshold: The named bar.
            detail: Test-specific numbers.

        Returns:
            A truncated verdict whose reason names the units done.
        """
        logger.info(
            "probe %s truncated after %d of %d units", self.name, done, planned
        )
        return self.issue(
            verdict.Status.TRUNCATED,
            statistic=statistic,
            low=low,
            high=high,
            threshold=threshold,
            reason=f"deadline reached after {done} of {planned} units",
            detail={**(detail or {}), "done": done, "planned": planned},
        )

    def cutoff(
        self,
        inputs: diagnostics.Input,
        *,
        done: int,
        planned: int,
        statistic: float | None = None,
        detail: Mapping[str, object] | None = None,
    ) -> verdict.Verdict | None:
        """Checks the deadline between units of work.

        Args:
            inputs: The evaluation data, with its deadline.
            done: Units of work finished.
            planned: Units of work planned.
            statistic: The partial statistic, if any.
            detail: Test-specific numbers.

        Returns:
            A truncated verdict when the deadline has passed, else None.
        """
        if not inputs.expired():
            return None
        return self.truncate(
            done=done, planned=planned, statistic=statistic, detail=detail
        )

    def decide(
        self,
        interval: Interval,
        threshold: verdict.Threshold,
        detail: Mapping[str, object] | None = None,
    ) -> verdict.Verdict:
        """Holds an interval to a named threshold.

        Args:
            interval: The statistic and its interval (bootstrap or exact;
                for a deterministic check, low = high = the statistic).
            threshold: The bar and its failing side.
            detail: Test-specific numbers; the resample counts are added.

        Returns:
            Truncated when the deadline cut the resampling (with the
            partial reading in `detail` when there are bounds);
            unassessable when the interval has no bounds otherwise; else
            fail when the threshold is breached, pass otherwise.
        """
        merged = {**(detail or {}), **interval.counts()}
        low, high = interval.low, interval.high
        breached = None
        if (
            interval.estimate is not None
            and low is not None
            and high is not None
        ):
            breached = threshold.breached(low, high)
        if interval.truncated:
            if breached is not None:
                merged["partial"] = "fail" if breached else "pass"
            return self.truncate(
                done=interval.attempted,
                planned=interval.planned,
                statistic=interval.estimate,
                low=low,
                high=high,
                threshold=threshold,
                detail=merged,
            )
        if breached is None:
            return self.refuse(
                f"too few scorable resamples ({interval.kept} of "
                f"{interval.attempted}) for an interval",
                merged,
            )
        return self.issue(
            verdict.Status.FAIL if breached else verdict.Status.PASS,
            statistic=interval.estimate,
            low=low,
            high=high,
            threshold=threshold,
            detail=merged,
        )


class Probabilistic(Probe):
    """The intermediate base of tests that read class probabilities.

    It declares no ids. On a classification task, a model without
    `predict_proba` is refused by name before the test runs, rather than
    failing inside it; other tasks run as `Probe.compute` runs them.
    """

    def compute(self, inputs: diagnostics.Input) -> records.Layout:
        """Refuses a classifier without probabilities, else runs the test.

        Args:
            inputs: The fitted candidate and evaluation data.

        Returns:
            The encoded verdict.
        """
        lacking = not hasattr(inputs.estimator, "predict_proba")
        if lacking and inputs.task in self.tasks & diagnostics.CLASSIFICATION:
            logger.debug("probe %s refused: no predict_proba", self.name)
            reason = "the classifier gives no class probabilities"
            return self.refuse(reason).encode()
        return super().compute(inputs)
