"""Coverage and calibration measured within declared groups and over time.

Split-conformal intervals (`conformal.Regression`) and sets
(`conformal.Classification`) are calibrated on one half of the evaluation
rows and scored on the other, which the model never saw; the tests then
ask what the conformal theorem cannot promise:

* `Marginal` (J9): the covered share of the scored half against the C3
  floor, with its Clopper-Pearson interval and the beta-binomial deficit
  p-value given the calibration size (`coverage.Binomial`).
* `Groupwise` (J10): the same per level of each declared sensitive column,
  with the Holm-corrected slice flags of `coverage.Coverage.stratify`; its
  regions are built at nominal coverage 1 - `alpha` and a group fails when
  its Clopper-Pearson upper bound is below 1 - `alpha` - `slack`, the floor
  of the J10 release gate (`holistic.gates.Intervals`).
* `Intervals` (J8): forecast intervals over time: the beta-binomial
  deficit of the later half's coverage and Christoffersen's independence
  test of its violations, Bonferroni-combined.
* `Calibrated` (J1 per group): ECE_sweep with its consistency p within
  each declared group, Holm-corrected across the groups.
* `Horizon` (J7): survival D-calibration over ten bins with censored rows
  spread, and 1-calibration at the median event time
  (`hazard.Hazard.horizon`).

Groups are named by column and level position (`group[0]`), never by
level, so no category value reaches a verdict.
"""

import abc
from collections.abc import Mapping
import dataclasses
import logging
import math
from typing import Any
from typing import ClassVar
from typing import Self

import numpy
from scipy import special
from scipy import stats

from scmle.contracts import errors
from scmle.contracts import tasks
from scmle.evaluation import conformal
from scmle.evaluation import coverage
from scmle.evaluation import diagnostics
from scmle.evaluation.calibration import hazard
from scmle.evaluation.calibration import sweep
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict
from scmle.evaluation.stress import drift

logger = logging.getLogger(__name__)


class Region(abc.ABC):
    """How one task turns predictions into split-conformal regions.

    Every subclass names the tasks it serves in `kinds`, and defining it
    registers an instance under each.

    Attributes:
        kinds: The tasks the subclass serves.
        registry: An instance of every subclass, by task.
    """

    kinds: ClassVar[frozenset[tasks.Task]]
    registry: ClassVar[dict[tasks.Task, "Region"]] = {}

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Registers an instance of a subclass under each of its tasks.

        Args:
            **kwargs: Passed on to `object.__init_subclass__`.
        """
        super().__init_subclass__(**kwargs)
        for kind in cls.kinds:
            Region.registry[kind] = cls()

    @abc.abstractmethod
    def covered(
        self,
        inputs: diagnostics.Input,
        calibration: numpy.ndarray,
        scored: numpy.ndarray,
        nominal: float,
    ) -> numpy.ndarray:
        """Whether each scored row lies in its split-conformal region.

        Args:
            inputs: The fitted model and its evaluation rows.
            calibration: Positions of the calibration rows.
            scored: Positions of the scored rows.
            nominal: The requested coverage.

        Returns:
            One flag per scored row.

        Raises:
            InputError: With too few calibration rows or labels the model
                does not know.
        """


class Band(Region):
    """Absolute-error intervals around a regression's predictions."""

    kinds = frozenset({tasks.Task.REGRESSION})

    def predictions(self, inputs: diagnostics.Input) -> numpy.ndarray:
        """The point prediction of each evaluation row.

        Args:
            inputs: The fitted model and its evaluation rows.

        Returns:
            One float per row.
        """
        return numpy.asarray(inputs.estimator.predict(inputs.features), float)

    def covered(
        self,
        inputs: diagnostics.Input,
        calibration: numpy.ndarray,
        scored: numpy.ndarray,
        nominal: float,
    ) -> numpy.ndarray:
        """Whether each scored value lies in its interval.

        Args:
            inputs: The fitted model and its evaluation rows.
            calibration: Positions of the calibration rows.
            scored: Positions of the scored rows.
            nominal: The requested coverage.

        Returns:
            One flag per scored row.
        """
        predicted = self.predictions(inputs)
        observed = numpy.asarray(inputs.target, dtype=float)
        calibrator = conformal.Regression.calibrate(
            observed[calibration], predicted[calibration]
        )
        low, high = calibrator.interval(predicted[scored], nominal)
        return (observed[scored] >= low) & (observed[scored] <= high)


class Steps(Band):
    """Intervals around a forecast's first horizon step."""

    kinds = frozenset({tasks.Task.FORECAST})

    def predictions(self, inputs: diagnostics.Input) -> numpy.ndarray:
        """The first-step forecast of each evaluation row.

        Args:
            inputs: The fitted forecaster and its evaluation rows.

        Returns:
            One float per row (the first column of a multi-step forecast).
        """
        forecast = numpy.asarray(
            inputs.estimator.predict(inputs.features), float
        )
        return forecast.reshape(len(forecast), -1)[:, 0]


class Sets(Region):
    """Prediction sets of a classifier (one minus the true class's chance)."""

    kinds = diagnostics.CLASSIFICATION

    def covered(
        self,
        inputs: diagnostics.Input,
        calibration: numpy.ndarray,
        scored: numpy.ndarray,
        nominal: float,
    ) -> numpy.ndarray:
        """Whether each scored row's true class is in its set.

        Args:
            inputs: The fitted classifier and its evaluation rows.
            calibration: Positions of the calibration rows.
            scored: Positions of the scored rows.
            nominal: The requested coverage.

        Returns:
            One flag per scored row.
        """
        matrix = numpy.asarray(inputs.estimator.predict_proba(inputs.features))
        classes = list(inputs.estimator.classes_)
        labels = numpy.asarray(inputs.target)
        calibrator = conformal.Classification.classify(
            list(labels[calibration]), matrix[calibration], classes
        )
        sets = calibrator.sets(matrix[scored], nominal)
        return numpy.array(
            [
                label in members
                for label, members in zip(labels[scored], sets, strict=True)
            ]
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Split:
    """The calibration and scored halves of the evaluation rows.

    Attributes:
        calibration: Positions of the calibration rows.
        scored: Positions of the scored rows.
        flags: Whether each scored row was covered.
    """

    calibration: numpy.ndarray
    scored: numpy.ndarray
    flags: numpy.ndarray

    @classmethod
    def cover(
        cls, inputs: diagnostics.Input, nominal: float, ordered: bool
    ) -> Self:
        """Calibrates on one half of the rows and scores the other.

        Args:
            inputs: The fitted model and its evaluation rows.
            nominal: The requested coverage.
            ordered: Whether to keep row order (earlier half calibrates);
                otherwise the halves are a seeded random split.

        Returns:
            The halves and the covered flags.

        Raises:
            InputError: With too few calibration rows or unknown labels.
        """
        rows = len(inputs.target)
        order = (
            numpy.arange(rows)
            if ordered
            else numpy.random.default_rng(inputs.seed).permutation(rows)
        )
        calibration, scored = order[: rows // 2], order[rows // 2 :]
        flags = Region.registry[inputs.task].covered(
            inputs, calibration, scored, nominal
        )
        return cls(calibration=calibration, scored=scored, flags=flags)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Slice:
    """One group's measured coverage.

    Attributes:
        name: The group, as column and level position.
        coverage: The covered share.
        lower: Its Clopper-Pearson lower bound.
        upper: Its Clopper-Pearson upper bound.
        flagged: Whether the Holm-corrected deficit test flagged it.
    """

    name: str
    coverage: float
    lower: float
    upper: float
    flagged: bool

    @classmethod
    def read(cls, item: Mapping[str, Any]) -> Self:
        """Reads one slice of `coverage.Coverage.stratify`.

        Args:
            item: The slice record.

        Returns:
            The typed slice.
        """
        return cls(
            name=str(item["slice"]),
            coverage=float(item["coverage"]),
            lower=float(item["lower"]),
            upper=float(item["upper"]),
            flagged=bool(item["flagged"]),
        )


class Coverage(probe.Probabilistic):
    """A test of split-conformal coverage on the evaluation rows.

    Attributes:
        nominal: The requested coverage, 0.95 (claim C3's intervals).
        cover: The C3 floor, 0.93 (acceptance.toml `interval_coverage_min`:
            nominal 95 percent intervals allowed two points of shortfall).
    """

    axis = verdict.Axis.CALIBRATION
    cost = verdict.Cost.CHEAP
    family = "coverage"
    nominal: ClassVar[float] = 0.95
    cover: ClassVar[float] = 0.93

    def ordered(self, inputs: diagnostics.Input) -> bool:
        """Whether the earlier half calibrates (else a random half).

        Args:
            inputs: The evaluation data.

        Returns:
            True for temporal rows, where exchangeability is the question.
        """
        return inputs.temporal

    def level(self) -> float:
        """The coverage the conformal regions are built at.

        Returns:
            `nominal`.
        """
        return self.nominal

    def split(
        self, inputs: diagnostics.Input
    ) -> tuple[Split | None, verdict.Verdict | None]:
        """The covered flags, or the refusal when no region can be built.

        Args:
            inputs: The fitted model and its evaluation rows.

        Returns:
            The split and None, or None and an unassessable verdict naming
            the reason.
        """
        level, ordered = self.level(), self.ordered(inputs)
        try:
            return Split.cover(inputs, level, ordered), None
        except errors.InputError as error:
            # handled: returned as an unassessable verdict naming the error
            return None, self.refuse(f"no conformal region: {error}")


class Marginal(Coverage):
    """J9: marginal coverage of split-conformal regions against C3's floor.

    The halves are a seeded random split, or earlier and later halves for
    temporal rows (where exchangeability is the question). The verdict
    fails when the Clopper-Pearson upper bound of the covered share is
    below `cover`; the beta-binomial deficit p-value given the calibration
    size is reported. Cites [189].
    """

    variables = ("cover",)
    name = "coverage_marginal"
    ids = ("J9",)
    citations = ("[189]",)
    tasks = frozenset({*diagnostics.CLASSIFICATION, tasks.Task.REGRESSION})

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Measures the covered share of the scored half.

        Args:
            inputs: The fitted model and its evaluation rows.

        Returns:
            The verdict against `cover`.
        """
        split, refusal = self.split(inputs)
        if split is None:
            return refusal
        hits, rows = int(split.flags.sum()), len(split.flags)
        count = coverage.Binomial(covered=hits, rows=rows)
        detail = {
            "nominal": self.nominal,
            "rows": rows,
            "calibration": len(split.calibration),
            "deficit": count.deficit(self.nominal, len(split.calibration)),
        }
        return self.decide(
            probe.Interval.exact(hits, rows),
            verdict.Floor(name="cover", value=self.cover),
            detail,
        )


class Groupwise(Coverage):
    """J10: split-conformal coverage within each declared group.

    Each level of each sensitive column is a group; a group with fewer
    than `coverage.MIN_SLICE_ROWS` scored rows is listed as below the
    power rule and not tested. The regions are built at nominal coverage
    1 - `alpha` (`level`), and the verdict fails when the worst group's
    Clopper-Pearson upper bound is below 1 - `alpha` - `slack`, the floor
    the J10 release gate holds the same interval to
    (`holistic.gates.Intervals`); the Holm-corrected deficit flags of
    `coverage.Coverage.stratify` are reported. Cites [190], [191] and
    [192].

    Attributes:
        alpha: The nominal miscoverage of the regions, 0.05: the per-test
            size of ml_testing.md section 0, so nominal coverage 0.95, read
            from `assurance.gates.alpha` as the J10 gate reads it.
        slack: Shortfall below nominal a group may show, 0.05
            (ml_testing.md section 3.2, interval coverage gate).
    """

    variables = ("alpha", "slack")
    name = "coverage_groups"
    ids = ("J10",)
    citations = ("[190]", "[191]", "[192]")
    tasks = frozenset({*diagnostics.CLASSIFICATION, tasks.Task.REGRESSION})
    correction = verdict.Correction.HOLM
    alpha: ClassVar[float] = 0.05
    slack: ClassVar[float] = 0.05

    def level(self) -> float:
        """The coverage the regions are built at, the J10 gate's nominal.

        Returns:
            1 - `alpha`.
        """
        return 1.0 - self.alpha

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Measures coverage per declared group.

        Args:
            inputs: The fitted model, its evaluation rows and the
                sensitive columns.

        Returns:
            The verdict on the worst group against `level() - slack`, or
            unassessable without a declared group large enough.
        """
        columns = [c for c in inputs.sensitive if c in inputs.features]
        if not columns:
            return self.refuse("no declared group column")
        split, refusal = self.split(inputs)
        if split is None:
            return refusal
        nominal = self.level()
        measured = coverage.Coverage(covered=split.flags, nominal=nominal)
        slices: list[Slice] = []
        small = 0
        for column in columns:
            values = inputs.features[column].to_numpy()[split.scored]
            levels = {
                level: k for k, level in enumerate(sorted(set(values), key=str))
            }
            names = [f"{column}[{levels[value]}]" for value in values]
            found = measured.stratify(names, calibration=len(split.calibration))
            slices += [Slice.read(item) for item in found["slices"]]
            small += found["skipped"]
        detail = {"nominal": nominal, "slack": self.slack, "small": small}
        if not slices:
            return self.refuse(
                f"every group has fewer than {coverage.MIN_SLICE_ROWS} "
                "scored rows",
                detail,
            )
        worst = min(slices, key=lambda item: item.upper)
        detail |= {
            "worst": worst.name,
            "groups": len(slices),
            "flagged": [item.name for item in slices if item.flagged],
        }
        return self.decide(
            probe.Interval(
                estimate=worst.coverage, low=worst.lower, high=worst.upper
            ),
            verdict.Floor(name="cover", value=nominal - self.slack),
            detail,
        )


class Intervals(Coverage):
    """J8: forecast interval coverage and independence over time.

    The earlier half of the rows (in time order) calibrates a split-
    conformal interval around the first-step forecast; on the later half
    the beta-binomial deficit p-value tests the covered share (Kupiec's
    unconditional test, with the calibration size's own variation
    included) and Christoffersen's likelihood-ratio test the independence
    of violations. The two are Bonferroni-combined and the verdict fails
    when the combined p is below `alpha`. Cites [188].

    Attributes:
        nominal: Requested coverage, 0.90. Derivation: a 200-row later
            half then expects 20 violations, enough transitions for the
            independence test; at 0.95 it would expect 10.
        alpha: Size of the combined test, 0.05 (ml_testing.md section 0).
    """

    name = "coverage_forecast"
    ids = ("J8",)
    citations = ("[188]",)
    tasks = frozenset({tasks.Task.FORECAST})
    nominal: ClassVar[float] = 0.90
    alpha: ClassVar[float] = 0.05

    def ordered(self, inputs: diagnostics.Input) -> bool:  # noqa: ARG002 -- Coverage.ordered
        """Forecast rows are always in time order.

        Args:
            inputs: The evaluation data.

        Returns:
            True.
        """
        return True

    @staticmethod
    def independence(missed: numpy.ndarray) -> float:
        """Christoffersen's likelihood-ratio test of independent violations.

        Args:
            missed: Whether each later row fell outside, in time order.

        Returns:
            The upper chi-square tail (one degree of freedom); 1.0 when
            there are no transitions to test.
        """
        before, after = missed[:-1], missed[1:]
        counts = numpy.array(
            [
                [numpy.sum(~before & ~after), numpy.sum(~before & after)],
                [numpy.sum(before & ~after), numpy.sum(before & after)],
            ],
            dtype=float,
        )
        stay = counts.sum(axis=1)
        if counts.sum() == 0 or (stay == 0).any():
            return 1.0
        rates = counts[:, 1] / stay
        pooled = counts[:, 1].sum() / counts.sum()
        joint = numpy.sum(
            special.xlogy(counts[:, 0], 1 - rates)
            + special.xlogy(counts[:, 1], rates)
        )
        null = special.xlogy(counts[:, 0].sum(), 1 - pooled) + special.xlogy(
            counts[:, 1].sum(), pooled
        )
        return float(stats.chi2.sf(max(0.0, 2.0 * (joint - null)), 1))

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Tests the later half's coverage and its violations' clustering.

        Args:
            inputs: The fitted forecaster and its evaluation rows in time
                order.

        Returns:
            The verdict on the combined p-value against `alpha`.
        """
        split, refusal = self.split(inputs)
        if split is None:
            return refusal
        hits, rows = int(split.flags.sum()), len(split.flags)
        deficit = coverage.Binomial(covered=hits, rows=rows).deficit(
            self.nominal, len(split.calibration)
        )
        clustered = self.independence(~split.flags)
        combined = min(1.0, 2.0 * min(deficit, clustered))
        detail = {
            "nominal": self.nominal,
            "coverage": hits / rows if rows else math.nan,
            "deficit": deficit,
            "independence": clustered,
            "rows": rows,
        }
        return self.decide(
            probe.Interval(estimate=combined, low=combined, high=combined),
            verdict.Floor(name="alpha", value=self.alpha),
            detail,
        )


class Calibrated(sweep.Consistency):
    """J1 within declared groups: ECE_sweep and its consistency p per group.

    Each level of each sensitive column with at least `fewest` rows is
    tested as J1 does (top-label ECE_sweep, bootstrap interval,
    consistency p); the p-values are Holm-adjusted across the groups. The
    verdict reads the group that fails (adjusted p below `alpha` and
    interval above `ece`), else the group with the largest error. Smaller
    groups are counted as below the power rule; a deadline cut in any
    group's redraws is reported as truncated. Calibration intercept and
    slope within groups (C27) belong to the fairness audit. Cites [178]
    and [18].

    Attributes:
        fewest: Rows a group needs, 200. Derivation: a one-sided test at
            `alpha` with power 0.8 against a constant calibration gap of
            0.1 needs n >= ((1.645 + 0.842) * 0.5 / 0.1) ** 2 = 155 rows at
            the worst-case Bernoulli variance 0.25; 200 adds margin for
            the binning.
    """

    name = "calibration_groups"
    ids = ("J1",)
    citations = ("[178]", "[18]")
    tasks = diagnostics.CLASSIFICATION
    family = "calibration-groups"
    correction = verdict.Correction.HOLM
    rowcost = 3e-5
    units = 4
    fewest: ClassVar[int] = 200

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Tests calibration within each declared group.

        Args:
            inputs: A fitted classifier, its evaluation rows and the
                sensitive columns.

        Returns:
            The verdict on the chosen group against `ece` and `alpha`, or
            unassessable without a group large enough.
        """
        columns = [c for c in inputs.sensitive if c in inputs.features]
        if not columns:
            return self.refuse("no declared group column")
        matrix = numpy.asarray(inputs.estimator.predict_proba(inputs.features))
        classes = numpy.asarray(inputs.estimator.classes_)
        top = numpy.asarray(matrix.max(axis=1))
        correct = (classes[matrix.argmax(axis=1)] == inputs.target).to_numpy()
        threshold = verdict.Ceiling(name="ece", value=self.ece)
        groups, small = [], 0
        for column in columns:
            values = inputs.features[column].to_numpy()
            for k, level in enumerate(sorted(set(values), key=str)):
                members = values == level
                if members.sum() < self.fewest:
                    small += 1
                    continue
                groups.append((f"{column}[{k}]", members))
        if not groups:
            return self.refuse(
                f"every group has fewer than {self.fewest} rows",
                {"small": small},
            )
        found = []
        for label, members in groups:
            scores = sweep.Confidence.build(top[members], correct[members])
            interval = probe.Interval.resample(
                inputs,
                lambda positions, mask=members: self.group(
                    top, correct, mask, positions
                ),
            )
            if interval.truncated:
                return self.decide(interval, threshold, {"group": label})
            tested = self.consistency(
                inputs,
                scores.sweep()[1],
                lambda rng, s=scores: s.draw(rng).sweep()[1],
            )
            found.append((label, interval, tested))
        adjusted = drift.Family(pvalues=[item[2][0] for item in found]).holm()
        failing = [
            k
            for k, item in enumerate(found)
            if adjusted[k] < self.alpha
            and item[1].low is not None
            and item[1].low > self.ece
        ]
        chosen = max(
            failing or range(len(found)),
            key=lambda k: found[k][1].estimate or 0.0,
        )
        label, interval, tested = found[chosen]
        detail = {
            "group": label,
            "groups": len(found),
            "small": small,
            "errors": {item[0]: item[1].estimate for item in found},
        }
        done = min(item[2][1] for item in found)
        return self.judge(
            interval,
            (float(adjusted[chosen]), done, tested[2]),
            threshold,
            detail,
        )

    @staticmethod
    def group(
        top: numpy.ndarray,
        correct: numpy.ndarray,
        members: numpy.ndarray,
        positions: numpy.ndarray,
    ) -> float | None:
        """ECE_sweep of one group's rows within a resample.

        Args:
            top: Top-label probability of every evaluation row.
            correct: Whether each row's top label is right.
            members: Whether each row is in the group.
            positions: The resample's row positions.

        Returns:
            The group's ECE_sweep, None when the resample holds too few of
            its rows for two bins.
        """
        picked = positions[members[positions]]
        if len(picked) < 2 * sweep.Confidence.least:
            return None
        return sweep.Confidence.build(top[picked], correct[picked]).sweep()[1]


class Horizon(probe.Probe):
    """J7: survival D-calibration and 1-calibration at the median horizon.

    D-calibration (Haider et al.; ml_testing.md [187]): under a calibrated
    model the predicted survival at each row's event time is uniform, so
    its ten-bin histogram (a censored row's mass spread uniformly below
    its survival at censoring) is tested against uniform by chi-square.
    1-calibration compares predicted and Kaplan-Meier survival at the
    median event time within risk groups (`hazard.Hazard.horizon`). The
    two p-values are Bonferroni-combined and the verdict fails when the
    combined p is below `alpha`.

    Attributes:
        bins: D-calibration bins, 10 ([187]).
        alpha: Size of the combined test, 0.05 (ml_testing.md section 0).
        most: Rows read for D-calibration, 2000: the survival matrix at
            every row's own time is rows squared, 4 million cells here.
    """

    name = "calibration_survival"
    ids = ("J7",)
    axis = verdict.Axis.CALIBRATION
    cost = verdict.Cost.CHEAP
    citations = ("[187]",)
    tasks = frozenset({tasks.Task.SURVIVAL})
    passes = 3.0
    bins: ClassVar[int] = 10
    alpha: ClassVar[float] = 0.05
    most: ClassVar[int] = 2000

    def spread(self, survival: numpy.ndarray, event: numpy.ndarray) -> float:
        """The D-calibration chi-square p-value.

        Args:
            survival: Predicted survival at each row's own time.
            event: Whether each row's event was observed.

        Returns:
            The upper chi-square tail with `bins - 1` degrees of freedom.
        """
        edges = numpy.linspace(0.0, 1.0, self.bins + 1)
        level = numpy.clip(survival, 0.0, 1.0)[:, None]
        low, high = edges[None, :-1], edges[None, 1:]
        inside = ((level >= low) & (level < high)) | (
            (level == 1.0) & (high == 1.0)
        )
        overlap = numpy.clip(numpy.minimum(high, level) - low, 0.0, None)
        censored = numpy.where(
            level > 0, overlap / numpy.maximum(level, 1e-12), low == 0.0
        )
        mass = numpy.where(event[:, None], inside, censored).sum(axis=0)
        expected = len(survival) / self.bins
        statistic = float(numpy.sum((mass - expected) ** 2 / expected))
        return float(stats.chi2.sf(statistic, self.bins - 1))

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Tests the predicted survival curves.

        Args:
            inputs: A fitted survival estimator (`event_column`,
                `predict_survival`) and its evaluation rows; the target is
                the follow-up time.

        Returns:
            The verdict against `alpha`, or unassessable without an event
            column or an observed event.
        """
        column = getattr(inputs.estimator, "event_column", None)
        if column is None or column not in inputs.features:
            return self.refuse("the survival estimator names no event column")
        follow = hazard.Hazard.observe(
            inputs.target, inputs.features[column].to_numpy(dtype=float)
        )
        seen = follow.event.astype(bool)
        if not seen.any():
            return self.refuse("no event observed in the evaluation rows")
        moment = float(numpy.median(follow.duration[seen]))
        curve = numpy.asarray(
            inputs.estimator.predict_survival(inputs.features, [moment])
        )[:, 0]
        check = follow.horizon(curve, moment)
        cut = self.cutoff(inputs, done=1, planned=2)
        if cut is not None:
            return cut
        rows = numpy.random.default_rng(inputs.seed).permutation(
            len(follow.duration)
        )[: self.most]
        own = numpy.diag(
            numpy.asarray(
                inputs.estimator.predict_survival(
                    inputs.features.iloc[rows], follow.duration[rows]
                )
            )
        )
        tests = [self.spread(own, seen[rows])]
        if check.tested:
            tests.append(check.pvalue)
        combined = min(1.0, len(tests) * min(tests))
        detail = {
            "dcalibration": tests[0],
            "horizon": moment,
            "onecalibration": check.pvalue if check.tested else None,
            "error": check.error if check.tested else None,
            "rows": len(rows),
        }
        return self.decide(
            probe.Interval(estimate=combined, low=combined, high=combined),
            verdict.Floor(name="alpha", value=self.alpha),
            detail,
        )
