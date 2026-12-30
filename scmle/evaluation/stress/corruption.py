"""Corruption severities: every corruption type at severities 1, 3 and 5.

Each corruption type is a `Graded` stressor (`robustness.Stressor`) built
from a severity s: missing values completely at random (MCAR), at random
given another column (MAR) and not at random (MNAR, the largest values
blanked) at 10 s percent; Gaussian noise of 0.1 s standard deviations;
units multiplied or divided by 10 ** (0.6 s) (1000 at severity 5); unseen,
remapped and merged categories at 10 s percent; swapped columns at 10 s
percent of rows; and dropped columns, s / 5 of them (ml_testing.md 2.9,
I6). The MCAR, noise and unseen-category types reuse
`robustness.Blanking`, `robustness.Noise` and `robustness.Novelty`.

`Severity` scores the model on each corrupted copy. A model that raises
on one is guarded (loud and fine); one returning non-finite outputs
without raising mis-predicts silently and fails outright. Otherwise the
worst relative drop of the declared types at the gated severity is held
to `fragile`.
"""

import abc
from collections.abc import Callable
import dataclasses
import logging
import math
from typing import Any
from typing import ClassVar
from typing import Self

import numpy
import pandas

from scmle.evaluation import diagnostics
from scmle.evaluation import robustness
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict

logger = logging.getLogger(__name__)


class Graded(robustness.Stressor):
    """A corruption type, built from a severity.

    A subclass that declares `kind` registers under it.

    Attributes:
        kind: The corruption type's report key.
        gated: Whether the type is held to `Severity.fragile` by default.
        registry: Every corruption type, by kind.
    """

    kind: ClassVar[str]
    gated: ClassVar[bool] = False
    registry: ClassVar[dict[str, type["Graded"]]] = {}

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Registers a subclass that declares `kind`.

        Args:
            **kwargs: Passed on to `object.__init_subclass__`.
        """
        super().__init_subclass__(**kwargs)
        if "kind" in vars(cls):
            Graded.registry[cls.kind] = cls

    @classmethod
    @abc.abstractmethod
    def grade(cls, severity: int) -> Self:
        """Builds the corruption at a severity.

        Args:
            severity: 1 (mild) to 5 (severe).

        Returns:
            The stressor.
        """

    @staticmethod
    def blank(
        frame: pandas.DataFrame,
        column: str,
        mask: numpy.ndarray,
        inputs: diagnostics.Input,
    ) -> None:
        """Sets the masked cells of one column to missing, in place.

        Args:
            frame: The copy being corrupted.
            column: The column.
            mask: Which rows to blank.
            inputs: The diagnostic inputs, for the feature plan.
        """
        frame[column] = frame[column].astype(object).where(~mask, numpy.nan)
        if column in inputs.plan.numeric:
            frame[column] = pandas.to_numeric(frame[column])

    @staticmethod
    def numeric(inputs: diagnostics.Input) -> list[str]:
        """The numeric input columns.

        Args:
            inputs: The diagnostic inputs, for the feature plan.

        Returns:
            The numeric columns the pipeline reads from the input.
        """
        sourced = inputs.plan.sourced
        return [c for c in inputs.plan.numeric if c in sourced]


class Mcar(Graded, robustness.Blanking):
    """Cells missing completely at random, 10 s percent of them."""

    kind = "mcar"
    gated = True

    @classmethod
    def grade(cls, severity: int) -> Self:
        """Builds the corruption at a severity.

        Args:
            severity: 1 to 5.

        Returns:
            Blanking of 10 s percent of the cells.
        """
        return cls(0.1 * severity)


class Mar(Graded):
    """Cells missing at random given the next numeric column.

    A column's cells are blanked where the next numeric column (in plan
    order, wrapping round) lies above its 1 - rate quantile.
    """

    kind = "mar"

    def __init__(self, rate: float) -> None:
        """Stores the share of rows blanked per column.

        Args:
            rate: The share.
        """
        self.rate = rate
        self.name = f"mar_{int(rate * 100)}pct"

    @classmethod
    def grade(cls, severity: int) -> Self:
        """Builds the corruption at a severity.

        Args:
            severity: 1 to 5.

        Returns:
            MAR blanking of 10 s percent of the rows per column.
        """
        return cls(0.1 * severity)

    def corrupt(
        self,
        features: pandas.DataFrame,
        inputs: diagnostics.Input,
        rng: numpy.random.Generator,  # noqa: ARG002 -- Stressor.corrupt
    ) -> pandas.DataFrame:
        """Blanks each numeric column where its neighbour column is high.

        Args:
            features: The evaluation features (not modified).
            inputs: The diagnostic inputs, for the feature plan.
            rng: Unused: the mask follows the data.

        Returns:
            The corrupted copy (unchanged with fewer than two numeric
            columns).
        """
        damaged = features.copy()
        columns = self.numeric(inputs)
        if len(columns) < 2:  # noqa: PLR2004 -- a driver and a victim
            return damaged
        for place, column in enumerate(columns):
            driver = pandas.to_numeric(features[columns[place - 1]])
            mask = (driver > driver.quantile(1.0 - self.rate)).to_numpy()
            self.blank(damaged, column, mask, inputs)
        return damaged


class Mnar(Graded):
    """Cells missing not at random: each numeric column's largest values."""

    kind = "mnar"

    def __init__(self, rate: float) -> None:
        """Stores the share of rows blanked per column.

        Args:
            rate: The share.
        """
        self.rate = rate
        self.name = f"mnar_{int(rate * 100)}pct"

    @classmethod
    def grade(cls, severity: int) -> Self:
        """Builds the corruption at a severity.

        Args:
            severity: 1 to 5.

        Returns:
            Self-masking of the top 10 s percent of each numeric column.
        """
        return cls(0.1 * severity)

    def corrupt(
        self,
        features: pandas.DataFrame,
        inputs: diagnostics.Input,
        rng: numpy.random.Generator,  # noqa: ARG002 -- Stressor.corrupt
    ) -> pandas.DataFrame:
        """Blanks each numeric column above its 1 - rate quantile.

        Args:
            features: The evaluation features (not modified).
            inputs: The diagnostic inputs, for the feature plan.
            rng: Unused: the mask follows the data.

        Returns:
            The corrupted copy.
        """
        damaged = features.copy()
        for column in self.numeric(inputs):
            values = pandas.to_numeric(features[column])
            mask = (values > values.quantile(1.0 - self.rate)).to_numpy()
            self.blank(damaged, column, mask, inputs)
        return damaged


class Gaussian(Graded, robustness.Noise):
    """Gaussian noise of 0.1 s standard deviations on numeric columns."""

    kind = "noise"
    gated = True

    @classmethod
    def grade(cls, severity: int) -> Self:
        """Builds the corruption at a severity.

        Args:
            severity: 1 to 5.

        Returns:
            Noise of 0.1 s of each column's standard deviation.
        """
        return cls(0.1 * severity)


class Units(Graded):
    """Every numeric column multiplied by 10 ** (0.6 s): a unit change."""

    kind = "units"
    sign: ClassVar[float] = 1.0

    def __init__(self, factor: float) -> None:
        """Stores the multiplier.

        Args:
            factor: What every numeric value is multiplied by.
        """
        self.factor = factor
        self.name = f"{self.kind}_x{factor:.3g}"

    @classmethod
    def grade(cls, severity: int) -> Self:
        """Builds the corruption at a severity.

        Args:
            severity: 1 to 5.

        Returns:
            Multiplication by 10 ** (0.6 s sign): about 4, 63 and 1000.
        """
        return cls(10.0 ** (0.6 * severity * cls.sign))

    def corrupt(
        self,
        features: pandas.DataFrame,
        inputs: diagnostics.Input,
        rng: numpy.random.Generator,  # noqa: ARG002 -- Stressor.corrupt
    ) -> pandas.DataFrame:
        """Multiplies the numeric input columns.

        Args:
            features: The evaluation features (not modified).
            inputs: The diagnostic inputs, for the feature plan.
            rng: Unused: the change is deterministic.

        Returns:
            The corrupted copy.
        """
        damaged = features.copy()
        for column in self.numeric(inputs):
            damaged[column] = pandas.to_numeric(features[column]) * self.factor
        return damaged


class Shrink(Units):
    """Every numeric column divided by 10 ** (0.6 s) (x0.001 at s = 5)."""

    kind = "shrink"
    sign = -1.0


class Unseen(Graded, robustness.Novelty):
    """Categorical cells replaced by a level never trained on."""

    kind = "unseen"
    gated = True

    @classmethod
    def grade(cls, severity: int) -> Self:
        """Builds the corruption at a severity.

        Args:
            severity: 1 to 5.

        Returns:
            Unseen levels in 10 s percent of categorical cells.
        """
        return cls(0.1 * severity)


class Remap(Graded):
    """Categorical cells replaced by another level of the same column."""

    kind = "remap"

    def __init__(self, rate: float) -> None:
        """Stores the share of cells replaced.

        Args:
            rate: The share.
        """
        self.rate = rate
        self.name = f"{self.kind}_{int(rate * 100)}pct"

    @classmethod
    def grade(cls, severity: int) -> Self:
        """Builds the corruption at a severity.

        Args:
            severity: 1 to 5.

        Returns:
            Replacement in 10 s percent of categorical cells.
        """
        return cls(0.1 * severity)

    def replacement(
        self, values: pandas.Series, rng: numpy.random.Generator
    ) -> numpy.ndarray:
        """The level each cell would take.

        Args:
            values: One categorical column.
            rng: Source of randomness.

        Returns:
            A level of the column drawn at random for every row.
        """
        levels = values.dropna().unique()
        if not len(levels):
            return values.to_numpy(dtype=object)
        return levels[rng.integers(0, len(levels), len(values))]

    def corrupt(
        self,
        features: pandas.DataFrame,
        inputs: diagnostics.Input,
        rng: numpy.random.Generator,
    ) -> pandas.DataFrame:
        """Overwrites random categorical cells.

        Args:
            features: The evaluation features (not modified).
            inputs: The diagnostic inputs, for the feature plan.
            rng: Source of randomness.

        Returns:
            The corrupted copy.
        """
        damaged = features.copy()
        for column in inputs.plan.categorical:
            mask = rng.random(len(damaged)) < self.rate
            other = self.replacement(features[column], rng)
            damaged[column] = numpy.where(
                mask, other, features[column].to_numpy(dtype=object)
            )
        return damaged


class Merge(Remap):
    """Categorical cells replaced by the column's most frequent level."""

    kind = "merge"

    def replacement(
        self,
        values: pandas.Series,
        rng: numpy.random.Generator,  # noqa: ARG002 -- Remap.replacement
    ) -> numpy.ndarray:
        """The most frequent level, for every row.

        Args:
            values: One categorical column.
            rng: Unused: the mode is fixed.

        Returns:
            The column's mode repeated (the column itself when empty).
        """
        mode = values.mode(dropna=True)
        if mode.empty:
            return values.to_numpy(dtype=object)
        return numpy.full(len(values), mode.iloc[0], dtype=object)


class Swap(Graded):
    """Values of neighbouring numeric columns swapped on a share of rows."""

    kind = "swap"

    def __init__(self, rate: float) -> None:
        """Stores the share of rows swapped.

        Args:
            rate: The share.
        """
        self.rate = rate
        self.name = f"{self.kind}_{int(rate * 100)}pct"

    @classmethod
    def grade(cls, severity: int) -> Self:
        """Builds the corruption at a severity.

        Args:
            severity: 1 to 5.

        Returns:
            Swaps on 10 s percent of rows.
        """
        return cls(0.1 * severity)

    def corrupt(
        self,
        features: pandas.DataFrame,
        inputs: diagnostics.Input,
        rng: numpy.random.Generator,
    ) -> pandas.DataFrame:
        """Swaps each numeric column with the next on random rows.

        Args:
            features: The evaluation features (not modified).
            inputs: The diagnostic inputs, for the feature plan.
            rng: Source of randomness.

        Returns:
            The corrupted copy (unchanged with fewer than two numeric
            columns).
        """
        damaged = features.copy()
        columns = self.numeric(inputs)
        for first, second in zip(columns[::2], columns[1::2], strict=False):
            mask = rng.random(len(damaged)) < self.rate
            left = pandas.to_numeric(features[first]).to_numpy(float)
            right = pandas.to_numeric(features[second]).to_numpy(float)
            damaged[first] = numpy.where(mask, right, left)
            damaged[second] = numpy.where(mask, left, right)
        return damaged


class Drop(Graded):
    """Whole input columns missing: s / 5 of them, chosen at random."""

    kind = "drop"

    def __init__(self, share: float) -> None:
        """Stores the share of input columns dropped.

        Args:
            share: The share (rounded up to whole columns).
        """
        self.share = share
        self.name = f"{self.kind}_{int(share * 100)}pct"

    @classmethod
    def grade(cls, severity: int) -> Self:
        """Builds the corruption at a severity.

        Args:
            severity: 1 to 5.

        Returns:
            Dropping s / 5 of the input columns.
        """
        return cls(severity / 5.0)

    def corrupt(
        self,
        features: pandas.DataFrame,
        inputs: diagnostics.Input,
        rng: numpy.random.Generator,
    ) -> pandas.DataFrame:
        """Blanks every cell of randomly chosen input columns.

        Args:
            features: The evaluation features (not modified).
            inputs: The diagnostic inputs, for the feature plan.
            rng: Source of randomness.

        Returns:
            The corrupted copy.
        """
        damaged = features.copy()
        columns = [c for c in inputs.plan.sourced if c in features]
        count = math.ceil(self.share * len(columns))
        mask = numpy.ones(len(damaged), dtype=bool)
        for column in rng.permutation(columns)[:count]:
            self.blank(damaged, str(column), mask, inputs)
        return damaged


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Grid:
    """The cells of the corruption grid as they are scored.

    Attributes:
        table: Per type and severity, the relative drop or the outcome
            label (`inapplicable`, `refused`, `silent`).
        scored: The relative drop of every scored cell.
        silent: The silently mis-predicted cells, as `type@severity`.
    """

    table: dict[str, dict[str, float | str]]
    scored: dict[tuple[str, int], float]
    silent: list[str]

    def record(
        self, kind: str, severity: int, drop: float | None, label: str
    ) -> None:
        """Adds one cell.

        Args:
            kind: The corruption type.
            severity: The severity.
            drop: The relative drop, None when not scored.
            label: The outcome label.
        """
        cells = self.table.setdefault(kind, {})
        cells[str(severity)] = label if drop is None else drop
        if drop is not None:
            self.scored[kind, severity] = drop
        if label == "silent":
            self.silent.append(f"{kind}@{severity}")


class Severity(probe.Probe):
    """I6: the model under every corruption type at severities 1, 3 and 5.

    Each type (`Graded.registry`) at each of `severities` corrupts a copy
    of the evaluation rows; the model either refuses it (raises: guarded,
    recorded), returns non-finite outputs without raising (silent
    mis-prediction: fails outright), or is scored, giving the relative
    drop of the primary metric from its clean score. The verdict holds the
    worst drop among the declared types at severity `gate` to `fragile`;
    every other cell is reported, never dropped. A type with no column to
    act on is recorded as inapplicable; `detail["silent"]` counts the silent
    `cells` (the I6 gate's key). Cites [174], [175], [176] and [1].

    Attributes:
        severities: The severities run, (1, 3, 5) (ml_testing.md 2.9: the
            cheap grid on a test sample).
        gate: The severity the declared types are held at, 1: the mildest
            grid point (10% missing, 0.1 SD noise, 10% unseen levels),
            which the standard scenarios of `robustness.Robustness` also
            hold to `fragile`; severe grid points degrade every model and
            are reported, not gated.
        fragile: Ceiling on a declared type's relative drop, 0.10
            (`robustness.FRAGILE_DROP`, ml_testing.md 3.2).
        silent: Ceiling on the silently mis-predicted cells, 0 (any one
            fails outright, ml_testing.md 2.9).
    """

    name = "corruption_severity"
    ids = ("I6",)
    axis = verdict.Axis.SHIFT
    cost = verdict.Cost.CHEAP
    citations = ("[174]", "[175]", "[176]", "[1]")
    passes = 70.0
    units = 35
    severities: ClassVar[tuple[int, ...]] = (1, 3, 5)
    gate: ClassVar[int] = 1
    fragile: ClassVar[float] = robustness.FRAGILE_DROP
    silent: ClassVar[float] = 0.0

    def __init__(self, declared: tuple[str, ...] | None = None) -> None:
        """Chooses the corruption types held to `fragile`.

        Args:
            declared: Kinds of `Graded.registry` to gate; None gates the
                types marked `gated` (MCAR, noise, unseen categories).
        """
        self.declared = declared or tuple(
            kind for kind, member in Graded.registry.items() if member.gated
        )

    def outcome(
        self,
        inputs: diagnostics.Input,
        stressor: robustness.Stressor,
        clean: float,
        rng: numpy.random.Generator,
    ) -> tuple[float | None, str]:
        """Scores the model on one corrupted copy.

        Args:
            inputs: The fitted model and its evaluation rows.
            stressor: The corruption.
            clean: The clean score.
            rng: Source of randomness.

        Returns:
            The relative drop (positive is worse) and `scored`, or None
            and `inapplicable`, `refused` (the model raised) or `silent`
            (non-finite outputs).
        """
        corrupted = stressor.corrupt(inputs.features, inputs, rng)
        if corrupted.equals(inputs.features):
            return None, "inapplicable"
        estimator = inputs.estimator
        outputs = self.attempt(
            stressor,
            lambda: [
                numpy.asarray(estimator.predict(corrupted)),
                *self.probabilities(estimator, corrupted),
            ],
        )
        if outputs is None:
            return None, "refused"
        numeric = [
            o for o in outputs if numpy.issubdtype(o.dtype, numpy.number)
        ]
        if any(not numpy.isfinite(o).all() for o in numeric):
            return None, "silent"
        score = self.attempt(
            stressor,
            lambda: float(
                inputs.metric.score(
                    estimator, corrupted, inputs.target, inputs.positive
                )
            ),
        )
        if score is None:
            return None, "refused"
        if not math.isfinite(score):
            return None, "silent"
        loss = clean - score if inputs.metric.maximize else score - clean
        return (float(loss / abs(clean)) if clean else 0.0), "scored"

    @staticmethod
    def probabilities(estimator: Any, frame: pandas.DataFrame) -> list[Any]:
        """The model's probabilities of the rows, when it has them.

        Args:
            estimator: The fitted model.
            frame: The rows.

        Returns:
            One array, or none for a model without `predict_proba`.
        """
        if not hasattr(estimator, "predict_proba"):
            return []
        return [numpy.asarray(estimator.predict_proba(frame))]

    def attempt(
        self, stressor: robustness.Stressor, call: Callable[[], Any]
    ) -> Any:
        """Runs a call on corrupted rows, reading a raise as a refusal.

        Args:
            stressor: The corruption, for the log.
            call: The prediction or scoring call.

        Returns:
            What the call returned, or None when it raised.
        """
        try:
            return call()
        except Exception as error:  # noqa: BLE001 # handled: a refusal is the guard working
            logger.debug(
                "%s: the model refused %s (%s)",
                self.name,
                stressor.name,
                type(error).__name__,
            )
            return None

    def run(
        self, inputs: diagnostics.Input, clean: float
    ) -> tuple[Grid, verdict.Verdict | None]:
        """Scores every corruption type at every severity.

        Args:
            inputs: The fitted model and its evaluation rows.
            clean: The clean score.

        Returns:
            The cells, and a truncated verdict when the deadline came
            between cells (else None).
        """
        rng = numpy.random.default_rng(inputs.seed)
        units = [
            (kind, severity)
            for kind in Graded.registry
            for severity in self.severities
        ]
        grid = Grid(table={}, scored={}, silent=[])
        for done, (kind, severity) in enumerate(units):
            cut = self.cutoff(
                inputs,
                done=done,
                planned=len(units),
                detail={"table": grid.table},
            )
            if cut is not None:
                return grid, cut
            stressor = Graded.registry[kind].grade(severity)
            drop, label = self.outcome(inputs, stressor, clean, rng)
            grid.record(kind, severity, drop, label)
        return grid, None

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Runs the corruption grid and decides it.

        Args:
            inputs: The fitted model and its evaluation rows.

        Returns:
            Fail on any silent cell; else the worst declared drop at
            `gate` against `fragile`; unassessable when no declared type
            could be scored there.
        """
        estimator, features = inputs.estimator, inputs.features
        clean = float(
            inputs.metric.score(
                estimator, features, inputs.target, inputs.positive
            )
        )
        grid, cut = self.run(inputs, clean)
        if cut is not None:
            return cut
        count = len(grid.silent)
        detail = {
            "metric": inputs.metric.name,
            "clean": clean,
            "declared": list(self.declared),
            "table": grid.table,
            "silent": count,
            "cells": grid.silent,
        }
        if count:
            return self.decide(
                probe.Interval(estimate=count, low=count, high=count),
                verdict.Ceiling(name="silent", value=self.silent),
                detail,
            )
        drops = {
            kind: grid.scored[kind, self.gate]
            for kind in self.declared
            if (kind, self.gate) in grid.scored
        }
        if not drops:
            return self.refuse(
                "no declared corruption could be scored at severity "
                f"{self.gate}",
                detail,
            )
        worst = max(drops, key=drops.__getitem__)
        detail["worst"] = worst
        return self.decide(
            probe.Interval(
                estimate=drops[worst], low=drops[worst], high=drops[worst]
            ),
            verdict.Ceiling(name="fragile", value=self.fragile),
            detail,
        )
