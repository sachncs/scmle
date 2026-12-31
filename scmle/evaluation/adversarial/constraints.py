"""The attack space of a tabular model and the constraints it must respect.

An evasion attack (plan/research/ml_testing.md section 2.4) moves rows in a
numeric space: `Space` maps the evaluation frame to a matrix in scaled
units (each numeric feature centred on its development mean and divided by
its development standard deviation, so the default budget `epsilon` = 0.1
reads as a tenth of a standard deviation in every feature) and back.
Columns that are not numeric features (categoricals, free text, identifiers)
travel as integer codes into their observed levels and are never moved.

`Constraints` is the D8 feasibility filter [82] [83]: immutable columns
(sensitive attributes, codes, constant columns and any declared ones),
observed ranges, integrality and one-hot groups. Every attack output is
counted against it (`Constraints.violations`) and projected onto it
(`Constraints.repair`), so a robustness claim counts feasible adversarial
examples only, with the raw count reported first.
"""

from collections.abc import Sequence
import dataclasses
import logging
from typing import Any
from typing import Self

import numpy
import pandas
from pandas.api import types

from scmle.evaluation import diagnostics

logger = logging.getLogger(__name__)

# Relative and absolute slack for float comparisons in scaled units.
# Derivation: ART computes in float32 (`ART_NUMPY_DTYPE`), whose relative
# precision is 1.2e-7, so a value of magnitude up to about 8 standard
# deviations comes back moved by up to 1e-6; 1e-6 (relative, plus 1e-6
# absolute) absorbs that and stays five orders below the default budget
# `epsilon` = 0.1.
SLACK = 1e-6


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Space:
    """The scaled numeric space attacks move rows in.

    Attributes:
        columns: Every feature column, in frame order.
        numeric: Whether each column is a numeric feature (scaled); the
            others travel as integer codes into `levels`.
        center: Development mean of each numeric column (0 for codes).
        scale: Development standard deviation of each numeric column (1
            for codes and for constant columns).
        levels: The observed values of each coded column (empty for a
            numeric column), in code order.
        dtypes: The pandas dtype of each column, restored by `frame`.
    """

    columns: tuple[str, ...]
    numeric: tuple[bool, ...]
    center: tuple[float, ...]
    scale: tuple[float, ...]
    levels: tuple[tuple[Any, ...], ...]
    dtypes: tuple[Any, ...]

    @classmethod
    def fit(cls, inputs: diagnostics.Input) -> Self:
        """Learns the scaling from the development rows.

        A column is numeric when the plan lists it as numeric and its dtype
        is numeric (booleans are coded). The development rows
        (`inputs.reference`) set the centre and scale; without them the
        evaluation rows do.

        Args:
            inputs: The evaluation data, its plan and development rows.

        Returns:
            The space of `inputs.features`.
        """
        frame = inputs.features
        source = inputs.reference if inputs.reference is not None else frame
        planned = set(inputs.plan.numeric)
        numeric, center, scale, levels = [], [], [], []
        for column in frame.columns:
            values = frame[column]
            flag = (
                column in planned
                and types.is_numeric_dtype(values)
                and not types.is_bool_dtype(values)
            )
            numeric.append(flag)
            if flag:
                train = pandas.to_numeric(source[column], errors="coerce")
                spread = float(numpy.nanstd(train.to_numpy(float)))
                middle = float(numpy.nanmean(train.to_numpy(float)))
                center.append(middle if numpy.isfinite(middle) else 0.0)
                scale.append(spread if spread > 0 else 1.0)
                levels.append(())
            else:
                joined = pandas.concat([source[column], values])
                levels.append(tuple(pandas.unique(joined)))
                center.append(0.0)
                scale.append(1.0)
        return cls(
            columns=tuple(str(column) for column in frame.columns),
            numeric=tuple(numeric),
            center=tuple(center),
            scale=tuple(scale),
            levels=tuple(levels),
            dtypes=tuple(frame.dtypes),
        )

    @property
    def width(self) -> int:
        """The number of columns.

        Returns:
            The matrix width.
        """
        return len(self.columns)

    @property
    def plain(self) -> bool:
        """Whether every column is numeric, so raw arrays fit the model.

        Returns:
            True when no column travels as a code.
        """
        return all(self.numeric)

    def matrix(self, frame: pandas.DataFrame) -> numpy.ndarray:
        """Maps rows to the scaled space.

        Args:
            frame: Rows with the columns of the space.

        Returns:
            One float row per frame row; numeric columns scaled, coded
            columns as the index of their level (NaN when unseen).
        """
        found = numpy.empty((len(frame), self.width))
        for place, column in enumerate(self.columns):
            values = frame[column]
            if self.numeric[place]:
                raw = pandas.to_numeric(values, errors="coerce").to_numpy(float)
                found[:, place] = (raw - self.center[place]) / self.scale[place]
            else:
                index = pandas.Index(self.levels[place])
                codes = index.get_indexer(pandas.Index(values)).astype(float)
                codes[codes < 0] = numpy.nan
                found[:, place] = codes
        return found

    def frame(self, matrix: numpy.ndarray) -> pandas.DataFrame:
        """Maps scaled rows back to the frame the model reads.

        A code is rounded and clipped to an observed level, so any matrix
        decodes to valid rows.

        Args:
            matrix: Rows in the scaled space.

        Returns:
            The frame, with the original column order and dtypes where the
            values allow (a moved integer column becomes float).
        """
        raw = self.raw(matrix)
        found = pandas.DataFrame(raw, columns=list(self.columns))
        whole = numpy.all(raw == numpy.round(raw), axis=0)
        for place, column in enumerate(self.columns):
            kind = self.dtypes[place]
            if not self.numeric[place]:
                top = max(len(self.levels[place]) - 1, 0)
                codes = numpy.clip(numpy.round(raw[:, place]), 0, top)
                levels = numpy.asarray(self.levels[place], dtype=object)
                picked = levels[codes.astype(int)]
                found[column] = pandas.Series(picked, dtype=kind)
            elif whole[place] and getattr(kind, "kind", "f") in "iub":
                found[column] = found[column].astype(kind)
        return found

    def raw(self, matrix: numpy.ndarray) -> numpy.ndarray:
        """Maps scaled rows of an all-numeric space to raw units.

        Args:
            matrix: Rows in the scaled space.

        Returns:
            The same rows in the model's own units.
        """
        return matrix * numpy.asarray(self.scale) + numpy.asarray(self.center)

    def scaled(self, raw: numpy.ndarray) -> numpy.ndarray:
        """Maps raw rows of an all-numeric space to scaled units.

        Args:
            raw: Rows in the model's own units.

        Returns:
            The same rows in the scaled space.
        """
        return (raw - numpy.asarray(self.center)) / numpy.asarray(self.scale)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Constraints:
    """The D8 feasibility filter over a `Space`.

    Attributes:
        fixed: Whether each column is immutable.
        low: Smallest feasible scaled value of each column.
        high: Largest feasible scaled value of each column.
        integral: Whether each column takes whole raw values only.
        onehot: Groups of column positions of which exactly one is 1.
        space: The space the constraints apply in.
    """

    fixed: tuple[bool, ...]
    low: tuple[float, ...]
    high: tuple[float, ...]
    integral: tuple[bool, ...]
    onehot: tuple[tuple[int, ...], ...]
    space: Space

    @classmethod
    def infer(
        cls,
        space: Space,
        inputs: diagnostics.Input,
        *,
        immutable: Sequence[str] = (),
        onehot: Sequence[Sequence[str]] = (),
    ) -> Self:
        """Reads the constraints off the data and the declarations.

        Immutable: every coded column, the sensitive columns, the plan's
        group, timestamp, weight, event and query columns, constant columns
        and the declared ones. Ranges are the observed range over the
        development and evaluation rows; a column is integral when every
        observed value is whole.

        Args:
            space: The attack space.
            inputs: The evaluation data and plan.
            immutable: Further columns no attack may change.
            onehot: Declared groups of 0/1 columns with exactly one 1.

        Returns:
            The constraints.
        """
        plan = inputs.plan
        roles = (plan.group, plan.timestamp, plan.weight, plan.event)
        named = {*inputs.sensitive, *immutable, *(r for r in roles if r)}
        named.add(getattr(plan, "query", None) or "")
        frames = [inputs.features]
        if inputs.reference is not None:
            frames.append(inputs.reference[list(inputs.features.columns)])
        joined = space.matrix(pandas.concat(frames, ignore_index=True))
        low = numpy.nanmin(joined, axis=0)
        high = numpy.nanmax(joined, axis=0)
        raw = space.raw(numpy.nan_to_num(joined))
        integral = numpy.all(numpy.isclose(raw, numpy.round(raw)), axis=0)
        fixed = [
            not space.numeric[place]
            or column in named
            or not high[place] - low[place] > SLACK
            for place, column in enumerate(space.columns)
        ]
        positions = {
            column: place for place, column in enumerate(space.columns)
        }
        groups = tuple(
            tuple(positions[column] for column in group) for group in onehot
        )
        logger.debug(
            "constraints: %d of %d columns immutable, %d integral, %d groups",
            sum(fixed),
            space.width,
            int(integral.sum()),
            len(groups),
        )
        return cls(
            fixed=tuple(bool(flag) for flag in fixed),
            low=tuple(float(value) for value in low),
            high=tuple(float(value) for value in high),
            integral=tuple(bool(flag) for flag in integral),
            onehot=groups,
            space=space,
        )

    def mask(self) -> numpy.ndarray:
        """The ART mask of columns an attack may move.

        Returns:
            1.0 for a mutable column, 0.0 for an immutable one.
        """
        return numpy.array([0.0 if flag else 1.0 for flag in self.fixed])

    def clip(self) -> tuple[numpy.ndarray, numpy.ndarray]:
        """The ART clip values: the feasible range of every column.

        A degenerate range is widened by `SLACK` so ART accepts it.

        Returns:
            The lower and upper bounds, in scaled units.
        """
        low = numpy.asarray(self.low)
        high = numpy.maximum(numpy.asarray(self.high), low + SLACK)
        return low, high

    def violations(
        self, original: numpy.ndarray, adversarial: numpy.ndarray
    ) -> numpy.ndarray:
        """Counts the constraints each adversarial row breaks.

        Args:
            original: The rows attacked, in scaled units.
            adversarial: What the attack returned for them.

        Returns:
            Per row, the number of broken constraints: moved immutable
            columns, values out of range, fractional values in integral
            columns and one-hot groups without exactly one 1.
        """
        fixed = numpy.asarray(self.fixed)
        moved = ~numpy.isclose(adversarial, original, rtol=SLACK, atol=SLACK)
        count = (moved & fixed).sum(axis=1)
        low, high = numpy.asarray(self.low), numpy.asarray(self.high)
        under = adversarial < low - SLACK * (1 + numpy.abs(low))
        over = adversarial > high + SLACK * (1 + numpy.abs(high))
        count += (under | over).sum(axis=1)
        raw = self.space.raw(adversarial)
        fraction = ~numpy.isclose(raw, numpy.round(raw))
        count += (fraction & numpy.asarray(self.integral) & ~fixed).sum(axis=1)
        for group in self.onehot:
            values = self.space.raw(adversarial)[:, list(group)]
            valid = numpy.isclose(values, 0) | numpy.isclose(values, 1)
            single = numpy.isclose(values.sum(axis=1), 1)
            count += ~(valid.all(axis=1) & single)
        return count

    def repair(
        self, original: numpy.ndarray, adversarial: numpy.ndarray
    ) -> numpy.ndarray:
        """Projects adversarial rows onto the feasible set.

        Immutable columns are restored, values clipped to range, integral
        columns rounded in raw units, and each one-hot group set to its
        largest member.

        Args:
            original: The rows attacked, in scaled units.
            adversarial: What the attack returned for them.

        Returns:
            Feasible rows: `violations` of them is zero.
        """
        fixed = numpy.asarray(self.fixed)
        found = numpy.where(fixed, original, adversarial)
        found = numpy.clip(
            found, numpy.asarray(self.low), numpy.asarray(self.high)
        )
        raw = self.space.raw(found)
        whole = numpy.asarray(self.integral) & ~fixed
        raw[:, whole] = numpy.round(raw[:, whole])
        for group in self.onehot:
            members = list(group)
            top = numpy.argmax(raw[:, members], axis=1)
            raw[:, members] = 0.0
            raw[numpy.arange(len(raw)), numpy.asarray(members)[top]] = 1.0
        repaired = self.space.scaled(raw)
        return numpy.where(fixed, original, repaired)

    def directions(
        self, rows: int, rng: numpy.random.Generator
    ) -> numpy.ndarray:
        """Random corners of the unit L-infinity ball over mutable columns.

        Args:
            rows: How many directions.
            rng: The source of randomness.

        Returns:
            Rows of +1 and -1 in mutable columns and 0 in immutable ones.
        """
        signs = rng.choice((-1.0, 1.0), size=(rows, self.space.width))
        return signs * self.mask()
