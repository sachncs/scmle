"""Windowed aggregates of the related rows visible at each cutoff.

A `one_to_many` link feeds `Aggregate`s: a primitive over the visible rows
whose event time lies in `(cutoff - window, cutoff]`, or over all visible
rows without a window. `Pairs` holds the target rows paired with the related
rows visible at their cutoffs; `Engine` (in `engine`) prepares the tables and
joins them.

Primitives: `count` (0 without rows), `sum` (0 without values), `mean`,
`min`, `max`, `last` (the value of the latest row that has one) and `trend`
(the least-squares slope of the value on event time, per day); each is NaN
without the values it needs.
"""

import abc
from collections.abc import Sequence
import dataclasses
import logging
from typing import ClassVar

import numpy
import pandas

from scmle.contracts import errors
from scmle.data.relational import schema

logger = logging.getLogger(__name__)

COUNT = "count"
SUM = "sum"
MEAN = "mean"
MIN = "min"
MAX = "max"
LAST = "last"
TREND = "trend"
# A least-squares line needs two points with distinct times: one point
# fixes no slope, so fewer rows give NaN (a definition, not a tuning).
LINE = 2
# Windows of the default grid: a week, a month, a quarter, and all rows.
WINDOWS: tuple[float | None, ...] = (7.0, 30.0, 90.0, None)
# Working columns; a table holding one of these names is refused.
ROW = "relational:row"
CUTOFF = "relational:cutoff"
EVENT = "relational:event"
KNOWN = "relational:known"
RESERVED = (ROW, CUTOFF, EVENT, KNOWN)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Pairs:
    """Target rows paired with the related rows visible at their cutoffs.

    Attributes:
        frame: One row per (target row, visible related row), in target then
            stored order, with every related column plus `ROW` and `CUTOFF`.
    """

    frame: pandas.DataFrame

    @classmethod
    def join(
        cls, asked: pandas.DataFrame, rows: pandas.DataFrame, link: schema.Link
    ) -> "Pairs":
        """Pairs each target row with the related rows visible at its cutoff.

        Args:
            asked: `ROW`, `CUTOFF` and the link's target column.
            rows: The related table from `Engine.prepare`.
            link: The link.

        Returns:
            The visible pairs.

        Raises:
            InputError: If the target and key columns are not both numbers or
                both not numbers.
        """
        left = pandas.DataFrame(
            {
                link.key: asked[link.target].to_numpy(),
                ROW: asked[ROW].to_numpy(),
                CUTOFF: asked[CUTOFF].to_numpy(),
            }
        )
        sides = (left[link.key], rows[link.key])
        if len({pandas.api.types.is_numeric_dtype(s) for s in sides}) > 1:
            raise errors.InputError(
                f"link {link.name!r} matches {link.target!r} "
                f"({sides[0].dtype}) to {link.key!r} ({sides[1].dtype})"
            )
        left = left.loc[left[link.key].notna()]
        pairs = left.merge(rows, on=link.key, how="inner", sort=False)
        keep = (pairs[EVENT] <= pairs[CUTOFF]) & (pairs[KNOWN] <= pairs[CUTOFF])
        return cls(frame=pairs.loc[keep].reset_index(drop=True))

    def within(self, window: float | None) -> "Pairs":
        """The pairs whose event time lies in `(cutoff - window, cutoff]`.

        Args:
            window: Window in days, or None for every pair.

        Returns:
            The pairs inside the window, in the same order.
        """
        if window is None:
            return self
        frame = self.frame
        return Pairs(frame=frame.loc[frame[EVENT] > frame[CUTOFF] - window])

    def latest(self) -> pandas.DataFrame:
        """The latest visible row per target row.

        Returns:
            One row per target row that sees any, by event time, then known
            time, then stored order; indexed by `ROW`.
        """
        ordered = self.frame.sort_values([ROW, EVENT, KNOWN], kind="stable")
        return ordered.drop_duplicates(ROW, keep="last").set_index(ROW)


class Primitive(abc.ABC):
    """How an aggregate folds the visible rows of each target row.

    A subclass that names itself registers under that name, so
    `Primitive.of` finds it and `PRIMITIVES` lists it in definition order.

    Attributes:
        registry: Every named primitive by name, in definition order.
        name: The primitive's name, empty for an abstract layer.
        free: Whether the primitive reads no value column.
    """

    registry: ClassVar[dict[str, type["Primitive"]]] = {}
    name: ClassVar[str] = ""
    free: ClassVar[bool] = False

    def __init_subclass__(cls, **options: object) -> None:
        """Registers a named subclass.

        Args:
            **options: Passed on to `object.__init_subclass__`.
        """
        super().__init_subclass__(**options)
        if cls.name:
            Primitive.registry[cls.name] = cls

    @classmethod
    def of(cls, name: str) -> "Primitive":
        """The primitive of a name.

        Args:
            name: One of `PRIMITIVES`.

        Returns:
            An instance of the primitive.

        Raises:
            ConfigError: If no primitive has that name.
        """
        if name not in cls.registry:
            raise errors.ConfigError(
                f"unknown primitive {name!r}; use {tuple(cls.registry)}"
            )
        return cls.registry[name]()

    @abc.abstractmethod
    def measure(
        self, pairs: Pairs, aggregate: "Aggregate", index: pandas.RangeIndex
    ) -> pandas.Series:
        """The aggregate of every target row.

        Args:
            pairs: The pairs inside the aggregate's window.
            aggregate: The aggregate.
            index: The target rows, `0..count-1`.

        Returns:
            A series on `index`.
        """


class Count(Primitive):
    """The number of visible rows, 0 without rows."""

    name = COUNT
    free = True

    def measure(
        self,
        pairs: Pairs,
        aggregate: "Aggregate",  # noqa: ARG002 -- overrides Primitive.measure, whose signature every primitive shares
        index: pandas.RangeIndex,
    ) -> pandas.Series:
        """The number of visible rows of every target row.

        Args:
            pairs: The pairs inside the aggregate's window.
            aggregate: The aggregate. Not used.
            index: The target rows, `0..count-1`.

        Returns:
            Float counts on `index`, 0 for a target row without rows.
        """
        found = pairs.frame.groupby(ROW).size()
        return found.reindex(index, fill_value=0) * 1.0


class Valued(Primitive):
    """A primitive over the non-missing values of one column.

    Attributes:
        empty: The aggregate of a target row without values.
    """

    empty: ClassVar[float] = numpy.nan

    def measure(
        self, pairs: Pairs, aggregate: "Aggregate", index: pandas.RangeIndex
    ) -> pandas.Series:
        """The aggregate of every target row over its non-missing values.

        Args:
            pairs: The pairs inside the aggregate's window.
            aggregate: The aggregate.
            index: The target rows, `0..count-1`.

        Returns:
            A series on `index`, `empty` for a target row without values.

        Raises:
            InputError: If the value column is absent, or the primitive does
                not admit its type.
        """
        value = str(aggregate.value)
        frame = pairs.frame
        if value not in frame.columns:
            raise errors.InputError(
                f"{aggregate.link!r} has no column {value!r}"
            )
        rows = self.admit(frame.loc[frame[value].notna()], aggregate)
        found = self.fold(Pairs(frame=rows), value)
        return self.finish(found.reindex(index, fill_value=self.empty))

    def admit(
        self,
        rows: pandas.DataFrame,
        aggregate: "Aggregate",  # noqa: ARG002 -- overridden by Numeric, which reads it
    ) -> pandas.DataFrame:
        """The rows the primitive folds; this default takes any value.

        Args:
            rows: The pairs with a value.
            aggregate: The aggregate.

        Returns:
            `rows` unchanged.
        """
        return rows

    def finish(self, filled: pandas.Series) -> pandas.Series:
        """The aggregate as returned; this default is float.

        Args:
            filled: The folded values on every target row.

        Returns:
            `filled` as float.
        """
        return filled.astype(float)

    @abc.abstractmethod
    def fold(self, pairs: Pairs, value: str) -> pandas.Series:
        """The aggregate of each target row that has values.

        Args:
            pairs: The admitted pairs, each with a value.
            value: The value column.

        Returns:
            A series indexed by `ROW`.
        """


class Numeric(Valued):
    """A primitive that needs numbers."""

    def admit(
        self, rows: pandas.DataFrame, aggregate: "Aggregate"
    ) -> pandas.DataFrame:
        """The rows with their values as float.

        Args:
            rows: The pairs with a value.
            aggregate: The aggregate.

        Returns:
            `rows` with the value column cast to float64.

        Raises:
            InputError: If the value column is not numeric, or boolean.
        """
        value = str(aggregate.value)
        column = rows[value]
        if pandas.api.types.is_bool_dtype(column) or not (
            pandas.api.types.is_numeric_dtype(column)
        ):
            raise errors.InputError(
                f"{aggregate.primitive} needs numbers; {aggregate.link}."
                f"{value} is {column.dtype}"
            )
        return rows.assign(**{value: column.astype("float64")})


class Sum(Numeric):
    """The sum of the values, 0 without values."""

    name = SUM
    empty = 0.0

    def fold(self, pairs: Pairs, value: str) -> pandas.Series:
        """The sum of each target row's values.

        Args:
            pairs: The admitted pairs, each with a value.
            value: The value column.

        Returns:
            A series indexed by `ROW`.
        """
        return pairs.frame.groupby(ROW)[value].sum()


class Mean(Numeric):
    """The mean of the values."""

    name = MEAN

    def fold(self, pairs: Pairs, value: str) -> pandas.Series:
        """The mean of each target row's values.

        Args:
            pairs: The admitted pairs, each with a value.
            value: The value column.

        Returns:
            A series indexed by `ROW`.
        """
        return pairs.frame.groupby(ROW)[value].mean()


class Min(Numeric):
    """The smallest value."""

    name = MIN

    def fold(self, pairs: Pairs, value: str) -> pandas.Series:
        """The smallest of each target row's values.

        Args:
            pairs: The admitted pairs, each with a value.
            value: The value column.

        Returns:
            A series indexed by `ROW`.
        """
        return pairs.frame.groupby(ROW)[value].min()


class Max(Numeric):
    """The largest value."""

    name = MAX

    def fold(self, pairs: Pairs, value: str) -> pandas.Series:
        """The largest of each target row's values.

        Args:
            pairs: The admitted pairs, each with a value.
            value: The value column.

        Returns:
            A series indexed by `ROW`.
        """
        return pairs.frame.groupby(ROW)[value].max()


class Last(Valued):
    """The value of the latest row that has one, of any type."""

    name = LAST

    def fold(self, pairs: Pairs, value: str) -> pandas.Series:
        """The value of the latest visible row of each target row.

        Args:
            pairs: The admitted pairs, each with a value.
            value: The value column.

        Returns:
            A series indexed by `ROW`.
        """
        return pairs.latest()[value]

    def finish(self, filled: pandas.Series) -> pandas.Series:
        """The values in their own type.

        Args:
            filled: The folded values on every target row.

        Returns:
            `filled` unchanged.
        """
        return filled


class Trend(Numeric):
    """The least-squares slope of the value on event time, per day."""

    name = TREND

    def fold(self, pairs: Pairs, value: str) -> pandas.Series:
        """The least-squares slope of each target row's values.

        Args:
            pairs: The admitted pairs, each with a value.
            value: The value column.

        Returns:
            The slope per day, NaN under `LINE` rows or with one event time.
        """
        rows = pairs.frame
        group = rows[ROW]
        x, y = rows[EVENT], rows[value]
        dx = x - x.groupby(group).transform("mean")
        dy = y - y.groupby(group).transform("mean")
        sxy = (dx * dy).groupby(group).sum()
        sxx = (dx * dx).groupby(group).sum()
        spread = x.groupby(group).max() - x.groupby(group).min()
        size = rows.groupby(ROW).size()
        return (sxy / sxx.where(spread > 0.0)).where(size >= LINE)


PRIMITIVES = tuple(Primitive.registry)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Aggregate:
    """One windowed aggregate of a `one_to_many` link.

    Attributes:
        link: The link's name.
        primitive: One of `PRIMITIVES`.
        value: Value column, or None for `count`.
        window: Window in days, or None for every visible row.
    """

    link: str
    primitive: str
    value: str | None = None
    window: float | None = None

    def __post_init__(self) -> None:
        """Validates the primitive, value and window.

        Raises:
            ConfigError: If the primitive is unknown, a value is missing or
                given where none is read, or the window is not positive.
        """
        free = Primitive.of(self.primitive).free
        if (self.value is None) != free:
            raise errors.ConfigError(
                f"{self.primitive} takes {'no' if free else 'a'} value column"
            )
        if self.window is not None and not self.window > 0:
            raise errors.ConfigError(f"window {self.window} is not positive")

    @classmethod
    def grid(
        cls,
        link: str,
        values: Sequence[str],
        primitives: Sequence[str] = PRIMITIVES,
        windows: Sequence[float | None] = WINDOWS,
    ) -> tuple["Aggregate", ...]:
        """Every primitive of every value over every window.

        Args:
            link: The `one_to_many` link's name.
            values: Value columns.
            primitives: Primitives; `count` is made once per window.
            windows: Windows in days; None for every visible row.

        Returns:
            The aggregates, window by window.

        Raises:
            ConfigError: If a primitive is unknown or a window not positive.
        """
        found: list[Aggregate] = []
        for window in windows:
            for primitive in primitives:
                picks: Sequence[str | None] = (
                    [None] if Primitive.of(primitive).free else values
                )
                found.extend(
                    cls(
                        link=link,
                        primitive=primitive,
                        value=pick,
                        window=window,
                    )
                    for pick in picks
                )
        return tuple(found)

    @property
    def name(self) -> str:
        """The feature's column name.

        Returns:
            `<link>__<primitive>__<value or *>__<window>d`, or `__all` for
            no window.
        """
        span = "all" if self.window is None else f"{self.window:g}d"
        return f"{self.link}__{self.primitive}__{self.value or '*'}__{span}"

    def compute(self, pairs: Pairs, count: int) -> pandas.Series:
        """The aggregate of every target row.

        Args:
            pairs: The visible pairs of the aggregate's link.
            count: Number of target rows.

        Returns:
            A series indexed `0..count-1`: float, or the value's own type for
            `last` of a non-numeric column.

        Raises:
            InputError: If the value column is absent, or not numeric for a
                primitive that needs numbers.
        """
        return Primitive.of(self.primitive).measure(
            pairs.within(self.window), self, pandas.RangeIndex(count)
        )
