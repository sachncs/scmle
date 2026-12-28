"""The primitives of the grammar and the cases a feature is evaluated over.

Every value is computed from the rows a view shows at each target row's
cutoff; nothing here reads a table directly or looks at the target.
"""

import abc
from collections.abc import Sequence
import dataclasses
import logging
from typing import Any
from typing import ClassVar
from typing import TYPE_CHECKING

import numpy
import pandas

from scmle.assurance.ingest import asof_view
from scmle.contracts import errors

if TYPE_CHECKING:
    from scmle.assurance.ingest.synthesize import grammar

logger = logging.getLogger(__name__)

COUNT = "count"


SUM = "sum"


MEAN = "mean"


MIN = "min"


MAX = "max"


STD = "std"


NUNIQUE = "nunique"


LAST = "last"


TIME_SINCE_LAST = "time_since_last"


SLOPE = "slope"


PRIMITIVES = (
    COUNT,
    SUM,
    MEAN,
    MIN,
    MAX,
    STD,
    NUNIQUE,
    LAST,
    TIME_SINCE_LAST,
    SLOPE,
)


VALUE_FREE = (COUNT, TIME_SINCE_LAST)


NUMERIC_ONLY = (SUM, MEAN, MIN, MAX, STD, SLOPE)


MIN_SLOPE_ROWS = 2


class Primitive(abc.ABC):
    """One primitive of the grammar, folded per target row over rows.

    Each concrete primitive registers itself under its `name` when its
    class is defined, so `named` finds it without a table of functions.

    Attributes:
        name: The primitive's name, one of `PRIMITIVES`.
        registry: Every concrete primitive class, by name.
    """

    name: ClassVar[str]
    registry: ClassVar[dict[str, type["Primitive"]]] = {}

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Registers a concrete primitive under its name.

        Args:
            **kwargs: Passed on to `object.__init_subclass__`.
        """
        super().__init_subclass__(**kwargs)
        if "name" in cls.__dict__:
            Primitive.registry[cls.name] = cls

    @classmethod
    def named(cls, name: str) -> "Primitive":
        """Finds the primitive of a name.

        Args:
            name: One of `PRIMITIVES`.

        Returns:
            An instance of the registered primitive.

        Raises:
            InputError: If no primitive has that name.
        """
        if name not in cls.registry:
            logger.debug("refused an unknown primitive")
            raise errors.InputError(f"unknown primitive: {name}")
        return cls.registry[name]()

    @staticmethod
    def within(
        rows: pandas.DataFrame, window: float | None
    ) -> pandas.DataFrame:
        """Keeps the rows inside a window that ends at each row's cutoff.

        Args:
            rows: Visible rows with `EVENT_COLUMN` and `CUTOFF_COLUMN`.
            window: Window in days, or None for every row.

        Returns:
            The rows whose event lies after `cutoff - window`.
        """
        if window is None:
            return rows
        return rows.loc[
            rows[asof_view.EVENT_COLUMN]
            > rows[asof_view.CUTOFF_COLUMN] - window
        ]

    def fold(
        self,
        rows: pandas.DataFrame,
        value: str | None,
        window: float | None,
        count: int,
    ) -> pandas.Series:
        """Computes the primitive per target row over visible rows.

        Args:
            rows: Visible rows with `TARGET_COLUMN`, `CUTOFF_COLUMN`,
                `EVENT_COLUMN`, `KNOWN_COLUMN` and the value column.
            value: Value column; required unless the primitive is
                value-free.
            window: Window in days (rows older than `cutoff - window`
                leave), or None.
            count: Number of target rows; the result has one entry for
                each.

        Returns:
            A float (or object, for `last` of non-numeric values) series
            indexed by target row `0..count-1`.
        """
        return self.reduce(
            self.within(rows, window), value, pandas.RangeIndex(count)
        )

    @abc.abstractmethod
    def reduce(
        self, rows: pandas.DataFrame, value: str | None, index: pandas.Index
    ) -> pandas.Series:
        """Computes the primitive per target row over rows already windowed.

        Args:
            rows: Rows with `TARGET_COLUMN` and the value column.
            value: Value column, or None.
            index: Target rows `0..count-1`.

        Returns:
            One entry per target row.
        """


class Count(Primitive):
    """Number of visible rows."""

    name = COUNT

    def reduce(
        self,
        rows: pandas.DataFrame,
        value: str | None,  # noqa: ARG002 -- Primitive.reduce interface
        index: pandas.Index,
    ) -> pandas.Series:
        """Counts the rows of each target row.

        Args:
            rows: Rows with `TARGET_COLUMN`.
            value: Ignored; the count needs no value.
            index: Target rows.

        Returns:
            The count per target row, 0 for none.
        """
        label = asof_view.TARGET_COLUMN
        return (
            rows.groupby(label)
            .size()
            .reindex(index, fill_value=0)
            .astype(float)
        )


class Recency(Primitive):
    """Days from the latest visible event to the cutoff."""

    name = TIME_SINCE_LAST

    def reduce(
        self,
        rows: pandas.DataFrame,
        value: str | None,  # noqa: ARG002 -- Primitive.reduce interface
        index: pandas.Index,
    ) -> pandas.Series:
        """Measures the gap from the last event to the cutoff.

        Args:
            rows: Rows with `TARGET_COLUMN`, `EVENT_COLUMN` and
                `CUTOFF_COLUMN`.
            value: Ignored; the gap needs no value.
            index: Target rows.

        Returns:
            The gap in days per target row, NaN for none.
        """
        label = asof_view.TARGET_COLUMN
        latest = rows.groupby(label)[asof_view.EVENT_COLUMN].max()
        cutoff = rows.groupby(label)[asof_view.CUTOFF_COLUMN].first()
        return (cutoff - latest).reindex(index).astype(float)


class Valued(Primitive):
    """A primitive over the rows whose value is present."""

    def reduce(
        self, rows: pandas.DataFrame, value: str | None, index: pandas.Index
    ) -> pandas.Series:
        """Drops rows with no value and measures the rest.

        Args:
            rows: Rows with `TARGET_COLUMN` and the value column.
            value: Value column.
            index: Target rows.

        Returns:
            One entry per target row.

        Raises:
            InputError: If `value` is None.
        """
        if value is None:
            logger.debug("refused a valued primitive without a value column")
            raise errors.InputError(f"{self.name} needs a value column")
        return self.measure(rows.loc[rows[value].notna()], value, index)

    @abc.abstractmethod
    def measure(
        self, valid: pandas.DataFrame, value: str, index: pandas.Index
    ) -> pandas.Series:
        """Computes the primitive over rows that have a value.

        Args:
            valid: Rows whose value is present.
            value: Value column.
            index: Target rows.

        Returns:
            One entry per target row.
        """


class Last(Valued):
    """The latest present value, by event then known time."""

    name = LAST

    def measure(
        self, valid: pandas.DataFrame, value: str, index: pandas.Index
    ) -> pandas.Series:
        """Takes the latest value of each target row.

        Args:
            valid: Rows whose value is present.
            value: Value column.
            index: Target rows.

        Returns:
            The latest value per target row, NaN for none.
        """
        ordered = valid.sort_values(
            [asof_view.EVENT_COLUMN, asof_view.KNOWN_COLUMN], kind="stable"
        )
        return (
            ordered.groupby(asof_view.TARGET_COLUMN)[value]
            .last()
            .reindex(index)
        )


class Distinct(Valued):
    """Number of distinct present values."""

    name = NUNIQUE

    def measure(
        self, valid: pandas.DataFrame, value: str, index: pandas.Index
    ) -> pandas.Series:
        """Counts the distinct values of each target row.

        Args:
            valid: Rows whose value is present.
            value: Value column.
            index: Target rows.

        Returns:
            The distinct count per target row, 0 for none.
        """
        grouped = valid.groupby(asof_view.TARGET_COLUMN)[value]
        return grouped.nunique().reindex(index, fill_value=0).astype(float)


class Numeric(Valued):
    """A primitive over present values read as floats."""

    def measure(
        self, valid: pandas.DataFrame, value: str, index: pandas.Index
    ) -> pandas.Series:
        """Converts the values to float and combines them per target row.

        Args:
            valid: Rows whose value is present.
            value: Value column, converted to float here.
            index: Target rows.

        Returns:
            A float series indexed by target row.
        """
        numbers = valid.assign(**{value: valid[value].astype(float)})
        return self.combine(numbers, value).reindex(index).astype(float)

    @abc.abstractmethod
    def combine(self, numbers: pandas.DataFrame, value: str) -> pandas.Series:
        """Combines float values per target row.

        Args:
            numbers: Rows with `TARGET_COLUMN` and a float value column.
            value: Value column.

        Returns:
            One entry per target row that has rows.
        """


class Sum(Valued):
    """Sum of present values, 0 for none."""

    name = SUM

    def measure(
        self, valid: pandas.DataFrame, value: str, index: pandas.Index
    ) -> pandas.Series:
        """Sums the values of each target row, 0 for none.

        Args:
            valid: Rows whose value is present.
            value: Value column, converted to float here.
            index: Target rows.

        Returns:
            The sum per target row.
        """
        numbers = valid.assign(**{value: valid[value].astype(float)})
        grouped = numbers.groupby(asof_view.TARGET_COLUMN)[value]
        return grouped.sum().reindex(index, fill_value=0.0).astype(float)


class Mean(Numeric):
    """Mean of present values."""

    name = MEAN

    def combine(self, numbers: pandas.DataFrame, value: str) -> pandas.Series:
        """Averages the values of each target row.

        Args:
            numbers: Rows with `TARGET_COLUMN` and a float value column.
            value: Value column.

        Returns:
            The mean per target row.
        """
        return numbers.groupby(asof_view.TARGET_COLUMN)[value].mean()


class Minimum(Numeric):
    """Smallest present value."""

    name = MIN

    def combine(self, numbers: pandas.DataFrame, value: str) -> pandas.Series:
        """Takes the smallest value of each target row.

        Args:
            numbers: Rows with `TARGET_COLUMN` and a float value column.
            value: Value column.

        Returns:
            The minimum per target row.
        """
        return numbers.groupby(asof_view.TARGET_COLUMN)[value].min()


class Maximum(Numeric):
    """Largest present value."""

    name = MAX

    def combine(self, numbers: pandas.DataFrame, value: str) -> pandas.Series:
        """Takes the largest value of each target row.

        Args:
            numbers: Rows with `TARGET_COLUMN` and a float value column.
            value: Value column.

        Returns:
            The maximum per target row.
        """
        return numbers.groupby(asof_view.TARGET_COLUMN)[value].max()


class Deviation(Numeric):
    """Sample standard deviation of present values."""

    name = STD

    def combine(self, numbers: pandas.DataFrame, value: str) -> pandas.Series:
        """Takes the sample standard deviation of each target row.

        Args:
            numbers: Rows with `TARGET_COLUMN` and a float value column.
            value: Value column.

        Returns:
            The standard deviation (`ddof=1`) per target row.
        """
        return numbers.groupby(asof_view.TARGET_COLUMN)[value].std(ddof=1)


class Slope(Numeric):
    """OLS slope of the value on event time, in value units per day."""

    name = SLOPE

    def combine(self, numbers: pandas.DataFrame, value: str) -> pandas.Series:
        """Fits the slope of each target row.

        Args:
            numbers: Rows with `TARGET_COLUMN`, `EVENT_COLUMN` and a float
                value column.
            value: Value column.

        Returns:
            The slope per target row.
        """
        return self.regress(numbers, value)

    @staticmethod
    def regress(rows: pandas.DataFrame, value: str) -> pandas.Series:
        """Fits the OLS slope of a value on event time per target row.

        Args:
            rows: Visible rows with `TARGET_COLUMN`, `EVENT_COLUMN` and the
                value column.
            value: Numeric value column.

        Returns:
            The slope per target row, in value units per day; NaN for a
            target with fewer than `MIN_SLOPE_ROWS` rows or no spread in
            event time.
        """
        label = rows[asof_view.TARGET_COLUMN]
        x = rows[asof_view.EVENT_COLUMN]
        y = rows[value]
        xbar = x.groupby(label).transform("mean")
        ybar = y.groupby(label).transform("mean")
        dx = x - xbar
        sxy = (dx * (y - ybar)).groupby(label).sum()
        sxx = (dx * dx).groupby(label).sum()
        size = rows.groupby(asof_view.TARGET_COLUMN).size()
        spread = x.groupby(label).max() - x.groupby(label).min()
        result = sxy / sxx.where(spread > 0.0)
        return result.where(size >= MIN_SLOPE_ROWS)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Context:
    """The prediction cases and routes every feature is evaluated over.

    Attributes:
        targets: One row per prediction case.
        moment: Column holding each case's prediction moment.
        sources: Related tables as views.
        nests: Depth-2 routes.
        lag: Gap in days between the cutoff and the moment (`t_i - lag`).
    """

    targets: pandas.DataFrame
    moment: str
    sources: Sequence["grammar.Source"]
    nests: Sequence["grammar.Nest"] = ()
    lag: float = 0.0

    @property
    def count(self) -> int:
        """The number of prediction cases."""
        return len(self.targets)

    def outcomes(self, key: str, view: asof_view.View) -> pandas.DataFrame:
        """Builds the target frame a view is asked about.

        Args:
            key: Column of `targets` joined to the view's key.
            view: The as-of view the frame is for.

        Returns:
            A frame with the view's key column, `TARGET_COLUMN` (the row
            position) and `CUTOFF_COLUMN` (moment minus lag, in days).
        """
        cutoff = (
            asof_view.Times(values=self.targets[self.moment]).days() - self.lag
        )
        return pandas.DataFrame(
            {
                view.key: self.targets[key].to_numpy(),
                asof_view.TARGET_COLUMN: numpy.arange(len(self.targets)),
                asof_view.CUTOFF_COLUMN: cutoff,
            }
        )

    def visible(self, index: int) -> pandas.DataFrame:
        """Reads the rows of one source visible at each case's cutoff.

        Args:
            index: Position of the source.

        Returns:
            The visible rows, with the reserved as-of columns.
        """
        source = self.sources[index]
        return source.view.visible(self.outcomes(source.anchor, source.view))
