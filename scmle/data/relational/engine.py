"""Point-in-time joins and windowed aggregates over related tables.

Each target row has a cutoff, its moment less a declared lag. A related row
is visible to it when the row's key matches, its event time is at or before
the cutoff and its known time (see `schema.Table`) is at or before the
cutoff, so no feature ever reads a row from the target row's future or one
recorded after it. A row without an event time is never visible in a timed
table, since nothing places it before the cutoff.

* A `many_to_one` link joins each target row to the latest visible version
  of the row its key names (latest event time, then latest known time, then
  later stored row): its columns are added as `<link>__<column>`, nulls of
  that version included. Later links may join from those columns.
* A `one_to_many` link feeds the `aggregation.Aggregate`s: a primitive over
  the visible rows whose event time lies in `(cutoff - window, cutoff]`, or
  over all visible rows without a window (`aggregation` holds the
  primitives).

Times are text (ISO 8601), datetimes or plain numbers, taken as days.
"""

from collections.abc import Mapping
from collections.abc import Sequence
import logging

import numpy
import pandas

from scmle.contracts import errors
from scmle.data.relational import aggregation
from scmle.data.relational import schema
from scmle.data.relational import stores

logger = logging.getLogger(__name__)

SECONDS = 86_400.0
EPOCH = pandas.Timestamp("1970-01-01")


class Engine:
    """Features of target rows from declared, related tables.

    Attributes:
        schema: The declared tables and links.
        frames: Each declared table, prepared with its event and known
            days.
    """

    def __init__(
        self,
        declared: schema.Schema,
        frames: Mapping[str, pandas.DataFrame],
    ) -> None:
        """Checks the tables against the schema and prepares them.

        Args:
            declared: The schema.
            frames: Each declared table by name, in stored order.
        """
        declared.check(frames)
        self.schema = declared
        self.frames = {
            t.name: self.prepare(frames[t.name], t)
            for t in declared.tables
            if t.name in frames
        }

    @classmethod
    def open(cls, declared: schema.Schema, store: stores.Store) -> "Engine":
        """Reads every declared table from a store.

        Args:
            declared: The schema.
            store: Where the tables live.

        Returns:
            The engine.
        """
        return cls(
            declared, {t.name: store.read(t.name) for t in declared.tables}
        )

    @staticmethod
    def days(values: pandas.Series) -> numpy.ndarray:
        """Times as float days since 1970-01-01.

        Numbers are taken as days already; datetimes are measured from the
        epoch, timezone-aware ones in UTC; text is ISO 8601 per value, else
        one format pandas infers for the column. Missing values become NaN.

        Args:
            values: The column of times.

        Returns:
            A float64 array, one entry per value.

        Raises:
            InputError: If text times have no single reading.
        """
        if pandas.api.types.is_bool_dtype(values):
            raise errors.InputError(f"column {values.name!r} holds booleans")
        if pandas.api.types.is_numeric_dtype(values):
            return values.to_numpy(dtype="float64")
        stamps = values
        if not pandas.api.types.is_datetime64_any_dtype(values):
            stamps = pandas.to_datetime(
                values, format="ISO8601", utc=True, errors="coerce"
            )
            if bool((stamps.isna() & values.notna()).any()):
                stamps = pandas.to_datetime(values, utc=True, errors="coerce")
            unread = stamps.isna() & values.notna()
            if bool(unread.any()):
                first = values[unread].iloc[0]
                raise errors.InputError(
                    f"column {values.name!r} holds {first!r}, not a time"
                )
        if getattr(stamps.dt, "tz", None) is not None:
            stamps = stamps.dt.tz_convert("UTC").dt.tz_localize(None)
        seconds = (stamps - EPOCH).dt.total_seconds()
        return seconds.to_numpy(dtype="float64") / SECONDS

    @classmethod
    def prepare(
        cls, frame: pandas.DataFrame, table: schema.Table
    ) -> pandas.DataFrame:
        """A table with its event and known days added.

        Args:
            frame: The table's rows in stored order.
            table: Its declaration.

        Returns:
            The rows with `EVENT` and `KNOWN` (minus infinity for a static
            table; event plus delay where no recorded time is given).

        Raises:
            InputError: If the table holds a reserved column name.
        """
        clash = [c for c in aggregation.RESERVED if c in frame.columns]
        if clash:
            raise errors.InputError(
                f"{table.name!r} holds reserved columns {clash}"
            )
        rows = frame.reset_index(drop=True)
        if table.event is None:
            return rows.assign(
                **{aggregation.EVENT: -numpy.inf, aggregation.KNOWN: -numpy.inf}
            )
        event = cls.days(rows[table.event])
        known = event + table.delay
        if table.known is not None:
            recorded = cls.days(rows[table.known])
            known = numpy.where(numpy.isnan(recorded), known, recorded)
        return rows.assign(
            **{aggregation.EVENT: event, aggregation.KNOWN: known}
        )

    @classmethod
    def ask(
        cls, targets: pandas.DataFrame, moment: str, lag: float
    ) -> pandas.DataFrame:
        """The target rows with their positions and cutoffs.

        Args:
            targets: One row per prediction case.
            moment: Column of each row's prediction moment.
            lag: Days between the cutoff and the moment.

        Returns:
            The rows indexed from zero, with `ROW` and `CUTOFF` added.

        Raises:
            ConfigError: If the lag is negative.
            InputError: If a row has no moment.
        """
        if not lag >= 0:
            raise errors.ConfigError(f"lag {lag} must be non-negative")
        asked = targets.reset_index(drop=True)
        cutoff = cls.days(asked[moment]) - lag
        missing = int(numpy.isnan(cutoff).sum())
        if missing:
            raise errors.InputError(
                f"column {moment!r} has {missing} missing moments"
            )
        return asked.assign(
            **{
                aggregation.ROW: numpy.arange(len(asked)),
                aggregation.CUTOFF: cutoff,
            }
        )

    @staticmethod
    def agree(
        left: pandas.Series, right: pandas.Series, tolerance: float
    ) -> bool:
        """Whether two feature columns hold the same values.

        Args:
            left: One column.
            right: The other, of the same length and row order.
            tolerance: Largest relative and absolute difference of two
                numbers.

        Returns:
            Numbers equal within `tolerance`, missing where both are missing;
            any other values equal one by one or missing in both.
        """
        if all(pandas.api.types.is_numeric_dtype(c) for c in (left, right)):
            return bool(
                numpy.allclose(
                    left.to_numpy(dtype="float64"),
                    right.to_numpy(dtype="float64"),
                    rtol=tolerance,
                    atol=tolerance,
                    equal_nan=True,
                )
            )
        same = left.to_numpy(dtype=object) == right.to_numpy(dtype=object)
        absent = left.isna().to_numpy() & right.isna().to_numpy()
        return bool((same | absent).all())

    def features(
        self,
        targets: pandas.DataFrame,
        moment: str,
        aggregates: Sequence[aggregation.Aggregate] = (),
        lag: float = 0.0,
    ) -> pandas.DataFrame:
        """The joined columns and aggregates of every target row.

        Args:
            targets: One row per prediction case, holding `moment` and the
                target column of each first-level link.
            moment: Column of each row's prediction moment.
            aggregates: Aggregates of `one_to_many` links.
            lag: Days between the cutoff and the moment.

        Returns:
            Indexed like `targets`: the columns of every `many_to_one`
            link, in link order, then one column per aggregate.

        Raises:
            ConfigError: If an aggregate names a link that is not
                `one_to_many`, or the lag is negative.
            InputError: If a link's target column is absent, or a target
                row has no moment: without a cutoff nothing places a related
                row before it, and a count of 0 would claim it had none.
        """
        asked = self.ask(targets, moment, lag)
        added: dict[str, pandas.Series] = {}
        for link in self.schema.links:
            if link.target not in asked.columns:
                raise errors.InputError(
                    f"link {link.name!r} needs column {link.target!r}"
                )
            if not link.joins:
                continue
            rows = self.frames[link.table]
            found = aggregation.Pairs.join(asked, rows, link).latest()
            for column in rows.columns:
                if column in aggregation.RESERVED or column == link.key:
                    continue
                joined = found[column].reindex(asked[aggregation.ROW])
                name = f"{link.name}__{column}"
                added[name] = pandas.Series(joined.to_numpy(), name=name)
                asked[name] = added[name].to_numpy()
        pairs: dict[str, aggregation.Pairs] = {}
        for aggregate in aggregates:
            link = self.schema.link(aggregate.link)
            if not link.gathers:
                raise errors.ConfigError(
                    f"aggregate {aggregate.name!r} needs a one_to_many link"
                )
            if link.name not in pairs:
                rows = self.frames[link.table]
                pairs[link.name] = aggregation.Pairs.join(asked, rows, link)
            added[aggregate.name] = aggregate.compute(
                pairs[link.name], len(asked)
            ).rename(aggregate.name)
        logger.debug(
            "computed %d feature columns for %d target rows",
            len(added),
            len(asked),
        )
        frame = pandas.DataFrame(added, index=pandas.RangeIndex(len(asked)))
        return frame.set_axis(targets.index)
