"""The as-of view: the only read path to a non-target table.

Every feature read of another table goes through `View.visible`, which
returns only rows whose recorded `known_time` is at or before the target
row's cutoff (`t_i - lag`) and whose event time is also at or before it. The
synthesizer never receives the table, only the view.

Where `known_time` comes from, best first:

* `transaction`: the table has a column holding when the system recorded the
  row. Late arrivals and backfills are excluded correctly.
* `event_delay`: no such column; `known_time = event_time + delta_rec`, a
  declared maximum recording delay. A row recorded later than that delay is
  a leak this rule cannot see; the rule is at best `attested`.
* `non_versioned`: no history (a mutable dimension). There is no as-of rule;
  `visible` refuses unless the view was opened `permissive`, and then returns
  the current rows and the tier stays `unverified`.

This is a guarantee about the code, not the world: it holds only if the
recorded time is true. Python cannot make an attribute unreachable, so
"no raw read path" is held by this module being the only one that handles
tables, by the import test on `synthesize`, and by the metamorphic tests.
"""

import abc
from collections.abc import Callable
import dataclasses
import datetime
import logging
from typing import Any
from typing import ClassVar

import numpy
import pandas

from scmle.assurance.admissibility import provenance
from scmle.contracts import errors
from scmle.contracts import qualification
from scmle.data.relational import schema

logger = logging.getLogger(__name__)

TRANSACTION = "transaction"
EVENT_DELAY = "event_delay"
NON_VERSIONED = "non_versioned"
TARGET_COLUMN = "target_row"
CUTOFF_COLUMN = "cutoff_days"
EVENT_COLUMN = "event_days"
KNOWN_COLUMN = "known_days"
RESERVED = (TARGET_COLUMN, CUTOFF_COLUMN, EVENT_COLUMN, KNOWN_COLUMN)
SECONDS_PER_DAY = 86_400.0
EPOCH = pandas.Timestamp("1970-01-01")


class HistoryError(ValueError):
    """A table without history was read where an as-of rule is required."""


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Times:
    """A column of times, read as float days.

    Attributes:
        values: The column of times.
    """

    values: pandas.Series

    def days(self) -> numpy.ndarray:
        """Converts the times to float days.

        Datetimes are measured from the Unix epoch, numbers are taken as
        given, and strings are parsed as timestamps by `stamp`
        (timezone-aware values are converted to UTC). Missing values become
        NaN.

        Returns:
            A float64 array of days, one per value, in the order of `values`.
        """
        values = self.values
        if pandas.api.types.is_datetime64_any_dtype(values):
            stamps = values
        elif pandas.api.types.is_numeric_dtype(values) and not (
            pandas.api.types.is_bool_dtype(values)
        ):
            return values.to_numpy(dtype="float64")
        else:
            stamps = self.stamp()
        if getattr(stamps.dt, "tz", None) is not None:
            stamps = stamps.dt.tz_convert("UTC").dt.tz_localize(None)
        seconds = (stamps - EPOCH).dt.total_seconds()
        return seconds.to_numpy(dtype="float64") / SECONDS_PER_DAY

    def stamp(self) -> pandas.Series:
        """Parses text times as UTC timestamps.

        ISO 8601 is read per value, so one column may mix precisions
        ("2016-07-04" beside "2023-08-29 09:23:46", as real databases hold);
        any other text must share one format, which pandas infers.

        Returns:
            Timezone-aware UTC timestamps; missing values stay missing.

        Raises:
            ValueError: If the text is not ISO 8601 and has no single format.
        """
        values = self.values
        iso = pandas.to_datetime(
            values, format="ISO8601", utc=True, errors="coerce"
        )
        if bool((iso.isna() & values.notna()).any()):
            return pandas.to_datetime(values, errors="raise", utc=True)
        return iso


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Timing(abc.ABC):
    """How a table's known time is obtained, and what vouches for it.

    Each way of obtaining the known time is a subclass, registered under its
    mode.

    Attributes:
        recorded: Column holding the recorded time (`transaction`).
        delay: Declared maximum recording delay, in days. Also the
            fallback for a missing recorded time within a transaction table.
        attestation: A named person's statement about the rule, if any.
        check: Result of reconstructing a field from a change log.
        mode: `transaction`, `event_delay` or `non_versioned`, as stored.
        name: Mode the rule is registered under.
        versioned: Whether the table keeps history, so an as-of rule exists.
        modes: Every registered rule class, by mode.
        order: Evidence order of the tiers, weakest first.
    """

    name: ClassVar[str] = ""
    versioned: ClassVar[bool] = True
    modes: ClassVar[dict[str, type["Timing"]]] = {}
    order: ClassVar[dict[qualification.Tier, int]] = {
        qualification.Tier.UNVERIFIED: 0,
        qualification.Tier.ATTESTED: 1,
        qualification.Tier.CONFIRMED: 2,
    }

    recorded: str | None = None
    delay: float | None = None
    attestation: provenance.Attestation | None = None
    check: provenance.Reconstruction | None = None
    mode: str = dataclasses.field(default="", init=False)

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Registers a rule under its mode.

        Args:
            **kwargs: Passed on to `object.__init_subclass__`.
        """
        super(Timing, cls).__init_subclass__(**kwargs)
        if cls.name:
            Timing.modes[cls.name] = cls

    def __post_init__(self) -> None:
        """Validates the recording delay.

        Raises:
            InputError: If `delay` is negative.
        """
        if self.delay is not None and self.delay < 0:
            logger.debug("refused a negative recording delay")
            raise errors.InputError("delta_rec_days must be non-negative")

    @classmethod
    def build(cls, *, mode: str, **fields: Any) -> "Timing":
        """Builds the rule registered under a mode.

        Args:
            mode: `transaction`, `event_delay` or `non_versioned`.
            **fields: The rule's fields (`recorded`, `delay`,
                `attestation`, `check`).

        Returns:
            The rule.

        Raises:
            InputError: If no rule is registered under `mode`, or the fields
                do not suit it.
        """
        if mode not in cls.modes:
            logger.debug("refused the unknown time rule %r", mode)
            raise errors.InputError(f"unknown mode: {mode}")
        return cls.modes[mode](**fields)

    @classmethod
    def weakest(cls, tiers: list[qualification.Tier]) -> qualification.Tier:
        """Finds the lowest tier in a list.

        Args:
            tiers: The tiers to compare.

        Returns:
            The weakest tier by evidence order (`unverified` < `attested` <
            `confirmed`), or `unverified` for an empty list.
        """
        if not tiers:
            return qualification.Tier.UNVERIFIED
        return min(tiers, key=cls.order.__getitem__)

    def tier(self, today: datetime.date | None = None) -> qualification.Tier:
        """Gives the evidence tier of the rule.

        A rule a valid attestation vouches for is `attested`; one nobody
        vouches for is `unverified`.

        Args:
            today: Date on which the attestation must be valid. When None,
                the attestation's validity dates are not checked.

        Returns:
            The tier of the rule.
        """
        if self.attestation is not None and (
            today is None or self.attestation.effective(today)
        ):
            return qualification.Tier.ATTESTED
        return qualification.Tier.UNVERIFIED

    def readable(self, permissive: bool) -> bool:
        """Whether the table may be read as of a cutoff.

        Args:
            permissive: Whether an unverified read was allowed.

        Returns:
            True: a versioned table always has an as-of rule.
        """
        del permissive
        return True

    def declare(self, view: "View") -> schema.Table | None:
        """The relational engine's declaration of a view's table.

        Args:
            view: The view, naming its table and event-time column.

        Returns:
            The table known `delay` days after each event, or None when the
            rule declares no recording delay (the engine has no rule like
            it).
        """
        if self.delay is None:
            return None
        return schema.Table(name=view.name, event=view.time, delay=self.delay)

    def filter(self, joined: pandas.DataFrame) -> pandas.DataFrame:
        """Keeps the joined rows known and happened by each cutoff.

        Args:
            joined: Target rows joined to table rows, with the derived
                times and the cutoff.

        Returns:
            The rows with `known_days <= cutoff` and `event_days <= cutoff`.
        """
        keep = (joined[KNOWN_COLUMN] <= joined[CUTOFF_COLUMN]) & (
            joined[EVENT_COLUMN] <= joined[CUTOFF_COLUMN]
        )
        return joined.loc[keep].reset_index(drop=True)

    @abc.abstractmethod
    def known(
        self, rows: pandas.DataFrame, event: numpy.ndarray
    ) -> numpy.ndarray:
        """Gives when each row became known, in days.

        Args:
            rows: The table's rows, with missing keys dropped.
            event: Event time of each row, in days.

        Returns:
            The known time of each row, in days.
        """


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Transaction(Timing):
    """A table with a column holding when the system recorded each row.

    Late arrivals and backfills are excluded correctly.

    Attributes:
        mode: `transaction`.
    """

    name = TRANSACTION

    mode: str = dataclasses.field(default=TRANSACTION, init=False)

    def __post_init__(self) -> None:
        """Validates the rule.

        Raises:
            InputError: If there is no recorded-time column or the delay is
                negative.
        """
        if not self.recorded:
            logger.debug("refused a transaction rule without a known column")
            raise errors.InputError("transaction mode needs known_column")
        Timing.__post_init__(self)

    def tier(self, today: datetime.date | None = None) -> qualification.Tier:
        """Gives the evidence tier of the rule.

        `confirmed` needs a passing log check; otherwise the rule is
        `attested` with a valid attestation and `unverified` without.

        Args:
            today: Date on which the attestation must be valid. When None,
                the attestation's validity dates are not checked.

        Returns:
            The tier of the rule.
        """
        if self.check is not None and self.check.passed:
            return qualification.Tier.CONFIRMED
        return Timing.tier(self, today)

    def declare(self, view: "View") -> schema.Table | None:
        """The relational engine's declaration of a view's table.

        Args:
            view: The view, naming its table and event-time column.

        Returns:
            The table timed by its recorded-time column, falling back to the
            event time plus `delay`; None when the rule declares no delay.
        """
        if self.delay is None:
            return None
        return schema.Table(
            name=view.name,
            event=view.time,
            known=self.recorded,
            delay=self.delay,
        )

    def known(
        self, rows: pandas.DataFrame, event: numpy.ndarray
    ) -> numpy.ndarray:
        """Reads the recorded time, falling back to event time plus delay.

        A missing recorded time falls back to the event time plus
        `delta_rec_days`, which is infinite when that delay is None.

        Args:
            rows: The table's rows, with missing keys dropped.
            event: Event time of each row, in days.

        Returns:
            The known time of each row, in days.

        Raises:
            ScmleError: If the rule has no known column.
        """
        if self.recorded is None:
            logger.error("transaction rule reached reading with no column")
            raise errors.ScmleError("transaction rule has no known column")
        fallback = event + (numpy.inf if self.delay is None else self.delay)
        recorded = Times(values=rows[self.recorded]).days()
        return numpy.where(numpy.isnan(recorded), fallback, recorded)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Delay(Timing):
    """A table known a declared maximum delay after each event.

    `known_time = event_time + delta_rec`. A row recorded later than that
    delay is a leak this rule cannot see; the rule is at best `attested`.

    Attributes:
        mode: `event_delay`.
    """

    name = EVENT_DELAY

    mode: str = dataclasses.field(default=EVENT_DELAY, init=False)

    def __post_init__(self) -> None:
        """Validates the rule.

        Raises:
            InputError: If the delay is missing or negative.
        """
        if self.delay is None:
            logger.debug("refused an event_delay rule without a delay")
            raise errors.InputError("event_delay mode needs delta_rec_days")
        Timing.__post_init__(self)

    def known(
        self, rows: pandas.DataFrame, event: numpy.ndarray
    ) -> numpy.ndarray:
        """Adds the declared delay to each event time.

        Args:
            rows: The table's rows, with missing keys dropped.
            event: Event time of each row, in days.

        Returns:
            The known time of each row, in days.
        """
        del rows
        return event + (numpy.inf if self.delay is None else self.delay)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Unversioned(Timing):
    """A table without history (a mutable dimension): no as-of rule.

    `View.visible` refuses unless the view was opened `permissive`, and then
    returns the current rows and the tier stays `unverified`.

    Attributes:
        mode: `non_versioned`.
    """

    name = NON_VERSIONED
    versioned = False

    mode: str = dataclasses.field(default=NON_VERSIONED, init=False)

    def tier(self, today: datetime.date | None = None) -> qualification.Tier:
        """Gives the evidence tier of the rule: always `unverified`.

        Args:
            today: Unused; a table without history has no as-of rule.

        Returns:
            `unverified`.
        """
        del today
        return qualification.Tier.UNVERIFIED

    def readable(self, permissive: bool) -> bool:
        """Whether the table may be read: only when the view is permissive.

        Args:
            permissive: Whether an unverified read was allowed.

        Returns:
            `permissive`.
        """
        return permissive

    def declare(self, view: "View") -> schema.Table | None:
        """The relational engine's declaration of a view's table.

        Args:
            view: The view, naming its table and event-time column.

        Returns:
            A static table when the view has no event time; None when it has
            one, since the view windows and orders its rows by that time but
            shows them at every cutoff, while a static table has no times.
        """
        return None if view.time else schema.Table(name=view.name)

    def filter(self, joined: pandas.DataFrame) -> pandas.DataFrame:
        """Keeps every joined row: the table is read as it is now.

        Args:
            joined: Target rows joined to table rows.

        Returns:
            The rows, reindexed.
        """
        return joined.reset_index(drop=True)

    def known(
        self, rows: pandas.DataFrame, event: numpy.ndarray
    ) -> numpy.ndarray:
        """Treats every row as known from minus infinity.

        Args:
            rows: The table's rows, with missing keys dropped.
            event: Event time of each row, in days.

        Returns:
            Minus infinity for every row.
        """
        del event
        return numpy.full(len(rows), -numpy.inf)


class View:
    """Rows of one table, readable only as of each target row's cutoff."""

    def __init__(
        self,
        frame: pandas.DataFrame,
        key: str,
        rule: Timing,
        event_time: str | None = None,
        name: str = "",
        permissive: bool = False,
    ) -> None:
        """Opens a view on a table.

        Args:
            frame: The table.
            key: Column joining the table to its target rows.
            rule: How known time is obtained.
            event_time: Column of when the fact happened; required unless
                the table is `non_versioned`.
            name: Table name, for provenance and messages.
            permissive: Allow a `non_versioned` read (unverified).

        Raises:
            ValueError: If the table uses a reserved column name, lacks a
                needed column, or is versioned but has no `time`.
        """
        clash = [c for c in RESERVED if c in frame.columns]
        if clash:
            logger.debug("refused a table that uses reserved columns")
            raise errors.InputError(f"table uses reserved column(s): {clash}")
        needed = [key] + ([event_time] if event_time else [])
        if rule.recorded:
            needed.append(rule.recorded)
        missing = [c for c in needed if c not in frame.columns]
        if missing:
            logger.debug("refused a table that lacks %d columns", len(missing))
            raise errors.InputError(f"table lacks column(s): {missing}")
        if rule.versioned and event_time is None:
            logger.debug("refused a versioned table without an event time")
            raise errors.InputError("a versioned table needs event_time")
        self.name = name or key
        self.key = key
        self.rule = rule
        self.time = event_time
        self.permissive = permissive
        self.columns = tuple(str(c) for c in frame.columns)
        self.reader = self.freeze(frame)

    def freeze(self, frame: pandas.DataFrame) -> Callable[[], pandas.DataFrame]:
        """Prepares the rows once and returns a closure over them.

        Rows with a missing key are dropped, and the event and known times
        are added as `EVENT_COLUMN` and `KNOWN_COLUMN`, both in days. A
        non-versioned table is known from minus infinity. In a transaction
        table a missing recorded time falls back to the event time plus
        `delta_rec_days`, which is infinite when that delay is None.

        Args:
            frame: The table.

        Returns:
            A function that returns the prepared rows.

        Raises:
            ScmleError: If the rule is `transaction` without a known column.
        """
        rows = frame.loc[frame[self.key].notna()].reset_index(drop=True)
        rows = rows.copy()
        if self.time is not None:
            event = Times(values=rows[self.time]).days()
        else:
            event = numpy.full(len(rows), numpy.nan)
        rows[EVENT_COLUMN] = event
        rows[KNOWN_COLUMN] = self.rule.known(rows, event)
        return lambda: rows

    @property
    def tier(self) -> qualification.Tier:
        """The evidence tier of this table's as-of rule."""
        return self.rule.tier()

    def visible(self, targets: pandas.DataFrame) -> pandas.DataFrame:
        """Selects the rows readable by each target row.

        Args:
            targets: Columns `key` (the join value), `TARGET_COLUMN` (an
                integer label of the target row) and `CUTOFF_COLUMN` (the
                cutoff in days, `moment - lag`).

        Returns:
            One row per (target row, matching table row) with
            `known_days <= cutoff` and `event_days <= cutoff`, with every
            table column plus `TARGET_COLUMN`, `CUTOFF_COLUMN`, and the
            derived `EVENT_COLUMN` and `KNOWN_COLUMN`.

        Raises:
            HistoryError: For a `non_versioned` table unless `permissive`.
        """
        if not self.rule.readable(self.permissive):
            logger.debug(
                "refused an as-of read of %s, which has no history", self.name
            )
            raise HistoryError(
                f"{self.name} has no history, so no as-of rule exists"
            )
        left = targets[[self.key, TARGET_COLUMN, CUTOFF_COLUMN]]
        left = left.loc[left[self.key].notna()]
        joined = left.merge(self.reader(), on=self.key, how="inner")
        return self.rule.filter(joined)

    def evidence(self, today: datetime.date | None = None) -> dict[str, Any]:
        """Describes the rule and its tier, for the feature manifest.

        Args:
            today: Date on which the attestation must be valid, or None to
                skip the date check.

        Returns:
            A mapping with the table name, rule mode, known column,
            recording delay in days and the tier value.
        """
        return {
            "table": self.name,
            "mode": self.rule.mode,
            "known_column": self.rule.recorded,
            "delta_rec_days": self.rule.delay,
            "tier": self.rule.tier(today).value,
        }
