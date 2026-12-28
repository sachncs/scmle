"""As-of times derived from event or change logs by point-in-time join.

Where a change log exists, the value a row could have used at its prediction
moment is the latest log entry written at or before that moment (an as-of or
point-in-time join; ties on the write time go to the later log entry). Rows
whose stored value differs from that reconstruction were overwritten or
backfilled after the moment, or hold a value written after it. The share of
such rows is reported with a Wilson interval.

This is a census of the rows given, not a test: the reconstruction is exact
arithmetic on the log. Without a log nothing here applies, and the as-of rule
must be an attestation (see `provenance`). No as-of time is inferred from the
data distribution alone.
"""

import dataclasses
import enum
import logging

import numpy
import pandas

from scmle.assurance.admissibility import provenance
from scmle.contracts import errors
from scmle.contracts import qualification

logger = logging.getLogger(__name__)

DETECTOR_ID = "f4-asof-reconstruction"
DEFECT_TYPE = "asof_overwrite"
EPOCH = pandas.Timestamp("1970-01-01")
SECOND = pandas.Timedelta(seconds=1)


class Status(enum.StrEnum):
    """How a row's stored value relates to the log."""

    MATCH = "match"
    OVERWRITTEN = "overwritten"
    NOT_YET_WRITTEN = "not_yet_written"

    @staticmethod
    def agrees(
        stored: pandas.Series, reconstructed: pandas.Series
    ) -> pandas.Series:
        """Compares two series element-wise, two missing values being equal.

        Args:
            stored: The stored values.
            reconstructed: The values to compare with, same length as
                `stored`.

        Returns:
            A boolean series on the index of `stored`; True where the values
            are equal or both missing.
        """
        left = stored.to_numpy(dtype=object)
        right = reconstructed.to_numpy(dtype=object)
        both = stored.isna().to_numpy() & reconstructed.isna().to_numpy()
        equal = numpy.array([a == b for a, b in zip(left, right, strict=True)])
        return pandas.Series(
            (equal | both).astype(bool), index=stored.index, dtype=bool
        )

    @classmethod
    def classify(
        cls, stored: pandas.Series, joined: pandas.DataFrame
    ) -> pandas.Series:
        """Classifies every row against the reconstruction.

        Args:
            stored: The stored value of each row.
            joined: Output of `Changelog.recall`, aligned to `stored`.

        Returns:
            A series of `Status` values (as strings) on the index of
            `stored`: `match` where the values agree, `not_yet_written`
            where no log entry precedes the moment but a value is stored,
            and `overwritten` otherwise.
        """
        match = cls.agrees(stored, joined["reconstructed"])
        early = (~joined["has_entry"]) & stored.notna()
        status = pandas.Series(cls.OVERWRITTEN.value, index=stored.index)
        status[match] = cls.MATCH.value
        status[early] = cls.NOT_YET_WRITTEN.value
        return status


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Changelog:
    """A change log and the names of its columns.

    Attributes:
        log: The changes, in the order they were applied.
        key: Join key column, present in the log and in the rows.
        stamp: Column of the log holding the write time.
        value: Column of the log holding the written value.
    """

    log: pandas.DataFrame
    key: str
    stamp: str
    value: str

    @staticmethod
    def seconds(values: pandas.Series) -> numpy.ndarray:
        """Converts times to float seconds; datetimes count from the epoch.

        Args:
            values: A datetime series (timezone is dropped) or a numeric,
                non-boolean series, which is passed through as seconds.

        Returns:
            A float64 array of seconds, in the order of `values`.

        Raises:
            ValueError: On values that are neither datetimes nor numbers, or
                on missing times.
        """
        if values.isna().any():
            logger.debug("refused missing times")
            raise errors.InputError("times must not be missing")
        if pandas.api.types.is_datetime64_any_dtype(values):
            naive = values.dt.tz_localize(None) if values.dt.tz else values
            return ((naive - EPOCH) / SECOND).to_numpy(dtype="float64")
        if pandas.api.types.is_numeric_dtype(values) and not (
            pandas.api.types.is_bool_dtype(values)
        ):
            return values.to_numpy(dtype="float64")
        logger.debug("refused times of dtype %s", values.dtype)
        raise errors.InputError("times must be datetimes or numbers")

    def recall(self, rows: pandas.DataFrame, moment: str) -> pandas.DataFrame:
        """Finds the latest logged value at or before each row's moment.

        Args:
            rows: One row per case, with the key and `moment` columns.
            moment: Column of `rows` holding the prediction moment
                (datetimes or numbers; see `seconds`).

        Returns:
            A frame indexed like `rows` with `reconstructed` (missing when
            no entry precedes the moment), `known_at` (write time in
            seconds, NaN when none) and `has_entry`. Among entries for one
            key with the same write time, the one later in the log wins.
        """
        left = pandas.DataFrame(
            {
                "k": rows[self.key].to_numpy(),
                "t": self.seconds(rows[moment]),
                "i": numpy.arange(len(rows)),
            }
        )
        times = self.seconds(self.log[self.stamp])
        right = pandas.DataFrame(
            {
                "k": self.log[self.key].to_numpy(),
                "t": times,
                "w": times,
                "v": self.log[self.value].to_numpy(),
                "seq": numpy.arange(len(self.log)),
            }
        )
        right = right.sort_values(["t", "seq"], kind="stable").drop_duplicates(
            ["k", "t"], keep="last"
        )
        joined = pandas.merge_asof(
            left.sort_values("t", kind="stable"),
            right[["k", "t", "w", "v"]],
            on="t",
            by="k",
            direction="backward",
            allow_exact_matches=True,
        ).sort_values("i")
        return pandas.DataFrame(
            {
                "reconstructed": joined["v"].to_numpy(),
                "known_at": joined["w"].to_numpy(dtype="float64"),
                "has_entry": joined["w"].notna().to_numpy(),
            },
            index=rows.index,
        )

    def disagree(
        self, rows: pandas.DataFrame, moment: str, stored: str
    ) -> pandas.Series:
        """Flags rows whose stored value is not the log value at the moment.

        Args:
            rows: Cases with the key, `moment` and the stored column.
            moment: Prediction-moment column of `rows`.
            stored: Column of `rows` that holds the stored value.

        Returns:
            A boolean series aligned to `rows`; True for every row that is
            not a `match` (overwritten or not yet written).
        """
        joined = self.recall(rows, moment)
        status = Status.classify(rows[stored], joined)
        flagged = pandas.Series(
            (status != Status.MATCH.value).to_numpy(),
            index=rows.index,
            dtype=bool,
        )
        logger.info(
            "%d of %d rows disagree with the log", int(flagged.sum()), len(rows)
        )
        return flagged


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Audit:
    """Outcome of reconstructing one field from its log.

    Attributes:
        field: Field name.
        status: Status of every row.
        tally: Counts and tolerance, for the provenance record.
        lead: Derived rule: the smallest lead over matching rows, or
            unknown when no row matches.
        interval: Wilson interval for the mismatch share.
        check: The ledger record.
    """

    field: str
    status: pandas.Series
    tally: provenance.Reconstruction
    lead: provenance.Lead
    interval: tuple[float, float]
    check: qualification.Check

    @property
    def counts(self) -> dict[str, int]:
        """Rows per status."""
        return {
            kind.value: int((self.status == kind.value).sum())
            for kind in Status
        }
