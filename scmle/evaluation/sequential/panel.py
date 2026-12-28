"""Validates and prepares the balanced long-format panel and its digest."""

from collections.abc import Sequence
import dataclasses
import datetime
import hashlib
from itertools import pairwise
import json
import logging
from typing import Any

import numpy
import pandas

from scmle.contracts import errors
from scmle.evaluation.sequential.declaration import Config
from scmle.evaluation.sequential.declaration import Estimand
from scmle.evaluation.sequential.declaration import MIN_PERIODS

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Frame:
    """A long-format panel frame, one row per subject and period.

    The sequential and the longitudinal panels both derive from it, so the
    frame digest and the period labels have one definition.

    Attributes:
        frame: Long-format panel, one row per subject and period.
    """

    frame: pandas.DataFrame

    @staticmethod
    def label(value: Any) -> str:
        """Converts a pandas or numpy time value to a stable JSON label.

        Args:
            value: A time value from the time column.

        Returns:
            The ISO 8601 text for a timestamp, date, or datetime, otherwise
            `str` of the value with NumPy scalars unwrapped first.
        """
        if isinstance(value, (pandas.Timestamp, datetime.date)):
            return value.isoformat()
        if isinstance(value, numpy.generic):
            value = value.item()
        return str(value)

    def imprint(self) -> str:
        """Returns a deterministic SHA-256 digest of the frame.

        Returns:
            The hexadecimal digest covering the column names, dtypes, shape,
            and hashed row values including the index.

        Raises:
            ValueError: If the frame values cannot be hashed.
        """
        frame = self.frame
        try:
            values = (
                pandas.util.hash_pandas_object(frame, index=True)
                .to_numpy()
                .tobytes()
            )
        except (TypeError, ValueError) as error:
            raise errors.InputError(
                "frame values must be hashable for fingerprinting"
            ) from error
        descriptor = json.dumps(
            {
                "columns": [str(column) for column in frame.columns],
                "dtypes": [str(dtype) for dtype in frame.dtypes],
                "shape": list(frame.shape),
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        digest = hashlib.sha256()
        digest.update(len(descriptor).to_bytes(8, "big"))
        digest.update(descriptor)
        digest.update(values)
        return digest.hexdigest()


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Panel(Frame):
    """A long-format panel with the estimand that declares its columns.

    Attributes:
        frame: Long-format panel, one row per subject and period; the
            prepared panel's frame is changed in place by `numericize`.
        estimand: Declares the subject, time, treatment, outcome and
            covariate columns.
    """

    estimand: Estimand

    def values(self) -> list[str]:
        """Lists the treatment, outcome and covariate columns.

        Returns:
            The treatment, outcome, baseline and time-varying covariate
            column names, in that order.
        """
        estimand = self.estimand
        return [
            estimand.treatment,
            estimand.outcome,
            *estimand.baseline_covariates,
            *estimand.time_varying_covariates,
        ]

    def conform(self) -> list[str]:
        """Lists the declared columns and requires all of them in the frame.

        Returns:
            The declared column names: subject, time, treatment, outcome and
            covariates.

        Raises:
            ValueError: If a declared column is missing from the frame.
        """
        required = [self.estimand.subject, self.estimand.time, *self.values()]
        missing = [name for name in required if name not in self.frame.columns]
        if missing:
            raise errors.InputError(
                f"sequential frame is missing columns: {missing}"
            )
        return required

    def situate(self) -> None:
        """Checks the subject identities and time values of the panel.

        Raises:
            ValueError: If subject identities or time values are missing or
                non-finite, subject-time pairs repeat, or the time values are
                invalid.
        """
        frame = self.frame
        subject = self.estimand.subject
        time = self.estimand.time
        if frame[subject].isna().any() or frame[time].isna().any():
            raise errors.InputError(
                "subject identities and time values must not be missing"
            )
        for name in (subject, time):
            if pandas.api.types.is_numeric_dtype(frame[name]):
                values = frame[name].to_numpy(dtype=float)
                if not numpy.isfinite(values).all():
                    raise errors.InputError(
                        f"column {name!r} contains non-finite values"
                    )
        if frame.duplicated([subject, time]).any():
            raise errors.InputError(
                "duplicate subject-time rows are not allowed"
            )
        self.chronologize()

    def numericize(self) -> None:
        """Converts the value columns to numbers in place and checks them.

        Raises:
            ValueError: If a column is non-numeric or holds non-finite
                values.
        """
        frame = self.frame
        for name in self.values():
            try:
                frame[name] = pandas.to_numeric(frame[name], errors="raise")
            except (TypeError, ValueError) as error:
                raise errors.InputError(
                    f"column {name!r} must be numeric"
                ) from error
            values = frame[name].to_numpy(dtype=float)
            if not numpy.isfinite(values).all():
                raise errors.InputError(
                    f"column {name!r} contains non-finite values"
                )

    def prepare(self, policy: Config) -> tuple[pandas.DataFrame, int, int, int]:
        """Validates and prepares the balanced long-format panel.

        Args:
            policy: Supplies the missingness rule and the minimum subject
                count.

        Returns:
            A tuple of the prepared frame (declared columns only, with the
            treatment, outcome and covariate columns converted to numeric
            and dropped subjects removed), the number of rows dropped, the
            number of distinct subjects in the input, and the number of
            subjects dropped.

        Raises:
            TypeError: If the frame is not a pandas DataFrame.
            ValueError: If the frame is empty, declared columns are missing,
                subject or time values are missing or non-finite,
                subject-time pairs repeat, time values are invalid, values
                are missing under the "reject" policy, a column is
                non-numeric or non-finite, nothing remains after dropping,
                treatment is not binary, fewer than two periods remain, a
                subject lacks a row in some period, too few subjects remain,
                or a baseline covariate varies within a subject.
        """
        frame = self.frame
        if not isinstance(frame, pandas.DataFrame):
            raise errors.KindError("frame must be a pandas DataFrame")
        if frame.empty:
            raise errors.InputError("sequential frame must not be empty")
        required = self.conform()
        subject = self.estimand.subject
        self.situate()
        received = int(frame[subject].nunique())
        missing = frame[self.values()].isna().any(axis=1)
        if missing.any() and policy.missingness == "reject":
            raise errors.InputError(
                "missing treatment, outcome, or covariate values"
            )
        rows = frame[required].copy()
        removed = set(frame.loc[missing, subject].tolist())
        keep = ~rows[subject].isin(removed)
        dropped = int((~keep).sum())
        if removed:
            rows = rows.loc[keep].copy()
            logger.info(
                "missingness policy %s dropped %d of %d subjects",
                policy.missingness,
                len(removed),
                received,
            )
        prepared = Panel(frame=rows, estimand=self.estimand)
        prepared.numericize()
        if rows.empty:
            raise errors.InputError("missingness policy left no subjects")
        prepared.balance(policy)
        return rows, dropped, received, len(removed)

    def balance(self, policy: Config) -> None:
        """Checks the prepared panel's treatment, periods and subjects.

        Args:
            policy: Supplies the minimum subject count.

        Raises:
            ValueError: If treatment is not binary, fewer than two periods
                remain, a subject lacks a row in some period, too few
                subjects remain, or a baseline covariate varies within a
                subject.
        """
        frame = self.frame
        subject = self.estimand.subject
        treatments = set(frame[self.estimand.treatment].unique().tolist())
        if not treatments.issubset({0, 1}):
            raise errors.InputError(
                "treatment must be binary with values 0 and 1"
            )
        periods = self.order()
        if len(periods) < MIN_PERIODS:
            raise errors.InputError(
                "sequential estimation needs at least two periods"
            )
        counts = frame.groupby(subject, sort=False).size()
        if not (counts == len(periods)).all():
            raise errors.InputError(
                "each subject must have one row at every period"
            )
        if len(frame[subject].unique()) < policy.minimum_subjects:
            raise errors.InputError(
                "sequential frame has insufficient subjects"
            )
        self.pretreat()

    @staticmethod
    def nonrepeating(values: list[Any]) -> None:
        """Rejects equal consecutive time values.

        Args:
            values: One subject's time values in row order.

        Raises:
            ValueError: If two consecutive values are equal.
        """
        if any(left == right for left, right in pairwise(values)):
            raise errors.InputError(
                "time values must be strictly increasing per subject"
            )

    def chronologize(self) -> None:
        """Rejects repeated consecutive time values within a subject.

        Only equal neighbouring values (in row order) are rejected;
        descending values are not.

        Raises:
            ValueError: If a subject has two equal consecutive time values,
                or its time values cannot be examined in order.
            TypeError: Re-raised unchanged only if its message contains
                "strictly increasing", which the comparisons here never
                produce; every other `TypeError` becomes `ValueError`.
        """
        time = self.estimand.time
        try:
            for item in self.frame.groupby(
                self.estimand.subject, sort=False, dropna=False
            ):
                Panel.nonrepeating(item[1][time].tolist())
        except (TypeError, ValueError) as error:
            if "strictly increasing" in str(error):
                raise
            raise errors.InputError(
                "time values have invalid ordering"
            ) from error

    def order(self) -> list[Any]:
        """Returns stable sorted period values.

        Returns:
            The distinct time values in ascending order.

        Raises:
            ValueError: If the time values cannot be sorted.
        """
        try:
            column = self.frame[self.estimand.time]
            return column.drop_duplicates().sort_values().tolist()
        except (TypeError, ValueError) as error:
            raise errors.InputError(
                "time values have invalid ordering"
            ) from error

    def pretreat(self) -> None:
        """Ensures declared baseline covariates are stable within subjects.

        Raises:
            ValueError: If a baseline covariate takes more than one value
                (counting missing as a value) within a subject.
        """
        grouped = self.frame.groupby(self.estimand.subject, sort=False)
        for name in self.estimand.baseline_covariates:
            if (grouped[name].nunique(dropna=False) > 1).any():  # noqa: PD101 -- per-subject distinct counts; Series.is_unique does not apply
                raise errors.InputError(
                    f"baseline covariate {name!r} varies within a subject"
                )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Matrices:
    """The prepared panel as deterministic subject-by-period arrays.

    Attributes:
        periods: The periods in time order; the period axis.
        subjects: The subjects in order (mixed types sort by type name, then
            by `repr`); the subject axis.
        treatment: Subjects by periods.
        outcome: Subjects by periods.
        baseline: Subjects by baseline covariates, read at the first period.
        varying: Subjects by periods by time-varying covariates.
    """

    periods: list[Any]
    subjects: list[Any]
    treatment: numpy.ndarray
    outcome: numpy.ndarray
    baseline: numpy.ndarray
    varying: numpy.ndarray

    @classmethod
    def tabulate(
        cls, frame: pandas.DataFrame, estimand: Estimand
    ) -> "Matrices":
        """Builds the subject-by-period arrays from the long frame.

        Args:
            frame: Prepared long-format panel.
            estimand: Names the subject, time, treatment, outcome, and
                covariate columns.

        Returns:
            The periods, the subjects and their arrays.

        Raises:
            ValueError: If the time values cannot be sorted, or a subject's
                first-period subject-time pair maps to more than one row.
        """
        periods = Panel(frame=frame, estimand=estimand).order()
        subjects = sorted(
            frame[estimand.subject].drop_duplicates().tolist(),
            key=lambda value: (type(value).__name__, repr(value)),
        )
        return cls.arrange(frame, estimand, periods, subjects)

    @classmethod
    def arrange(
        cls,
        frame: pandas.DataFrame,
        estimand: Estimand,
        periods: Sequence[Any],
        subjects: Sequence[Any],
    ) -> "Matrices":
        """Reads the arrays of the given period and subject axes.

        Args:
            frame: Prepared long-format panel.
            estimand: Names the treatment, outcome, and covariate columns.
            periods: Periods in time order; fixes the period axis.
            subjects: Subjects in order; fixes the subject axis.

        Returns:
            The arrays over those axes.

        Raises:
            ValueError: If a subject's first-period subject-time pair maps
                to more than one row.
        """
        indexed = frame.set_index([estimand.subject, estimand.time], drop=False)
        baseline = list(estimand.baseline_covariates)
        varying = list(estimand.time_varying_covariates)
        treatment = numpy.empty((len(subjects), len(periods)), dtype=float)
        outcome = numpy.empty_like(treatment)
        start = numpy.empty((len(subjects), len(baseline)))
        history = numpy.empty((len(subjects), len(periods), len(varying)))
        for row, subject in enumerate(subjects):
            first = indexed.loc[(subject, periods[0])]
            if isinstance(first, pandas.DataFrame):
                raise errors.InputError("subject-time index is not unique")
            start[row] = first[baseline].to_numpy(dtype=float)
            for column, period in enumerate(periods):
                found = indexed.loc[(subject, period)]
                treatment[row, column] = float(found[estimand.treatment])
                outcome[row, column] = float(found[estimand.outcome])
                history[row, column] = found[varying].to_numpy(dtype=float)
        return cls(
            periods=list(periods),
            subjects=list(subjects),
            treatment=treatment,
            outcome=outcome,
            baseline=start,
            varying=history,
        )

    def follows(self, value: int) -> numpy.ndarray:
        """Flags the subjects whose treatment holds a value so far.

        Args:
            value: Treatment the regime holds in every period.

        Returns:
            Subjects by periods: true where every treatment up to and
            including the period equals `value`.
        """
        return numpy.cumprod(self.treatment == float(value), axis=1).astype(
            bool
        )

    def recall(self, index: int) -> numpy.ndarray:
        """The covariate history of a period's outcome model.

        Args:
            index: Position of the period.

        Returns:
            Subjects by features: the baseline covariates and the
            time-varying covariates of every period up to and including
            this one. The treatment history is left out: the model is
            fitted only on the subjects whose treatment followed the
            regime, for whom it is fixed.
        """
        varying = self.varying[:, : index + 1, :]
        return numpy.column_stack(
            (self.baseline, varying.reshape(len(varying), -1))
        )

    def confound(self, index: int) -> numpy.ndarray:
        """The covariates of a period's denominator propensity model.

        Args:
            index: Position of the period.

        Returns:
            Subjects by features: the treatment history before the period,
            the baseline covariates and the period's time-varying
            covariates.
        """
        return numpy.column_stack(
            (
                self.treatment[:, :index],
                self.baseline,
                self.varying[:, index, :],
            )
        )
