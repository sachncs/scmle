"""Validates and prepares the long-format panel before estimation."""

import dataclasses
import datetime
import hashlib
import itertools
import json
import logging
from typing import Any

import numpy
import pandas

from scmle.contracts import errors
from scmle.evaluation.longitudinal.declaration import Config
from scmle.evaluation.longitudinal.declaration import Estimand

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Panel:
    """A long-format panel with the estimand that declares its columns.

    Attributes:
        frame: Long-format panel, one row per subject and period; the
            prepared panel's frame is changed in place by `numericize`.
        estimand: Declares the subject, time, treatment, outcome and
            covariate columns.
    """

    frame: pandas.DataFrame
    estimand: Estimand

    def conform(self) -> list[str]:
        """Lists the declared columns and requires all of them in the frame.

        Returns:
            The declared column names: subject, time, treatment, outcome and
            covariates.

        Raises:
            ValueError: If a declared column is missing from the frame.
        """
        estimand = self.estimand
        required = [
            estimand.subject,
            estimand.time,
            estimand.treatment,
            estimand.outcome,
            *estimand.covariates,
        ]
        missing = [name for name in required if name not in self.frame.columns]
        if missing:
            raise errors.InputError(
                f"longitudinal frame is missing columns: {missing}"
            )
        return required

    def situate(self) -> None:
        """Checks the subject identities and time values of the panel.

        Raises:
            ValueError: If subject identities or time values are missing or
                non-finite, subject-time pairs repeat, or the time values are
                not strictly increasing within a subject.
        """
        frame = self.frame
        estimand = self.estimand
        if frame[estimand.subject].isna().any():
            raise errors.InputError(
                "missing subject identities are not allowed"
            )
        subjects = frame[estimand.subject].astype("string")
        if subjects.fillna("").str.strip().eq("").any():
            raise errors.InputError(
                "missing subject identities are not allowed"
            )
        if frame[estimand.time].isna().any():
            raise errors.InputError("missing time values are not allowed")
        for name in (estimand.subject, estimand.time):
            if pandas.api.types.is_numeric_dtype(frame[name]):
                values = frame[name].to_numpy(dtype=float)
                if not numpy.isfinite(values).all():
                    raise errors.InputError(
                        f"column {name!r} contains non-finite values"
                    )
        if frame.duplicated([estimand.subject, estimand.time]).any():
            raise errors.InputError(
                "duplicate subject-time rows are not allowed"
            )
        self.chronologize()

    def numericize(self, columns: list[str]) -> None:
        """Converts the value columns to numbers in place and checks them.

        Args:
            columns: Treatment, outcome and covariate columns.

        Raises:
            ValueError: If a column is non-numeric or holds non-finite
                values.
        """
        frame = self.frame
        for name in columns:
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

    def prepare(self, policy: Config) -> tuple[pandas.DataFrame, int]:
        """Validates and numerically prepares the long-format frame.

        Args:
            policy: Supplies the missingness rule and the minimum row count.

        Returns:
            A tuple of the prepared frame (declared columns only; treatment,
            outcome and covariates converted to numbers; rows with a missing
            treatment, outcome or covariate removed under `complete_case`)
            and the number of rows removed.

        Raises:
            TypeError: If the frame is not a pandas DataFrame.
            ValueError: If the frame is empty, declared columns are missing,
                subject identities or time values are missing or non-finite,
                subject-time pairs repeat, time values are invalid, values
                are missing under the "reject" policy, a column is
                non-numeric or non-finite, treatment is not binary, no rows
                remain, too few rows remain, or a covariate varies within a
                subject.
        """
        frame = self.frame
        estimand = self.estimand
        if not isinstance(frame, pandas.DataFrame):
            raise errors.KindError("frame must be a pandas DataFrame")
        if frame.empty:
            raise errors.InputError("longitudinal frame must not be empty")
        required = self.conform()
        self.situate()
        rows = frame[required].copy()
        columns = [estimand.treatment, estimand.outcome, *estimand.covariates]
        missing = rows[columns].isna().any(axis=1)
        if missing.any() and policy.missingness == "reject":
            raise errors.InputError(
                "missing treatment, outcome, or covariate values"
            )
        dropped = int(missing.sum())
        if dropped:
            rows = rows.loc[~missing].copy()
        prepared = Panel(frame=rows, estimand=estimand)
        if dropped:
            logger.info(
                "missingness policy %s dropped %d of %d rows",
                policy.missingness,
                dropped,
                len(frame),
            )
        prepared.numericize(columns)
        treatments = set(rows[estimand.treatment].unique().tolist())
        if not treatments.issubset({0, 1}):
            raise errors.InputError(
                "treatment must be binary with values 0 and 1"
            )
        if rows.empty:
            raise errors.InputError("missingness policy left no rows")
        if len(rows) < policy.minimum_rows_per_period:
            raise errors.InputError("longitudinal frame has insufficient rows")
        prepared.pretreat()
        return rows, dropped

    @staticmethod
    def monotone(times: pandas.Series) -> None:
        """Requires one subject's time values to be strictly increasing.

        Args:
            times: The subject's time values in row order.

        Raises:
            ValueError: If the values decrease or repeat.
        """
        if not times.is_monotonic_increasing:
            raise errors.InputError(
                "time values must be strictly increasing per subject"
            )
        values = times.tolist()
        if any(left == right for left, right in itertools.pairwise(values)):
            raise errors.InputError(
                "time values must be strictly increasing per subject"
            )

    def chronologize(self) -> None:
        """Requires strictly increasing time values within each subject.

        Raises:
            ValueError: If a subject's time values, in row order, are not
                strictly increasing or cannot be compared.
            TypeError: Re-raised only if its message contains "strictly
                increasing", which comparison errors do not; any other
                `TypeError` becomes `ValueError`.
        """
        time = self.estimand.time
        try:
            for group in self.frame.groupby(
                self.estimand.subject, sort=False, dropna=False
            ):
                Panel.monotone(group[1][time])
        except (TypeError, ValueError) as error:
            if "strictly increasing" in str(error):
                raise
            raise errors.InputError(
                "time values have invalid ordering"
            ) from error

    def pretreat(self) -> None:
        """Checks the declared no-time-varying-covariates condition.

        Raises:
            ValueError: If a covariate takes more than one value (counting
                missing as a value) within a subject.
        """
        estimand = self.estimand
        if not estimand.covariates:
            return
        grouped = self.frame.groupby(estimand.subject, sort=False, dropna=False)
        for name in estimand.covariates:
            if (grouped[name].nunique(dropna=False) > 1).any():  # noqa: PD101 -- per-subject distinct counts; Series.is_unique does not apply
                raise errors.InputError(
                    f"covariate {name!r} varies within a subject despite the "
                    "no_time_varying_covariates assumption"
                )

    @staticmethod
    def label(value: Any) -> str:
        """Converts a pandas/numpy time value to a stable JSON label.

        Args:
            value: A time value from the time column.

        Returns:
            The ISO 8601 text for a timestamp, date, or datetime, otherwise
            `str` of the value with NumPy scalars unwrapped first.
        """
        if isinstance(value, pandas.Timestamp):
            return value.isoformat()
        if isinstance(value, (datetime.date, datetime.datetime)):
            return value.isoformat()
        if isinstance(value, numpy.generic):
            value = value.item()
        return str(value)

    def imprint(self) -> str:
        """Returns a deterministic digest of the frame.

        Returns:
            The hexadecimal SHA-256 digest covering the column names,
            dtypes, shape, and hashed row values including the index.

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
