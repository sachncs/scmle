"""Schema validation of inference input against a bundle's contract."""

import logging
from typing import TypedDict

import pandas

from scmle.contracts import artifacts
from scmle.contracts import errors

logger = logging.getLogger(__name__)

MAX_REPORTED_UNSEEN = 20


class Facts(TypedDict):
    """What one incoming row lacks or holds that training never saw.

    Attributes:
        missing: Feature columns that are null in the row.
        unseen: Categorical column to the value never seen in training.
    """

    missing: list[str]
    unseen: dict[str, str]


class Validator:
    """Checks incoming data against the input schema of a trained model."""

    def __init__(self, schema: artifacts.Interface) -> None:
        """Binds the validator to a schema.

        Args:
            schema: Input contract of the trained model.
        """
        self.schema = schema

    def report(self, frame: pandas.DataFrame) -> artifacts.Conformance:
        """Describes how the data differs from the schema, without raising.

        Args:
            frame: Incoming data with already-normalized column names.

        Returns:
            The required columns that are absent, the extra columns (neither
            a feature nor the target), the null count of each present
            feature that has any, and, per categorical column, up to 20
            sorted values never seen in training.
        """
        wanted = self.schema.features
        present = [c for c in wanted if c in frame.columns]
        unseen = {}
        for column in self.schema.categorical:
            if column in frame.columns:
                new = sorted(
                    value
                    for value in set(frame[column].dropna().astype(str))
                    if not self.schema.admits(column, value)
                )
                if new:
                    unseen[column] = new[:MAX_REPORTED_UNSEEN]
        return artifacts.Conformance(
            missing=tuple(c for c in wanted if c not in frame.columns),
            extra=tuple(
                c
                for c in frame.columns
                if c not in wanted and c != self.schema.target
            ),
            gaps={
                c: int(frame[c].isna().sum())
                for c in present
                if frame[c].isna().any()
            },
            unseen=unseen,
        )

    def describe(self, frame: pandas.DataFrame) -> list[Facts]:
        """Describes each row: its null features and its unseen categories.

        Args:
            frame: Incoming data with already-normalized column names.

        Returns:
            One mapping per row with `missing` (feature columns that are null
            in that row) and `unseen` (categorical column -> value never seen
            in training). Columns absent from the frame are a schema error
            reported by `report`, not row facts.
        """
        wanted = [c for c in self.schema.features if c in frame.columns]
        nulls = frame[wanted].isna() if wanted else frame.iloc[:, :0]
        flagged: dict[str, pandas.Series] = {}
        for column in self.schema.categorical:
            if column in frame.columns:
                values = frame[column]
                flagged[column] = pandas.Series(
                    [
                        bool(pandas.notna(value))
                        and not self.schema.admits(column, str(value))
                        for value in values
                    ],
                    index=values.index,
                )
        return [
            {
                "missing": [c for c in wanted if bool(nulls.iloc[position][c])],
                "unseen": {
                    column: str(frame[column].iloc[position])
                    for column, flags in flagged.items()
                    if bool(flags.iloc[position])
                },
            }
            for position in range(len(frame))
        ]

    def check(self, frame: pandas.DataFrame) -> None:
        """Raises when required columns are missing or numeric ones are bad.

        Unseen categories, nulls and extra columns do not raise.

        Args:
            frame: Incoming data with already-normalized column names.

        Raises:
            SchemaError: If a required column is missing, or a numeric column
                holds a non-null value that is not a number.
        """
        report = self.report(frame)
        if not report.valid:
            logger.debug(
                "refusing input missing %d required columns",
                len(report.missing),
            )
            raise errors.SchemaError(
                f"input is missing required columns: {list(report.missing)}",
                {"missing": list(report.missing)},
            )
        bad = []
        for column in self.schema.numeric:
            coerced = pandas.to_numeric(frame[column], errors="coerce")
            if (coerced.isna() & frame[column].notna()).any():
                bad.append(column)
        if bad:
            logger.debug("refusing %d numeric columns with text", len(bad))
            raise errors.SchemaError(
                f"non-numeric values in numeric columns: {bad}",
                {"columns": bad},
            )
