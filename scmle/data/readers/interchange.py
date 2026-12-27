"""Tabular interchange: pandas, Arrow and Polars in, Arrow out.

Internally the framework computes on pandas frames, but the public surface is
Arrow-compatible: any object implementing the Arrow PyCapsule stream protocol
(`pyarrow.Table`, `polars.DataFrame`, ...) or exposing `to_pandas()` is
accepted wherever data is, and results can be exported as Arrow tables.
"""

import dataclasses
import logging
import pathlib
from typing import Any

import pandas
import pyarrow

from scmle.contracts import errors

logger = logging.getLogger(__name__)

ARROW_STREAM = "__arrow_c_stream__"


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Table:
    """An object that may be an in-memory table of a supported library.

    Attributes:
        data: Any object: a pandas DataFrame, `pyarrow.Table`, Polars
            DataFrame or LazyFrame, an object with the Arrow stream protocol,
            or something that is not a table at all (such as a path).
    """

    data: Any

    def tabular(self) -> bool:
        """Reports whether the data looks like an in-memory table (not a path).

        Returns:
            True if the data is a pandas DataFrame or exposes the Arrow stream
            protocol, `to_pandas()` or `collect()`; False otherwise.
        """
        return (
            isinstance(self.data, pandas.DataFrame)
            or hasattr(self.data, ARROW_STREAM)
            or hasattr(self.data, "to_pandas")
            or hasattr(self.data, "collect")
        )

    def frame(self) -> pandas.DataFrame:
        """Converts the in-memory table to a pandas DataFrame.

        Returns:
            A pandas DataFrame (a copy for pandas input).

        Raises:
            DataError: If the data is not tabular.
        """
        data = self.data
        if isinstance(data, pandas.DataFrame):
            return data.copy()
        if hasattr(data, "collect"):  # Polars LazyFrame and similar.
            logger.debug("collecting a lazy table")
            data = data.collect()
        frame: pandas.DataFrame
        if isinstance(data, pyarrow.Table):
            frame = data.to_pandas()
            return frame
        if hasattr(data, ARROW_STREAM):
            frame = pyarrow.table(data).to_pandas()
            return frame
        if hasattr(data, "to_pandas"):
            frame = data.to_pandas()
            return frame
        if isinstance(data, (str, pathlib.Path)):
            logger.debug("a path was given where an in-memory table is read")
            raise errors.DataError("paths are read with the dataset loader")
        logger.debug("type %s is not a table", type(data).__name__)
        raise errors.DataError(f"unsupported table type {type(data).__name__}")
