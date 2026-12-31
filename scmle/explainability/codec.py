"""The frame-to-float codec shap's maskers read (`shapley.Permutation`).

shap's maskers take float arrays; a frame with text or categorical
columns is encoded as level codes and decoded back, with its dtypes,
before the model scores it.
"""

import dataclasses
import logging
from typing import Self

import numpy
import pandas

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Codec:
    """Maps a frame to a float array and back, for shap's maskers.

    Attributes:
        columns: The column names, in order.
        dtypes: The original dtype of each column.
        levels: For each non-numeric column, its values in code order.
    """

    columns: tuple[str, ...]
    dtypes: pandas.Series
    levels: dict[str, numpy.ndarray]

    @classmethod
    def fit(cls, frame: pandas.DataFrame) -> Self:
        """Learns the codes of every non-numeric column.

        Args:
            frame: Every row the codec will see.

        Returns:
            The codec.
        """
        levels = {
            str(name): pandas.unique(frame[name].to_numpy())
            for name in frame.columns
            if not pandas.api.types.is_numeric_dtype(frame[name])
        }
        return cls(
            columns=tuple(frame.columns), dtypes=frame.dtypes, levels=levels
        )

    def encode(self, frame: pandas.DataFrame) -> numpy.ndarray:
        """The frame as floats, non-numeric columns as their codes.

        Args:
            frame: Rows with the codec's columns.

        Returns:
            A float array, one column per column.
        """
        coded = frame.copy()
        for name, values in self.levels.items():
            lookup = pandas.Index(values)
            coded[name] = lookup.get_indexer(frame[name].to_numpy())
        return coded.to_numpy(dtype=float)

    def decode(self, rows: numpy.ndarray) -> pandas.DataFrame:
        """The frame a float array encodes.

        Args:
            rows: An array from `encode` (or a masked mix of such rows).

        Returns:
            The rows with the original columns and dtypes.
        """
        frame = pandas.DataFrame(rows, columns=list(self.columns))
        for name, values in self.levels.items():
            frame[name] = values[frame[name].to_numpy().astype(int)]
        cast = {
            name: kind
            for name, kind in self.dtypes.items()
            if kind != frame[name].dtype
        }
        return frame.astype(cast) if cast else frame
