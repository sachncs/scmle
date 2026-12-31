"""`Mask`, the first step of every categorical encoder.

A fitted encoder is pickled into the bundle, and scikit-learn's encoders
keep every level they saw, the rarest included (`categories_`,
`infrequent_categories_`). `Mask` replaces each level seen in fewer than
`artifacts.FLOOR` fitted rows by its `artifacts.Cloak.token` before the encoder
sees it, so the encoder stores the token, never the name. At prediction the
same level gets the same token and the encoder maps it exactly as it did in
training.
"""

import logging
from typing import Any
from typing import Self

import numpy
import pandas
from sklearn import base

from scmle.contracts import artifacts
from scmle.contracts import errors

logger = logging.getLogger(__name__)


class Mask(base.TransformerMixin, base.BaseEstimator):
    """Replaces rare categorical levels by their tokens.

    Attributes:
        floor: Fewest fitted rows a level needs to keep its name.
        salt: Hex token key (after `fit`).
        hidden: Per column, the tokens of its rare levels (after `fit`).
        named: Per column, the levels kept by name (after `fit`).
        feature_names_in_: The fitted column names.
        n_features_in_: The number of fitted columns.
    """

    def __init__(self, floor: int = artifacts.FLOOR) -> None:
        """Initialises the step.

        Args:
            floor: Fewest fitted rows a level needs to keep its name.
        """
        self.floor = floor

    @staticmethod
    def frame(values: Any) -> pandas.DataFrame:
        """Reads a 2-D block as a frame.

        Args:
            values: A frame or an array-like block.

        Returns:
            A frame; a block without names gets its positions as names.
        """
        if isinstance(values, pandas.DataFrame):
            return values
        return pandas.DataFrame(numpy.asarray(values, dtype=object))

    def fit(self, values: Any, target: Any = None) -> Self:  # noqa: ARG002 -- scikit-learn's fit signature
        """Learns which levels are rare.

        Args:
            values: The categorical block.
            target: Unused.

        Returns:
            This step.
        """
        frame = self.frame(values)
        counts = {
            str(c): {
                str(level): int(count)
                for level, count in frame[c]
                .dropna()
                .astype(str)
                .value_counts()
                .items()
            }
            for c in frame.columns
        }
        self.salt = artifacts.Cloak.derive(counts).key
        self.hidden = {}
        self.named = {}
        for column, levels in counts.items():
            stored = artifacts.Cloak(key=self.salt).conceal(levels, self.floor)
            self.named[column] = sorted(k for k, v in stored.items() if k == v)
            self.hidden[column] = sorted(v for k, v in stored.items() if k != v)
        self.feature_names_in_ = numpy.asarray(
            [str(c) for c in frame.columns], dtype=object
        )
        self.n_features_in_ = frame.shape[1]
        return self

    def cover(self, column: str, values: pandas.Series) -> pandas.Series:
        """Replaces the rare levels of one column by their tokens.

        Args:
            column: The fitted column name.
            values: Its values.

        Returns:
            `values` unchanged when the column had no rare level; otherwise
            every present value as text, rare levels as their tokens.
        """
        hidden = set(self.hidden[column])
        if not hidden:
            return values
        named = set(self.named[column])
        present = values.notna()
        text = values.astype(object).where(present, numpy.nan)
        text[present] = (
            values[present]
            .astype(str)
            .map(lambda value: self.swap(str(value), named, hidden))
        )
        return text

    def swap(self, value: str, named: set[str], hidden: set[str]) -> str:
        """Replaces one level by its token when the level is rare.

        Args:
            value: The level as text.
            named: The column's levels kept by name.
            hidden: The tokens of the column's rare levels.

        Returns:
            The level's token when that token is among `hidden`; otherwise
            the level unchanged.
        """
        if value in named:
            return value
        masked = artifacts.Cloak(key=self.salt).token(value)
        return masked if masked in hidden else value

    def transform(self, values: Any) -> pandas.DataFrame:
        """Replaces rare levels by their tokens.

        Args:
            values: A block with the fitted columns, in order.

        Returns:
            The block as a frame named by the fitted columns.

        Raises:
            InputError: If the block has a different number of columns.
        """
        frame = self.frame(values)
        if frame.shape[1] != self.n_features_in_:
            logger.debug(
                "Mask refused %d columns, fitted on %d",
                frame.shape[1],
                self.n_features_in_,
            )
            raise errors.InputError(
                f"Mask was fitted on {self.n_features_in_} columns, "
                f"got {frame.shape[1]}"
            )
        names = [str(c) for c in self.feature_names_in_]
        return pandas.DataFrame(
            {
                name: self.cover(name, frame.iloc[:, index])
                for index, name in enumerate(names)
            },
            index=frame.index,
        )

    def get_feature_names_out(
        self,
        input_features: Any = None,  # noqa: ARG002 -- scikit-learn's naming signature
    ) -> numpy.ndarray:
        """Names the output columns as the fitted ones.

        Args:
            input_features: Unused; the fitted names are returned.

        Returns:
            The fitted column names.
        """
        return numpy.asarray(self.feature_names_in_, dtype=object)
