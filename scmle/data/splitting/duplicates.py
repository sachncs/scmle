"""Finds rows that repeat one record.

Rows whose features match (numbers compared to six decimals, text exactly)
form a group. The splitter counts test rows that repeat a development record
(`splitters.Splitter.disclose`); a charter run's custody carve keeps each
group on one side; the duplicate detector reports them.
"""

from collections.abc import Sequence
import dataclasses
import logging

import numpy
import pandas

logger = logging.getLogger(__name__)

DECIMALS = 6
NOT_DUPLICATED = -1


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Record:
    """The feature columns that define one record.

    Attributes:
        columns: Feature columns whose values together identify a record.
    """

    columns: Sequence[str]

    def group(self, frame: pandas.DataFrame) -> numpy.ndarray:
        """Labels each row with the id of its duplicate group.

        Args:
            frame: The full dataset.

        Returns:
            An integer array aligned with the frame's rows. Rows with no
            copy get `NOT_DUPLICATED`; rows whose features match share one
            group id. An empty `columns` marks every row `NOT_DUPLICATED`.
        """
        if not self.columns:
            return numpy.full(len(frame), NOT_DUPLICATED)
        keyed = frame[list(self.columns)].copy()
        for column in keyed.columns:
            if pandas.api.types.is_float_dtype(keyed[column]):
                keyed[column] = keyed[column].round(DECIMALS)
            elif not pandas.api.types.is_numeric_dtype(keyed[column]):
                keyed[column] = keyed[column].astype(str)
        hashes = pandas.util.hash_pandas_object(keyed, index=False).to_numpy()
        codes, uniques = pandas.factorize(hashes)
        sizes = numpy.bincount(codes, minlength=len(uniques))
        labels = numpy.where(sizes[codes] > 1, codes, NOT_DUPLICATED)
        logger.debug(
            "duplicate groups over %d columns: %d rows repeat a record",
            len(self.columns),
            int((labels != NOT_DUPLICATED).sum()),
        )
        return labels
