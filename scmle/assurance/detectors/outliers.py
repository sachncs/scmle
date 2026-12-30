"""Outlier triage: what is it, not how far out is it.

A distance score only ranks candidates. The class of a row comes from
provenance the caller supplies (the field records):

* `error`: a value outside the field's declared instrument range, or a row
  that violates a declared cross-field contract. Such rows are classed even
  when their distance score is unremarkable.
* `population`: a value outside the range that defines the target
  population.
* `real_extreme`: a ranked candidate that lies inside the instrument range,
  breaks no contract and whose column is attested as able to produce real
  extremes.
* `unclassified`: any other ranked candidate; it is kept, never dropped.

Rows that are neither candidates nor violations get `none`. Without
provenance every candidate is `unclassified` and the result is `unverified`.
Candidates are ranked with the maximum robust z-score over columns
(median and normal-consistent MAD). The candidate cutoff only selects whom
to look at and never assigns a class.
"""

from collections.abc import Callable
from collections.abc import Mapping
import dataclasses
import logging
from typing import TypedDict

import numpy
import pandas

from scmle.contracts import errors

logger = logging.getLogger(__name__)

MAD_SCALE = 1.4826
CANDIDATE_Z = 6.0
CLASSES = ("error", "population", "real_extreme", "unclassified", "none")


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Pedigree:
    """What is known about one numeric field.

    Attributes:
        instrument: (low, high) the instrument or write path can
            produce; None if unknown. Bounds are inclusive.
        population: (low, high) that defines the target population;
            None if unknown.
        possible: True if a named source attests that genuine
            extreme values occur; None if unknown.
    """

    instrument: tuple[float, float] | None = None
    population: tuple[float, float] | None = None
    possible: bool | None = None


Contract = Callable[[pandas.DataFrame], pandas.Series]


class Summary(TypedDict):
    """The JSON summary of a triage.

    Attributes:
        counts: Rows per class.
        tier: `attested` if any provenance was used, else `unverified`.
    """

    counts: dict[str, int]
    tier: str


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Triage:
    """Class of every row.

    Attributes:
        classes: One of `CLASSES` per row, aligned with the frame.
        scores: Maximum robust z-score per row (ranking only).
        candidates: Rows whose score reached the cutoff.
        tier: `attested` if any provenance was used, else `unverified`.
    """

    classes: pandas.Series
    scores: pandas.Series
    candidates: pandas.Series
    tier: str

    def counts(self) -> dict[str, int]:
        """Counts the rows of each class.

        Returns:
            Class -> number of rows, for every name in `CLASSES`.
        """
        counted = self.classes.value_counts()
        return {name: int(counted.get(name, 0)) for name in CLASSES}

    def summary(self) -> Summary:
        """Summarises the triage.

        Returns:
            A JSON-ready mapping of the rows per class and the tier.
        """
        return {"counts": self.counts(), "tier": self.tier}


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Provenance:
    """The field records and contracts that class a row.

    Attributes:
        fields: Field name -> provenance; fields absent are unknown, and
            None means none is known.
        contracts: Name -> function returning a boolean Series that is True
            where a cross-field contract is violated, or None.
        cutoff: Robust-z value from which a row is a ranked candidate.
    """

    fields: Mapping[str, Pedigree] | None = None
    contracts: Mapping[str, Contract] | None = None
    cutoff: float = CANDIDATE_Z

    @staticmethod
    def standardize(series: pandas.Series) -> pandas.Series:
        """Computes the absolute robust z-score of a series.

        Args:
            series: Numeric values.

        Returns:
            `|x - median| / (1.4826 * MAD)` per value, or all zeros where
            the spread is zero or not finite. Missing values score zero.
        """
        values = series.astype(float)
        centre = float(values.median())
        mad = MAD_SCALE * float((values - centre).abs().median())
        if not numpy.isfinite(mad) or mad == 0.0:
            return pandas.Series(0.0, index=series.index)
        return ((values - centre).abs() / mad).fillna(0.0)

    @staticmethod
    def outside(
        series: pandas.Series, bounds: tuple[float, float]
    ) -> pandas.Series:
        """Flags values that lie outside inclusive bounds.

        Args:
            series: Numeric values.
            bounds: Low and high limits, both allowed.

        Returns:
            True where a non-missing value is below the low or above the
            high limit.
        """
        low, high = bounds
        values = series.astype(float)
        return ((values < low) | (values > high)) & values.notna()

    def triage(self, frame: pandas.DataFrame) -> Triage:
        """Classes every row by provenance.

        Args:
            frame: Exploration rows.

        Returns:
            The triage. A numeric column without provenance still ranks
            candidates but cannot produce `error`, `population` or
            `real_extreme`.

        Raises:
            InputError: If `fields` names a column the frame lacks, or a
                contract does not return a boolean Series.
        """
        known = dict(self.fields or {})
        numeric = [
            str(c)
            for c in frame.columns
            if pandas.api.types.is_numeric_dtype(frame[c])
            and not pandas.api.types.is_bool_dtype(frame[c])
        ]
        # The largest robust z-score of each row; zeros without numeric
        # columns.
        if numeric:
            scores = pandas.concat(
                [self.standardize(frame[c]) for c in numeric], axis=1
            ).max(axis=1)
        else:
            scores = pandas.Series(0.0, index=frame.index)
        candidate = scores >= self.cutoff
        error = pandas.Series(data=False, index=frame.index)
        population = pandas.Series(data=False, index=frame.index)
        permitted = pandas.Series(data=False, index=frame.index)
        for name, info in known.items():
            if name not in frame.columns:
                logger.debug("refused provenance for an unknown column")
                raise errors.InputError(
                    f"provenance names unknown column '{name}'"
                )
            if info.instrument is not None:
                error |= self.outside(frame[name], info.instrument)
            if info.population is not None:
                population |= self.outside(frame[name], info.population)
            if info.possible:
                z = self.standardize(frame[name])
                permitted |= z >= self.cutoff
        for check in (self.contracts or {}).values():
            violated: object = check(frame)
            if (
                not isinstance(violated, pandas.Series)
                or violated.dtype != bool
            ):
                logger.debug("refused a contract that is not a boolean Series")
                raise errors.InputError(
                    "a contract must return a boolean Series"
                )
            error |= violated.reindex(frame.index, fill_value=False)
        classes = pandas.Series("none", index=frame.index, dtype=object)
        classes[candidate] = "unclassified"
        classes[candidate & permitted & ~error & ~population] = "real_extreme"
        classes[population] = "population"
        classes[error] = "error"
        tier = "attested" if known or self.contracts else "unverified"
        return Triage(
            classes=classes, scores=scores, candidates=candidate, tier=tier
        )

    def misrecorded(self, frame: pandas.DataFrame) -> pandas.Series:
        """Flags the rows classed `error` by provenance.

        Args:
            frame: Exploration rows.

        Returns:
            A boolean per row on the index of `frame`.
        """
        result = self.triage(frame)
        return pandas.Series(
            (result.classes == "error").to_numpy(dtype=bool),
            index=frame.index,
        )
