"""Carving the confirmation set `C` out of the development rows.

The final-evaluation rows are already held out by `Splitter`. This module
takes what is left (the development rows) and divides it into the
exploration set `X`, the confirmation set `C` and, for temporal data, an
embargo of rows dropped between them. The result is a pure function of the
data hash, the charter hash and the seed.

Units. Rows that share a group value, or are copies of one record, form one
unit and always land on the same side. For temporal data `C` is drawn as
contiguous time blocks inside the exploration period (it tests replication;
the forward set tests stability), with `embargo` rows dropped on each
side of every block so serial dependence cannot cross the boundary.
"""

import dataclasses
import hashlib
import logging
import math
from typing import Self

import numpy
import pandas

from scmle.contracts import errors
from scmle.runtime import randomness

logger = logging.getLogger(__name__)

MAX_FRACTION = 0.5
BLOCKS = 20
NO_DUPLICATE = -1
MIN_AUTOCORRELATION_VALUES = 8
MIN_UNITS = 2
COMPONENT = "custody.carve"
Folds = list[tuple[numpy.ndarray, numpy.ndarray]]


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Forest:
    """Union-find over row positions: each tree is one unit.

    Attributes:
        parent: Parent position of each row; a root is its own parent.
    """

    parent: numpy.ndarray

    @classmethod
    def of(cls, size: int) -> Self:
        """Starts with every row its own unit.

        Args:
            size: Number of rows.

        Returns:
            The forest of `size` single-row units.
        """
        return cls(parent=numpy.arange(size))

    def find(self, index: int) -> int:
        """Finds the root of a row's unit, compressing the path.

        Args:
            index: Row position.

        Returns:
            The position of the unit's root row.
        """
        parent = self.parent
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = int(parent[index])
        return index

    def union(self, a: int, b: int) -> None:
        """Merges the units of two rows, keeping the smaller root.

        Args:
            a: Position of the first row.
            b: Position of the second row.
        """
        first, second = self.find(a), self.find(b)
        if first != second:
            self.parent[max(first, second)] = min(first, second)

    def link(self, codes: numpy.ndarray) -> None:
        """Merges every row with the first row that has the same key code.

        Args:
            codes: Integer code of the key per row; a negative code means no
                key and is skipped.
        """
        first: dict[int, int] = {}
        for index, raw in enumerate(codes):
            code = int(raw)
            if code < 0:
                continue
            if code in first:
                self.union(first[code], index)
            else:
                first[code] = index


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Units:
    """The unit of each development row: rows that always share a side.

    Attributes:
        labels: Unit label per row (the smallest row index in its unit).
    """

    labels: numpy.ndarray

    @classmethod
    def label(
        cls,
        size: int,
        groups: numpy.ndarray | None,
        duplicates: numpy.ndarray | None,
    ) -> Self:
        """Labels each row with its unit: the smallest row index in its unit.

        Rows sharing a group value or a duplicate-group id are merged
        transitively, so a group that contains a copy of a record in another
        group pulls both groups into one unit.

        Args:
            size: Number of rows.
            groups: Group value per row, or None for no grouping.
            duplicates: Duplicate-group id per row (`NO_DUPLICATE` = none),
                or None for no duplicate information.

        Returns:
            The units, with one label per row.
        """
        forest = Forest.of(size)
        for keys, none in ((groups, None), (duplicates, NO_DUPLICATE)):
            if keys is None:
                continue
            codes = pandas.factorize(numpy.asarray(keys))[0]
            if none is not None:
                codes = numpy.where(numpy.asarray(keys) == none, -1, codes)
            forest.link(codes)
        return cls(labels=numpy.array([forest.find(i) for i in range(size)]))

    def pick(
        self,
        strata: numpy.ndarray,
        fraction: float,
        rng: numpy.random.Generator,
    ) -> numpy.ndarray:
        """Marks rows of randomly chosen whole units, stratum by stratum.

        In each stratum units are taken in random order until about
        `fraction` of the stratum's rows are marked; at least one unit is
        always left unmarked.

        Args:
            strata: Stratum label per row.
            fraction: Share of each stratum's rows to mark.
            rng: Random generator that orders the units.

        Returns:
            A boolean mask over the rows, True for the marked rows.
        """
        units = self.labels
        chosen = numpy.zeros(len(units), dtype=bool)
        for stratum in sorted(set(strata.tolist())):
            inside = strata == stratum
            members = numpy.unique(units[inside])
            target = round(fraction * int(inside.sum()))
            taken = 0
            for count, unit in enumerate(rng.permutation(members)):
                if taken >= target or count >= len(members) - 1:
                    break
                rows = units == unit
                chosen |= rows
                taken += int(rows.sum())
        return chosen

    def stratify(
        self,
        classes: numpy.ndarray | None,
        fraction: float,
        rng: numpy.random.Generator,
    ) -> numpy.ndarray:
        """Draws whole units for `C`, stratified by each unit's first label.

        Args:
            classes: Class label per development row, or None for one
                stratum.
            fraction: Share of development rows to place in `C`.
            rng: Random generator of the carve.

        Returns:
            Mask of the rows in `C`.
        """
        strata = (
            numpy.asarray(classes).astype(str)
            if classes is not None
            else numpy.full(len(self.labels), "all")
        )
        first = (
            pandas.Series(strata)
            .groupby(self.labels)
            .transform("first")
            .to_numpy()
        )
        return self.pick(first, fraction, rng)

    def draw(
        self,
        classes: numpy.ndarray | None,
        times: numpy.ndarray | None,
        fraction: float,
        embargo: int,
        rng: numpy.random.Generator,
    ) -> tuple[numpy.ndarray, numpy.ndarray, list[str]]:
        """Draws whole units for `C`: time blocks when `times` is given.

        Args:
            classes: Class label per development row (stratifies the draw;
                not used when `times` is given).
            times: Ordering value per development row, or None for a
                stratified draw.
            fraction: Share of development rows to place in `C`.
            embargo: Rows dropped around temporal blocks.
            rng: Random generator of the carve.

        Returns:
            Masks of the rows in `C` and of the embargoed rows, and the
            note of a temporal draw (none for a stratified one).
        """
        if times is None:
            dropped = numpy.zeros(len(self.labels), dtype=bool)
            return self.stratify(classes, fraction, rng), dropped, []
        inside, dropped = Times(values=numpy.asarray(times)).block(
            self, fraction, embargo, rng
        )
        note = (
            f"confirmation drawn as time blocks with an embargo of "
            f"{embargo} rows"
        )
        return inside, dropped, [note]

    def enclose(self, inside: numpy.ndarray) -> numpy.ndarray:
        """Moves any unit split between C and the rest wholly out of C.

        Args:
            inside: Boolean mask of rows in `C`; modified in place.

        Returns:
            The same `inside` array after the update.
        """
        units = self.labels
        for unit in numpy.unique(units[inside]):
            members = units == unit
            if not inside[members].all():
                inside[members] = False
        return inside


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Times:
    """The ordering value of each development row, for temporal carves.

    Attributes:
        values: Ordering value per row.
    """

    values: numpy.ndarray

    def choose(
        self,
        fraction: float,
        embargo: int,
        rng: numpy.random.Generator,
    ) -> tuple[numpy.ndarray, numpy.ndarray]:
        """Marks contiguous time blocks as `C`.

        Args:
            fraction: Share of rows to mark.
            embargo: Embargo in rows; blocks are at least `4 * embargo` rows
                long (and at least a twentieth of the rows).
            rng: Random generator that orders the blocks.

        Returns:
            A pair of the boolean mask of marked rows and the row positions
            in stable time order.
        """
        size = len(self.values)
        order = numpy.argsort(self.values, kind="stable")
        block = max(4 * embargo, math.ceil(size / BLOCKS), 1)
        starts = list(range(0, size, block))
        target = round(fraction * size)
        inside = numpy.zeros(size, dtype=bool)
        taken = 0
        for index in rng.permutation(len(starts)):
            if taken >= target or taken >= size - block:
                break
            rows = order[starts[index] : starts[index] + block]
            inside[rows] = True
            taken += len(rows)
        return inside, order

    @staticmethod
    def quarantine(
        inside: numpy.ndarray, order: numpy.ndarray, rows: int
    ) -> numpy.ndarray:
        """Finds rows within `rows` places (in time order) of a `C` row.

        Args:
            inside: Boolean mask of rows in `C`.
            order: Row positions in time order.
            rows: Embargo length in rows on each side of a `C` row.

        Returns:
            A boolean mask of the rows to drop, which excludes the `C` rows
            themselves. All False when `rows` is 0 or `C` is empty.
        """
        if rows == 0 or not inside.any():
            return numpy.zeros(len(inside), dtype=bool)
        flags = inside[order].astype(int)
        spread = numpy.convolve(
            flags, numpy.ones(2 * rows + 1, dtype=int), "full"
        )
        near = spread[rows : rows + len(flags)] > 0
        mask = numpy.zeros(len(inside), dtype=bool)
        mask[order] = near & ~inside[order]
        return mask

    def block(
        self,
        units: Units,
        fraction: float,
        embargo: int,
        rng: numpy.random.Generator,
    ) -> tuple[numpy.ndarray, numpy.ndarray]:
        """Draws `C` as contiguous time blocks of whole units.

        Args:
            units: The unit of each development row.
            fraction: Share of development rows to place in `C`.
            embargo: Rows dropped around the blocks.
            rng: Random generator of the carve.

        Returns:
            Masks of the rows in `C` and of the embargoed rows.
        """
        inside, order = self.choose(fraction, embargo, rng)
        inside = units.enclose(inside)
        return inside, self.quarantine(inside, order, embargo)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Dependence:
    """The serial dependence of a numeric series in time order.

    Attributes:
        values: Numeric series in time order.
    """

    values: numpy.ndarray

    def autocorrelation(self, limit: int) -> numpy.ndarray:
        """Computes the sample autocorrelation (biased, mean-removed).

        Args:
            limit: Largest lag.

        Returns:
            An array of length `limit` with the autocorrelation at lags
            1 to `limit`; zeros for a constant series.
        """
        series = numpy.asarray(self.values, dtype=float)
        series = series - series.mean()
        variance = float(series @ series)
        if variance == 0.0:
            return numpy.zeros(limit)
        return numpy.array(
            [
                float(series[:-lag] @ series[lag:]) / variance
                for lag in range(1, limit + 1)
            ]
        )

    def embargo(self, limit: int | None = None) -> int:
        """Embargo length from the measured serial dependence of the series.

        The embargo is the number of leading lags whose autocorrelation
        lies outside the large-sample 95 percent band for white noise,
        +-1.96/sqrt(n): the first lag inside the band ends it. Dependence
        that returns at a later lag (a seasonal peak) is not counted, and a
        series with no significant lag-1 autocorrelation measures 0. The
        band is a rule of thumb for a stationary series, not a guarantee
        that rows beyond the embargo are independent.

        Args:
            limit: Largest lag examined; defaults to a quarter of the
                length. Either way it is capped at half the length and at
                1000.

        Returns:
            The embargo in rows (0 for fewer than 8 values or a constant
            series). When every examined lag is outside the band, the
            largest lag examined.
        """
        size = len(self.values)
        if size < MIN_AUTOCORRELATION_VALUES:
            return 0
        lags = min(size // 4 if limit is None else limit, size // 2, 1000)
        band = 1.96 / math.sqrt(size)
        inside = numpy.abs(self.autocorrelation(lags)) <= band
        return int(numpy.argmax(inside)) if inside.any() else lags


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Carve:
    """The three-way division of the development rows.

    Attributes:
        exploration: Row ids of `X`, in development order.
        confirmation: Row ids of `C`, in development order.
        embargo: Row ids dropped from both sets.
        folds: Cross-validation folds as positions within `exploration`.
        notes: What was done and why.
    """

    exploration: numpy.ndarray
    confirmation: numpy.ndarray
    embargo: numpy.ndarray
    folds: Folds
    notes: tuple[str, ...]

    @staticmethod
    def derive(charter: str, data: str, seed: int) -> int:
        """Derives the run seed from the data, the charter and the seed.

        Args:
            charter: Hash of the charter.
            data: Hash of the data.
            seed: Seed from the charter.

        Returns:
            A 32-bit integer taken from the SHA-256 of all three inputs.
        """
        digest = hashlib.sha256(f"{data}|{charter}|{seed}".encode()).digest()
        return int.from_bytes(digest[:4], "big")

    @staticmethod
    def restrict(
        folds: Folds, ids: numpy.ndarray, kept: numpy.ndarray
    ) -> Folds:
        """Re-expresses folds over the exploration rows only.

        Every exploration row stays in the same validation fold it had
        before; carved-out rows disappear from both sides of every fold.

        Args:
            folds: Folds as `(fit, validation)` positions within `ids`.
            ids: Row ids of the development rows.
            kept: Row ids that remain, in their new order.

        Returns:
            The folds as positions within `kept`.

        Raises:
            ConfigError: If a validation fold would be left empty.
        """
        position = {int(row): index for index, row in enumerate(kept)}
        mapping = numpy.array([position.get(int(row), -1) for row in ids])
        restricted = []
        for fit, held in folds:
            fitted, validated = mapping[fit], mapping[held]
            fitted, validated = fitted[fitted >= 0], validated[validated >= 0]
            if not len(validated):
                logger.debug("carve refused: a validation fold left empty")
                raise errors.ConfigError(
                    "carving the confirmation set left a validation fold empty"
                )
            restricted.append((fitted, validated))
        return restricted

    @staticmethod
    def validate(
        size: int,
        fraction: float,
        **arrays: numpy.ndarray | None,
    ) -> None:
        """Validates the fraction and that every array is aligned.

        Args:
            size: Number of development rows.
            fraction: Requested share for `C`.
            arrays: Named optional arrays, each expected to have `size`
                entries.

        Raises:
            ValueError: If `fraction` is outside (0, `MAX_FRACTION`] or a
                given array does not have `size` entries.
        """
        if not 0 < fraction <= MAX_FRACTION:
            logger.debug("refused a confirmation fraction out of range")
            raise errors.InputError(f"fraction must be in (0, {MAX_FRACTION}]")
        for name, values in arrays.items():
            if values is not None and len(values) != size:
                logger.debug("refused %s: not aligned with the rows", name)
                raise errors.InputError(
                    f"{name} must have one entry per development row"
                )

    @classmethod
    def forgo(cls, ids: numpy.ndarray, folds: Folds, note: str) -> Self:
        """Builds a carve that leaves every development row in `X`.

        Args:
            ids: Row ids of the development rows.
            folds: Existing folds, kept unchanged.
            note: Why nothing was carved.

        Returns:
            A carve with empty `C` and embargo and `note` as its only note.
        """
        return cls(
            exploration=ids,
            confirmation=ids[:0],
            embargo=ids[:0],
            folds=folds,
            notes=(note,),
        )

    @classmethod
    def divide(
        cls,
        ids: numpy.ndarray,
        folds: Folds,
        *,
        fraction: float,
        seed: int,
        charter: str,
        data: str,
        labels: numpy.ndarray | None = None,
        groups: numpy.ndarray | None = None,
        times: numpy.ndarray | None = None,
        duplicates: numpy.ndarray | None = None,
        embargo: int = 0,
    ) -> Self:
        """Divides the development rows into `X`, `C` and the embargo.

        Errors raised by the helpers propagate. `validate` raises
        ValueError when `fraction` is outside (0, 0.5] or an array does not
        have one entry per development row. `restrict` raises ConfigError
        when the carve would leave a validation fold empty;
        `pipeline.Sealing.sequester` turns that refusal into a run with no
        confirmation set.

        Args:
            ids: Row ids of the development rows.
            folds: Existing folds as positions within `ids`.
            fraction: Share of development rows to place in `C`, in
                (0, 0.5].
            seed: Seed from the charter.
            charter: Hash of the charter (part of the pure function).
            data: Hash of the data (part of the pure function).
            labels: Class label per development row (stratifies the draw of
                whole units; not used when `times` is given).
            groups: Group value per development row.
            times: Ordering value per development row; given for temporal
                strategies, it switches the draw to contiguous blocks.
            duplicates: Duplicate-group id per development row (-1 = none).
            embargo: Rows dropped around temporal blocks (used only when
                `times` is given).

        Returns:
            The division, with folds restricted to `X`. When fewer than two
            units exist or nothing was drawn, `C` and the embargo are empty,
            every development row is in `X` and a note says so.
        """
        ids = numpy.asarray(ids)
        size = len(ids)
        cls.validate(
            size,
            fraction,
            labels=labels,
            groups=groups,
            times=times,
            duplicates=duplicates,
        )
        rng = randomness.Stream(
            seed=cls.derive(charter, data, seed), component=COMPONENT
        ).spawn()
        units = Units.label(size, groups, duplicates)
        inside, dropped, notes = units.draw(
            labels, times, fraction, embargo, rng
        )
        if len(numpy.unique(units.labels)) < MIN_UNITS or not inside.any():
            notes.append(
                "no confirmation set carved: too few units to separate"
            )
            inside[:] = False
            dropped[:] = False
        explored = ids[~inside & ~dropped]
        return cls(
            exploration=explored,
            confirmation=ids[inside],
            embargo=ids[dropped],
            folds=cls.restrict(folds, ids, explored),
            notes=tuple(notes),
        )
