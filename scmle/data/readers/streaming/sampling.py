"""One pass that locks test rows by position hash and samples the rest."""

import dataclasses
import logging

import numpy
import pandas

from scmle.contracts import errors
from scmle.data.readers.streaming import feed

logger = logging.getLogger(__name__)

SPLIT_COLUMN = "split_side"
DEVELOPMENT = 0
LOCKED = 1
SAMPLE_SHARE = 0.5
MIN_SAMPLE_ROWS = 1_000
MIX = numpy.uint64(0x9E3779B97F4A7C15)
MIX_A = numpy.uint64(0xBF58476D1CE4E5B9)
MIX_B = numpy.uint64(0x94D049BB133111EB)
SALT = 7919


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Totals:
    """What one pass over the file saw.

    Attributes:
        rows: All rows in the file.
        locked: Rows assigned to the locked test partition.
        sample: Development rows kept in memory.
        locked_sample: Locked rows kept in memory.
    """

    rows: int
    locked: int
    sample: int
    locked_sample: int


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Sampler:
    """Locks rows by a hash of their position and samples the rest.

    Attributes:
        fraction: Share of rows assigned to the locked side, between 0 and 1.
        seed: Seed of the position hash.
        development: Maximum development rows kept in memory.
        locked: Maximum locked rows kept in memory.
    """

    fraction: float
    seed: int
    development: int = MIN_SAMPLE_ROWS
    locked: int = MIN_SAMPLE_ROWS // 4

    @classmethod
    def budget(
        cls, columns: int, gigabytes: float, fraction: float, seed: int
    ) -> "Sampler":
        """Builds a sampler whose caps fit a memory budget.

        Args:
            columns: Number of columns in the table.
            gigabytes: Memory budget in gigabytes.
            fraction: Share of rows assigned to the locked side.
            seed: Seed of the position hash.

        Returns:
            The sampler whose development and locked caps use half the
            budget (8 bytes per cell), split by `fraction`; each cap has a
            floor of 1,000 and 250 rows respectively.
        """
        cells = max(columns, 1) * feed.BYTES_PER_CELL
        rows = int(gigabytes * 1e9 * SAMPLE_SHARE / cells)
        development = max(int(rows * (1 - fraction)), MIN_SAMPLE_ROWS)
        locked = max(int(rows * fraction), MIN_SAMPLE_ROWS // 4)
        logger.debug(
            "sampling caps of %d development and %d locked rows",
            development,
            locked,
        )
        return cls(
            fraction=fraction,
            seed=seed,
            development=development,
            locked=locked,
        )

    def scramble(
        self, positions: numpy.ndarray, salt: int = 0
    ) -> numpy.ndarray:
        """A deterministic number in [0, 1) for each row position (SplitMix64).

        Args:
            positions: Integer row positions (zero-based) to hash.
            salt: Added to the seed to select another hash stream; different
                streams give different, independent-looking values for the
                same position.

        Returns:
            A float64 array with one value in [0, 1) per entry of
            `positions`, in the same order.
        """
        stream = numpy.uint64(self.seed + salt + 1)
        with numpy.errstate(over="ignore"):
            z = positions.astype(numpy.uint64) + MIX * stream
            z = (z ^ (z >> numpy.uint64(30))) * MIX_A
            z = (z ^ (z >> numpy.uint64(27))) * MIX_B
            z = z ^ (z >> numpy.uint64(31))
        unit: numpy.ndarray = (z >> numpy.uint64(11)).astype(
            numpy.float64
        ) / float(1 << 53)
        return unit

    def allot(self, positions: numpy.ndarray) -> numpy.ndarray:
        """Assigns each row position to development (0) or locked (1).

        Args:
            positions: Integer row positions (zero-based).

        Returns:
            An integer array, one entry per position: 1 (locked) where the
            position's hash is below the fraction, otherwise 0
            (development).
        """
        return (self.scramble(positions) < self.fraction).astype(int)

    @staticmethod
    def retain(
        buffer: pandas.DataFrame | None, batch: pandas.DataFrame, cap: int
    ) -> pandas.DataFrame:
        """Merges a batch into a buffer, keeping the `cap` lowest-priority rows.

        Args:
            buffer: Rows kept so far, or None if there are none.
            batch: New rows to merge in.
            cap: Maximum number of rows to keep.

        Returns:
            The merged frame; when it exceeds `cap` rows, only the `cap` rows
            with the smallest `priority` value remain.
        """
        merged = batch if buffer is None else pandas.concat([buffer, batch])
        if len(merged) > cap:
            merged = merged.nsmallest(cap, "priority")
        return merged

    def sweep(self, source: feed.Feed) -> tuple[pandas.DataFrame, Totals]:
        """One pass: hash-assign every row, keep a priority sample of each side.

        Args:
            source: The table to read.

        Returns:
            The kept rows with a `split_side` column, ordered by sampling
            priority, and the totals of the pass.

        Raises:
            DataError: If either side ends up with no rows.
        """
        development: pandas.DataFrame | None = None
        locked: pandas.DataFrame | None = None
        offset = 0
        total = 0
        for batch in source.batches():
            positions = numpy.arange(offset, offset + len(batch))
            offset += len(batch)
            side = self.allot(positions)
            total += int(side.sum())
            priority = self.scramble(positions, SALT)
            tagged = batch.assign(**{SPLIT_COLUMN: side, "priority": priority})
            development = self.retain(
                development, tagged[side == DEVELOPMENT], self.development
            )
            locked = self.retain(locked, tagged[side == LOCKED], self.locked)
        if (
            development is None
            or locked is None
            or development.empty
            or locked.empty
        ):
            logger.debug("refused to split a file of %d rows", offset)
            raise errors.DataError("the file is too small to split")
        kept = pandas.concat([development, locked]).sort_values("priority")
        kept = kept.drop(columns="priority").reset_index(drop=True)
        logger.info(
            "streamed %d rows: %d locked, kept %d development and %d locked",
            offset,
            total,
            len(development),
            len(locked),
        )
        return kept, Totals(
            rows=offset,
            locked=total,
            sample=len(development),
            locked_sample=len(locked),
        )
