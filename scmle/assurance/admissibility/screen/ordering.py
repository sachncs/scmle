"""The share of runs of one column along many orders, counted at once.

`records.Grouping.runs` seeks the order along which a column's value changes
least often. Along the order of a key (rows by key, then by the value), every
distinct (key, value) pair is one stretch of rows, so with `D` such pairs, `B`
blocks of one key and `V` levels of the value, the value changes `D - B` times
inside the blocks and once more at each boundary where the largest value of one
block differs from the smallest of the next. The share `records.Grouping.runs`
compares is `(changes + 1) / D`, so a table of (block, level) counts, or a sort
of the (key, value) codes, gives it exactly (`Ranks.shares`), and `Orders.floor`
bounds it from below from `B`, `V` and the rows alone, so an order that cannot
beat the share expected along an unrelated order is never counted. Neither reads
the outcome, so the target-mean test on the chosen groups stays valid.
"""

import dataclasses
import logging

import numpy

logger = logging.getLogger(__name__)

# Most orders counted together: at 2,000 rows, 256 orders hold 4 MB per
# int64 array, so the counts run in numpy rather than one Python call per
# order, in bounded memory. A table is counted only when it has no more
# cells than rows, so a chunk's table is no larger than its codes.
STACK = 256


# Most rows whose positions fit 16 bits, kept as `uint16` so the shared
# sorts of a wide table (`Orders.arrange`) hold 2 bytes a cell, not 8;
# codes below it are sorted as `uint16`, which numpy sorts stably by radix.
RADIX = 2**16


DENSE = 64


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Orders:
    """The key codes of many orders of the rows, one row per order.

    Attributes:
        keys: Key codes of each order, one row per order.
    """

    keys: numpy.ndarray

    def arrange(self) -> numpy.ndarray:
        """Sorts the rows of each order stably by key.

        Returns:
            Row positions per order, in key order (ties by position), as the
            narrowest unsigned type that holds them.
        """
        keys = self.keys
        found = numpy.empty(keys.shape, Orders.narrow(keys.shape[1]))
        for start in range(0, len(keys), STACK):
            part = keys[start : start + STACK]
            found[start : start + STACK] = numpy.argsort(
                part, axis=1, kind="stable"
            )
        return found

    @staticmethod
    def restrict(sorts: numpy.ndarray, held: numpy.ndarray) -> numpy.ndarray:
        """Keeps the held rows of each order's key order, renumbered.

        Args:
            sorts: Each order's rows in key order (`Orders.arrange`).
            held: Whether each row is kept.

        Returns:
            Each order's kept rows in key order, as positions among the kept
            rows; what `arrange` gives on the kept rows' keys.
        """
        position = numpy.cumsum(held) - 1
        kept = sorts[held[sorts]].reshape(len(sorts), -1)
        found: numpy.ndarray = position[kept].astype(sorts.dtype)
        return found

    @staticmethod
    def narrow(rows: int) -> str:
        """The unsigned type that holds positions below `rows`.

        Args:
            rows: Rows, an upper bound on every position.

        Returns:
            `uint16` up to `RADIX` rows, `int64` beyond.
        """
        return "uint16" if rows <= RADIX else "int64"

    @staticmethod
    def floor(levels: int, blocks: numpy.ndarray, rows: int) -> numpy.ndarray:
        """Bounds from below the share of each order, from counts alone.

        With `D` distinct (key, value) pairs the value changes at least
        `D - B` times (inside the blocks) and visits all `V` levels, so
        `changes + 1 >= max(V, D - B + 1)`. Every level and every block holds a
        pair, and there are at most `rows` pairs, so `D` lies in
        `[max(B, V), rows]`; `max(V, D - B + 1) / D` falls in `D` up to
        `V + B - 1` and rises after it, so the share is at least
        `V / (V + B - 1)` when `V + B - 1 <= rows`, else
        `max(V, rows - B + 1) / rows`. The bound only falls as `B` grows, so a
        block count taken on more rows (a column's gaps left out) is still a
        bound.

        Args:
            levels: Distinct values of the column (`V`).
            blocks: Distinct keys of each order (`B`), or an upper bound.
            rows: Rows the column holds.

        Returns:
            One lower bound per order.
        """
        pairs = numpy.minimum(rows, levels + blocks - 1).astype("float64")
        changes = numpy.maximum(levels, pairs - blocks + 1)
        bounds: numpy.ndarray = changes / pairs
        return bounds


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Ranks:
    """One column's value ranks per row.

    Attributes:
        codes: The column's value ranks per row, in `[0, levels)`.
        levels: Distinct values of the column.
    """

    codes: numpy.ndarray
    levels: int

    def shares(
        self,
        keys: numpy.ndarray,
        blocks: numpy.ndarray,
        sorts: numpy.ndarray | None = None,
    ) -> numpy.ndarray:
        """The exact share of runs of a column along each order.

        Equal to `(changes + 1) / (changes or key moves + 1)` along the rows
        sorted by key, then by value, as `records.Grouping.runs` defines it: the
        second count is `D - 1`, and the first is `D - B` plus the boundaries
        between consecutive blocks (an empty key code is no block) whose largest
        and smallest values differ. An order whose (block, level) table is no
        larger than the rows is counted from that table (`count`), without a
        sort; a larger one by sorting its (key, value) codes (`sweep`).

        Args:
            keys: Key codes of each order, one row per order.
            blocks: An upper bound on each order's key codes, plus one.
            sorts: Each order's rows sorted stably by key
                (`Orders.arrange`), shared by every column; None sorts them
                here.

        Returns:
            One share per order.
        """
        found = numpy.empty(len(keys))
        small = blocks * self.levels <= len(self.codes)
        where = numpy.flatnonzero(small)
        for start in range(0, len(where), STACK):
            part = where[start : start + STACK]
            found[part] = self.count(keys[part], blocks[part])
        where = numpy.flatnonzero(~small)
        for start in range(0, len(where), STACK):
            part = where[start : start + STACK]
            rows = (
                Orders(keys=keys[part]).arrange()
                if sorts is None
                else sorts[part]
            )
            found[part] = self.sweep(keys[part], rows)
        return found

    def sweep(
        self,
        keys: numpy.ndarray,
        sorts: numpy.ndarray,
    ) -> numpy.ndarray:
        """The share of runs along a chunk of orders, by sorting their codes.

        The code `key x V + rank` sorts as the rows sorted by key, then by
        value, so the value changes where adjacent ranks differ and the
        distinct pairs are the distinct codes. Read along the rows already in
        key order, only the stretches of tied keys are out of order, which a
        merge sort finishes in about one pass where the ties are short, and
        codes below `RADIX` sort by radix.

        Args:
            keys: Key codes of each order in the chunk, one row per order.
            sorts: Each order's rows in key order (`Orders.arrange`).

        Returns:
            One share per order of the chunk.
        """
        ranks, levels = self.codes, self.levels
        codes = numpy.take_along_axis(keys, sorts, axis=1).astype("int64")
        codes = codes * levels + ranks[sorts]
        if codes.size and int(codes.max()) < RADIX:
            codes = codes.astype("uint16")
        codes.sort(axis=1, kind="stable")
        distinct = (
            numpy.count_nonzero(codes[:, 1:] != codes[:, :-1], axis=1) + 1
        )
        held = codes % levels
        changes = numpy.count_nonzero(held[:, 1:] != held[:, :-1], axis=1)
        found: numpy.ndarray = (changes + 1) / distinct
        return found

    def count(
        self,
        keys: numpy.ndarray,
        blocks: numpy.ndarray,
    ) -> numpy.ndarray:
        """The share of runs along a chunk of orders, from one count table.

        Args:
            keys: Key codes of each order in the chunk, one row per order.
            blocks: An upper bound on each order's key codes, plus one.

        Returns:
            One share per order of the chunk.
        """
        ranks, levels = self.codes, self.levels
        width = blocks.astype("int64")
        starts = numpy.concatenate(([0], numpy.cumsum(width)[:-1]))
        cells = (starts[:, None] + keys.astype("int64")) * levels + ranks[
            None, :
        ]
        table = numpy.bincount(
            cells.ravel(), minlength=int(width.sum()) * levels
        )
        held = table.reshape(-1, levels) > 0
        owner = numpy.repeat(numpy.arange(len(keys)), width)
        present = held.any(axis=1)
        first = held.argmax(axis=1)
        last = levels - 1 - held[:, ::-1].argmax(axis=1)
        distinct = numpy.bincount(
            owner, weights=held.sum(axis=1), minlength=len(keys)
        ).astype("int64")
        full = numpy.bincount(owner[present], minlength=len(keys))
        live = numpy.flatnonzero(present)
        same = owner[live[1:]] == owner[live[:-1]]
        differ = same & (last[live[:-1]] != first[live[1:]])
        breaks = numpy.bincount(owner[live[1:]][differ], minlength=len(keys))
        changes = distinct - full + breaks
        found: numpy.ndarray = (changes + 1) / distinct
        return found

    def label(self, key: numpy.ndarray) -> numpy.ndarray:
        """Numbers the runs of one value along one order.

        Args:
            key: Key codes of the order.

        Returns:
            A run label per row, along the rows sorted by key, then by value,
            then by position.
        """
        ranks = self.codes
        order = numpy.lexsort((ranks, key))
        held = ranks[order]
        steps = numpy.concatenate(([True], held[1:] != held[:-1]))
        labels = numpy.empty(len(ranks), dtype="int64")
        labels[order] = numpy.cumsum(steps) - 1
        return labels
