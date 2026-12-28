"""Merkle roots over per-row content hashes.

The split manifest lists row ids, so a change to a value inside a row leaves
it unchanged. A root over the content of the rows of each set closes that:
the manifest then commits to the values as well as to which rows belong to
which set. The root does not reveal a value, and the manifest stores only the
root.

Each row is encoded as a canonical string (the row id, then every column in
frame order, `name=type:value`), so the same table gives the same bytes on
any platform: floats use the shortest round-trip `repr`, integers and
booleans their decimal text, missing values `null`, timestamps ISO 8601.
Leaves and inner nodes are hashed with different prefixes, and an odd node
is carried up unchanged rather than duplicated, so two different lists of
leaves cannot share a root.
"""

from collections.abc import Sequence
import dataclasses
import hashlib
import logging
import math
from typing import Any

import pandas

logger = logging.getLogger(__name__)

LEAF = b"\x00"
NODE = b"\x01"
SEPARATOR = "\x1f"
EMPTY_ROOT = hashlib.sha256(b"scmle.custody.merkle.empty").hexdigest()


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Cell:
    """One cell of a row, rendered as platform-independent text.

    Attributes:
        value: A cell value: None, NaT, NaN, a bool, int, float, Timestamp,
            numpy scalar or anything else (rendered with `str`).
    """

    value: Any

    def render(self) -> str:
        """Renders the cell as text tagged with its type.

        Returns:
            `null` for None, NaT or NaN; otherwise a type tag and the value
            (`b:`, `i:`, `f:` with the round-trip `repr`, `t:` ISO 8601, or
            `s:`).
        """
        value = self.value
        if value is None or value is pandas.NaT:
            return "null"
        if hasattr(value, "item") and not isinstance(value, pandas.Timestamp):
            value = value.item()
        if isinstance(value, float) and math.isnan(value):
            return "null"
        return Cell(value=value).tag()

    def tag(self) -> str:
        """Renders a present value as text tagged with its type.

        Returns:
            A type tag and the value (`b:`, `i:`, `f:` with the round-trip
            `repr`, `t:` ISO 8601, or `s:`).
        """
        value = self.value
        if isinstance(value, bool):
            return f"b:{int(value)}"
        if isinstance(value, int):
            return f"i:{value}"
        if isinstance(value, float):
            return f"f:{value!r}"
        if isinstance(value, pandas.Timestamp):
            return f"t:{value.isoformat()}"
        return f"s:{value}"


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Tree:
    """The Merkle tree over the content of a frame's rows.

    Attributes:
        frame: The dataset; columns are read in frame order.
    """

    frame: pandas.DataFrame

    @staticmethod
    def leaf(row: int, cells: Sequence[tuple[str, Any]]) -> str:
        """Hashes one row from its id and every `(column, value)` pair.

        Args:
            row: Position of the row in the dataset.
            cells: The `(column name, value)` pairs in frame order.

        Returns:
            The SHA-256 hex digest of the leaf tag followed by the row text.
        """
        text = SEPARATOR.join(
            [f"id={int(row)}"]
            + [f"{name}={Cell(value=value).render()}" for name, value in cells]
        )
        return hashlib.sha256(LEAF + text.encode("utf-8")).hexdigest()

    @staticmethod
    def combine(left: str, right: str) -> str:
        """Hashes two child nodes into their parent.

        Args:
            left: Hex digest of the left child.
            right: Hex digest of the right child.

        Returns:
            The SHA-256 hex digest of the node tag and both children.
        """
        return hashlib.sha256(
            NODE + bytes.fromhex(left) + bytes.fromhex(right)
        ).hexdigest()

    @classmethod
    def fold(cls, leaves: Sequence[str]) -> str:
        """Folds leaf hashes into a Merkle root.

        Args:
            leaves: Leaf hex digests, in the order they are combined.

        Returns:
            The root hex digest, or `EMPTY_ROOT` when there are no leaves.
        """
        level = list(leaves)
        if not level:
            return EMPTY_ROOT
        while len(level) > 1:
            paired = [
                cls.combine(level[i], level[i + 1])
                for i in range(0, len(level) - 1, 2)
            ]
            if len(level) % 2:
                paired.append(level[-1])
            level = paired
        return level[0]

    def leaves(self, ids: Sequence[int]) -> list[str]:
        """Hashes the rows of the frame at the given positions.

        Args:
            ids: Row positions to hash; sorted before use.

        Returns:
            One leaf hash per id, in ascending id order.
        """
        ordered = sorted(int(i) for i in ids)
        names = [str(c) for c in self.frame.columns]
        columns = [
            self.frame.iloc[ordered, k].tolist() for k in range(len(names))
        ]
        return [
            self.leaf(row, list(zip(names, cells, strict=True)))
            for row, cells in zip(
                ordered, zip(*columns, strict=True), strict=True
            )
        ]

    def root(self, ids: Sequence[int]) -> str:
        """Computes the Merkle root over the content of selected rows.

        Args:
            ids: Row positions to include.

        Returns:
            The root hex digest of the rows in ascending id order.
        """
        return self.fold(self.leaves(ids))
