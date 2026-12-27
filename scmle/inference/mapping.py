"""Explicit column-name policy applied to incoming inference data."""

import dataclasses
import logging

import pandas

from scmle.contracts import errors

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Mapper:
    """Explicit policy for reconciling incoming column names with a schema.

    Nothing is renamed implicitly: the default policy requires exact names.

    Attributes:
        renames: Incoming name -> expected name.
        insensitive: Match remaining columns ignoring letter case.
        whitespace: Match remaining columns ignoring surrounding
            whitespace.
    """

    renames: dict[str, str] = dataclasses.field(default_factory=dict)
    insensitive: bool = False
    whitespace: bool = False

    def normalize(self, name: str) -> str:
        """Applies the matching normalizations to a column name.

        Args:
            name: The column name.

        Returns:
            The name stripped of surrounding whitespace when
            `whitespace` is set and lower-cased when `insensitive`
            is set.
        """
        if self.whitespace:
            name = name.strip()
        return name.lower() if self.insensitive else name

    def apply(
        self, frame: pandas.DataFrame, expected: list[str]
    ) -> pandas.DataFrame:
        """Renames incoming columns according to the policy.

        Columns already named as expected are kept. Another column is renamed
        by an explicit entry of `renames` first, then, if either matching
        option is set, by its normalized name; columns that match neither way
        are left unchanged.

        Args:
            frame: Incoming data (not modified).
            expected: Column names the model expects.

        Returns:
            A renamed copy of the frame whose matching columns carry the
            expected names.

        Raises:
            SchemaError: If a rename target is not an expected column, two
                incoming columns map to the same expected column, or a
                mapped name is already a column of the frame.
        """
        unknown = sorted(set(self.renames.values()) - set(expected))
        if unknown:
            logger.debug(
                "refusing %d rename targets not in the schema", len(unknown)
            )
            raise errors.SchemaError(
                f"rename targets not in the model schema: {unknown}",
                {"unknown": unknown},
            )
        keyed = {self.normalize(name): name for name in expected}
        mapping: dict[str, str] = {}
        for column in map(str, frame.columns):
            if column in expected:
                continue
            target = self.renames.get(column)
            if target is None and (self.insensitive or self.whitespace):
                target = keyed.get(self.normalize(column))
            if target is not None:
                mapping[column] = target
        targets = list(mapping.values())
        clashes = sorted({t for t in targets if targets.count(t) > 1})
        clashes += [t for t in mapping.values() if t in frame.columns]
        if clashes:
            logger.debug("refusing an ambiguous column mapping")
            raise errors.SchemaError(
                f"ambiguous column mapping onto {sorted(set(clashes))}",
                {"ambiguous": sorted(set(clashes))},
            )
        logger.debug("renaming %d incoming columns", len(mapping))
        return frame.rename(columns=mapping)
