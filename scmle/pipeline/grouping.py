"""Entity resolution of a charter run's table.

Entity resolution (charter format 8) runs on the run table itself:
`Grouping.resolve` compares the declared fields, groups records linked above
the lower threshold, and the caller makes the result the split's group column,
so duplicates of one real-world entity under different keys never straddle
development and test.
"""

import dataclasses
import logging
from typing import Any

import pandas

from scmle.assurance.charter import ingest
from scmle.assurance.ingest import entities
from scmle.contracts import errors

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Grouping:
    """The charter's entity block, which groups the run table's records.

    Attributes:
        entity: Fields and blocking passes the charter fixed.
    """

    entity: ingest.Entity

    def resolve(
        self, frame: pandas.DataFrame
    ) -> tuple[pandas.Series, dict[str, Any]]:
        """Group id per row of the run table.

        Without a clerical sample the result is `unverified`: the links serve
        only to keep records of one entity together (link-then-group errs
        toward merging), and no attribute value is ever merged.

        Args:
            frame: The run table.

        Returns:
            The group ids indexed like `frame`, and the
            `entity_resolution.json` document.

        Raises:
            ConfigError: If a declared field or pass column is absent.
        """
        spec = self.entity
        needed = [f.name for f in spec.fields] + [p.field for p in spec.passes]
        missing = sorted({c for c in needed if c not in frame.columns})
        if missing:
            logger.debug("the entity block names absent columns")
            raise errors.ConfigError(
                f"the charter's entity block names columns {missing} that "
                "the run table lacks"
            )
        rows = frame.reset_index(drop=True)
        found = entities.Resolver(
            fields=[
                entities.Field(name=f.name, fuzzy=f.fuzzy) for f in spec.fields
            ],
            passes=[
                entities.Pass.build(kind=p.kind, field=p.field, size=p.size)
                for p in spec.passes
            ],
        ).resolve(rows)
        groups = pandas.Series(
            found.groups, index=frame.index, name=spec.column
        )
        return groups, {**found.encode(), "group_column": spec.column}
