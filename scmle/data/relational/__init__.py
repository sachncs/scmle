"""Related tables: where they live, how they relate, what they say.

`stores` reads tables from a SQLite file, a Parquet folder or a CSV set;
`schema` declares their keys, times and links (`many_to_one`,
`one_to_many`) and holds the data to them; `engine` joins and aggregates
them as of each target row's cutoff, never reading a row from its future.

    store = Store.locate("warehouse/")             # any of the three kinds
    declared = Schema.parse(json.loads(text))
    engine = Engine.open(declared, store)
    frame = engine.features(
        targets, "moment", Aggregate.grid("orders", ["amount"])
    )
"""

import logging

from scmle.data.relational.aggregation import Aggregate
from scmle.data.relational.aggregation import PRIMITIVES
from scmle.data.relational.aggregation import WINDOWS
from scmle.data.relational.engine import Engine
from scmle.data.relational.schema import Gather
from scmle.data.relational.schema import Link
from scmle.data.relational.schema import Lookup
from scmle.data.relational.schema import Schema
from scmle.data.relational.schema import Table
from scmle.data.relational.stores import Database
from scmle.data.relational.stores import Store

logger = logging.getLogger(__name__)

__all__ = [
    "PRIMITIVES",
    "WINDOWS",
    "Aggregate",
    "Database",
    "Engine",
    "Gather",
    "Link",
    "Lookup",
    "Schema",
    "Store",
    "Table",
]
