"""Golden tests of `scmle.data.relational`: schema, stores and engine."""

import sqlite3

import numpy
import pandas

from scmle.data import relational
from scmle.data.relational import aggregation
from scmle.data.relational import engine
from scmle.data.relational import schema
from scmle.data.relational import stores

ORDERS = pandas.DataFrame(
    {
        "order_id": [1, 2, 3, 4],
        "customer_id": [1, 1, 1, 2],
        "created": [1.0, 5.0, 10.0, 3.0],
        "recorded": [1.0, 6.0, 12.0, numpy.nan],
        "amount": [10.0, 20.0, 30.0, 7.0],
        "channel": ["web", "shop", "web", "web"],
    }
)
CUSTOMERS = pandas.DataFrame(
    {
        "customer_id": [1, 1, 2],
        "since": [0.0, 8.0, 0.0],
        "segment": ["a", "b", "c"],
    }
)
DOCUMENT = {
    "tables": [
        {
            "name": "orders",
            "event": "created",
            "known": "recorded",
            "delay": 0.5,
        },
        {"name": "customers", "event": "since"},
    ],
    "links": [
        {
            "table": "orders",
            "key": "customer_id",
            "target": "customer_id",
            "cardinality": "one_to_many",
        },
        {
            "table": "customers",
            "key": "customer_id",
            "target": "customer_id",
            "cardinality": "many_to_one",
        },
    ],
}


class Declared:
    """The shared declaration and queries."""

    @staticmethod
    def schema():
        """The declared schema."""
        return schema.Schema.parse(DOCUMENT)

    @staticmethod
    def asked():
        """Prediction cases."""
        return pandas.DataFrame(
            {"customer_id": [1, 1, 2, 3], "moment": [10.0, 12.0, 5.0, 4.0]}
        )


class TestSchema:
    """`schema`: declarations and their checks."""

    def testschema(self, golden):
        declared = Declared.schema()
        bad = {
            "notlist": {"tables": {}, "links": []},
            "notobject": {"tables": [1]},
            "delay": {"tables": [{"name": "t", "delay": "x"}]},
            "noname": {"tables": [{"event": "e"}]},
            "unknownlink": {
                "tables": [{"name": "t"}],
                "links": [{"table": "u", "key": "k", "target": "k"}],
            },
        }
        observed = {
            "parse": declared,
            "table": [
                golden.capture(declared.table, name)
                for name in ("orders", "nope")
            ],
            "link": [
                golden.capture(declared.link, name)
                for name in ("orders", "customers", "nope")
            ],
            "columns": declared.table("orders").columns(),
            "check": golden.capture(
                declared.check, {"orders": ORDERS, "customers": CUSTOMERS}
            ),
            "checkmissing": golden.capture(declared.check, {"orders": ORDERS}),
            "checkcolumn": golden.capture(
                declared.check,
                {
                    "orders": ORDERS.drop(columns="amount"),
                    "customers": CUSTOMERS.drop(columns="since"),
                },
            ),
            "duplicates": declared.table("customers").duplicates(
                CUSTOMERS, "customer_id"
            ),
            "text": [
                golden.capture(schema.Schema.text, value, "what")
                for value in ("x", "", None, 3)
            ],
            "optional": [
                golden.capture(schema.Schema.optional, value, "what")
                for value in ("x", None, "", 3)
            ],
            "bad": {
                name: golden.capture(schema.Schema.parse, document)
                for name, document in bad.items()
            },
        }
        golden.check("schema", observed)


class TestEngine:
    """`engine`: point-in-time aggregates."""

    def testengine(self, golden):
        declared = Declared.schema()
        built = relational.Engine(
            declared, {"orders": ORDERS, "customers": CUSTOMERS}
        )
        everything = relational.Aggregate.grid(
            "orders", ["amount"], primitives=aggregation.PRIMITIVES
        )
        prepared = engine.Engine.prepare(ORDERS, declared.table("orders"))
        asked = engine.Engine.ask(Declared.asked(), "moment", 0.0)
        pairs = aggregation.Pairs.join(asked, prepared, declared.link("orders"))
        observed = {
            "days": [
                engine.Engine.days(pandas.Series(values))
                for values in (
                    [1.0, 2.5],
                    pandas.to_datetime(
                        ["1970-01-02 00:00", "2026-01-01 12:00"]
                    ),
                    [None, 3],
                )
            ],
            "grid": [item.name for item in everything],
            "gridsmall": relational.Aggregate.grid(
                "orders", ["amount", "x"], primitives=("sum",), windows=(7.0,)
            ),
            "prepare": prepared,
            "ask": asked,
            "visible": pairs.frame,
            "latest": pairs.latest(),
            "trend": aggregation.Trend().fold(pairs, "amount"),
            "compute": {
                item.name: item.compute(pairs, len(asked))
                for item in everything[:7]
            },
            "agree": [
                engine.Engine.agree(
                    pandas.Series([1.0, numpy.nan]),
                    pandas.Series([1.0 + 1e-12, numpy.nan]),
                    1e-9,
                ),
                engine.Engine.agree(
                    pandas.Series([1.0]), pandas.Series([2.0]), 1e-9
                ),
            ],
            "features": built.features(Declared.asked(), "moment", everything),
            "lagged": built.features(
                Declared.asked(),
                "moment",
                (relational.Aggregate(link="orders", primitive="count"),),
                lag=1.5,
            ),
            "badaggregate": golden.capture(
                relational.Aggregate,
                link="orders",
                primitive="median",
                value="amount",
            ),
            "missingmoment": golden.capture(
                built.features,
                Declared.asked().drop(columns="moment"),
                "moment",
            ),
        }
        golden.check("engine", observed)


class TestStores:
    """`stores`: SQLite, Parquet and CSV table stores."""

    def teststores(self, golden, tmp_path):
        base = tmp_path / "base.sqlite"
        with sqlite3.connect(base) as connection:
            ORDERS.to_sql("orders", connection, index=False)
            CUSTOMERS.to_sql("customers", connection, index=False)
        connection.close()
        parquet = tmp_path / "parquet"
        parquet.mkdir()
        ORDERS.to_parquet(parquet / "orders.parquet", index=False)
        (parquet / "customers").mkdir()
        CUSTOMERS.iloc[:2].to_parquet(
            parquet / "customers" / "part-0.parquet", index=False
        )
        CUSTOMERS.iloc[2:].to_parquet(
            parquet / "customers" / "part-1.parquet", index=False
        )
        csv = tmp_path / "csv"
        csv.mkdir()
        ORDERS.to_csv(csv / "orders.csv", index=False)
        CUSTOMERS.to_csv(csv / "customers.csv", index=False)
        observed = {
            "quote": [
                stores.Store.quote(name)
                for name in ("orders", 'we"ird', "two words")
            ]
        }
        for name, path in (
            ("sqlite", base),
            ("parquet", parquet),
            ("csv", csv),
        ):
            found = stores.Store.locate(path)
            observed[name] = {
                "kind": type(found).__name__,
                "names": found.names(),
                "orders": found.read("orders"),
                "customers": found.read("customers")
                .sort_values(["customer_id", "since"])
                .reset_index(drop=True),
                "absent": golden.capture(found.read, "items"),
                "features": relational.Engine.open(
                    Declared.schema(), found
                ).features(
                    Declared.asked(),
                    "moment",
                    (
                        relational.Aggregate(
                            link="orders", primitive="sum", value="amount"
                        ),
                    ),
                ),
            }
        connect = stores.Store.opener(base)
        with connect() as connection:
            observed["opener"] = connection.execute(
                "select count(*) from orders"
            ).fetchone()
            observed["readonly"] = golden.capture(
                connection.execute, "create table x (a int)"
            )
        observed["errors"] = {
            "kind": golden.capture(stores.Store.locate, base, "xml"),
            "absent": golden.capture(stores.Store.locate, tmp_path / "absent"),
            "file": golden.capture(stores.Store.locate, csv / "orders.csv"),
            "stated": type(stores.Store.locate(csv, "csv")).__name__,
        }
        golden.check("stores", observed)
