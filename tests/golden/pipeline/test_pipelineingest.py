"""Golden tests: the ingest stage on a seeded relational store."""

import json
import sqlite3

import numpy
import pandas

from scmle.assurance.charter import ingest
from scmle.assurance.ingest import asof_view
from scmle.assurance.ingest.synthesize import grammar
from scmle.data.relational import schema
from scmle.pipeline import grouping
from scmle.pipeline import synthesis

CUSTOMERS = 40


class Store:
    """A seeded customers and orders store, as SQLite and as CSV files."""

    @staticmethod
    def tables():
        """The two tables: a customer per row and its timed orders."""
        rng = numpy.random.default_rng(0)
        customers = pandas.DataFrame(
            {
                "customer_id": numpy.arange(CUSTOMERS),
                "segment": ["ab"[i % 2] for i in range(CUSTOMERS)],
            }
        )
        rows = []
        for customer in range(CUSTOMERS):
            for ignored in range(int(rng.integers(1, 6))):
                made = float(rng.integers(0, 100))
                rows.append(
                    (
                        len(rows),
                        customer,
                        made,
                        made + float(rng.integers(0, 3)),
                        float(rng.integers(5, 100)),
                    )
                )
        orders = pandas.DataFrame(
            rows,
            columns=[
                "order_id",
                "customer_id",
                "created",
                "recorded",
                "amount",
            ],
        )
        return {"customers": customers, "orders": orders}

    @staticmethod
    def write(root):
        """Writes the store; returns the SQLite file and the CSV folder."""
        database = root / "w.sqlite"
        with sqlite3.connect(database) as connection:
            for name, frame in Store.tables().items():
                frame.to_sql(name, connection, index=False)
        connection.close()
        folder = root / "csv"
        folder.mkdir()
        for name, frame in Store.tables().items():
            frame.to_csv(folder / f"{name}.csv", index=False)
        return database, folder

    @staticmethod
    def plan(where, **orders):
        """An ingest plan document over the store."""
        view = {
            "name": "orders",
            "table": "orders",
            "order_by": "order_id",
            "key": "customer_id",
            "target_key": "customer_id",
            "event_time": "created",
            "rule": {
                "mode": "transaction",
                "known_column": "recorded",
                "delta_rec_days": 0.0,
            },
            **orders,
        }
        segment = {
            "name": "customers",
            "table": "customers",
            "order_by": "customer_id",
            "key": "customer_id",
            "cardinality": "many_to_one",
            "permissive": True,
            "rule": {"mode": "non_versioned"},
        }
        return {
            **where,
            "key": "customer_id",
            "moment": "moment",
            "tables": ["customers", "orders"],
            "unit": "customer",
            "target_table": "customers",
            "views": [view, segment],
        }

    @staticmethod
    def targets():
        """The run table: every customer at one moment."""
        return pandas.DataFrame(
            {"customer_id": numpy.arange(CUSTOMERS), "moment": 60.0}
        )


SPEC = ingest.Ingestion(features=12, windows=(30.0, 90.0), lag=1.0)


class Views:
    """JSON-ready views of the stage's outputs."""

    @staticmethod
    def output(found):
        """The JSON-ready parts of an ingest output."""
        return {
            "features": found.features,
            "declared": found.declared,
            "records": found.records,
            "documents": found.documents,
            "summary": found.summary,
        }


class TestIngest:
    """The ingest plan run end to end and its helpers."""

    def test_run(self, golden, tmp_path):
        database, folder = Store.write(tmp_path)
        golden.place(tmp_path)
        out = {
            "database": Views.output(
                synthesis.Recipe(
                    document=Store.plan({"database": str(database)}), spec=SPEC
                ).run(Store.targets(), tmp_path / "database")
            ),
            "csv": golden.attempt(
                lambda: Views.output(
                    synthesis.Recipe(
                        document=Store.plan(
                            {"store": {"kind": "csv", "path": str(folder)}},
                            role="parent",
                        ),
                        spec=SPEC,
                    ).run(Store.targets(), None)
                )
            ),
        }
        golden.check(out)

    def test_refusals(self, golden, tmp_path):
        database, folder = Store.write(tmp_path)
        golden.place(tmp_path)
        where = {"database": str(database)}
        missing = Store.targets()
        missing.loc[3, "moment"] = numpy.nan
        cases = {
            "moment": (Store.plan(where), missing),
            "repeats": (
                Store.plan(
                    {"store": {"kind": "csv", "path": str(folder)}},
                    cardinality="many_to_one",
                ),
                Store.targets(),
            ),
            "contradicted": (
                Store.plan(where, cardinality="many_to_one", role="child"),
                Store.targets(),
            ),
            "cardinality": (
                Store.plan(where, cardinality="one"),
                Store.targets(),
            ),
        }
        out = {
            name: golden.attempt(
                synthesis.Recipe(document=document, spec=SPEC).run,
                frame,
                tmp_path / name,
            )
            for name, (document, frame) in cases.items()
        }
        for name, store in (
            ("kind", {"kind": "xml", "path": "."}),
            ("path", {"kind": "csv"}),
            ("absent", {"path": "absent-folder"}),
        ):
            document = Store.plan({"store": store})
            out[name] = golden.attempt(
                synthesis.Recipe(document=document, spec=SPEC).locate
            )
        golden.check(out)

    def test_recipe(self, golden, tmp_path):
        database, folder = Store.write(tmp_path)
        golden.place(tmp_path)
        single = tmp_path / "single.json"
        single.write_text(
            json.dumps(
                Store.plan({"store": {"kind": "csv", "path": str(folder)}})
            )
        )
        both = tmp_path / "both.json"
        both.write_text(
            json.dumps(
                {
                    **Store.plan({"database": str(database)}),
                    "store": {"path": "."},
                }
            )
        )
        golden.check(
            {
                "single": synthesis.Recipe.read(str(single), SPEC).document,
                "both": golden.attempt(synthesis.Recipe.read, str(both), SPEC),
                "locate": type(
                    synthesis.Recipe(
                        document=Store.plan({"database": str(database)}),
                        spec=SPEC,
                    ).locate()
                ),
            }
        )

    def test_entries(self, golden):
        document = Store.plan({"database": "w.sqlite"})
        orders, customers = document["views"]
        golden.check(
            {
                "role": [
                    golden.attempt(synthesis.Entry(record=entry).role)
                    for entry in (
                        orders,
                        customers,
                        {**orders, "role": "parent"},
                        {**orders, "cardinality": "one_to_many"},
                        {
                            **orders,
                            "cardinality": "many_to_one",
                            "role": "child",
                        },
                    )
                ],
                "identifier": [
                    golden.attempt(
                        synthesis.Entry(record={"table": value}).table
                    )
                    for value in ("orders", "_x9", "9x", "a b", None, "a;drop")
                ],
                "decode": [
                    golden.attempt(synthesis.Entry(record=entry).rule, SPEC)
                    for entry in (orders, customers)
                ]
                + [
                    golden.attempt(
                        synthesis.Entry(
                            record={"table": "t", "rule": {"mode": "sometimes"}}
                        ).rule,
                        SPEC,
                    )
                ],
                "configure": golden.attempt(
                    synthesis.Recipe(document=document, spec=SPEC).configure
                ),
            }
        )

    def test_hold(self, golden):
        tables = Store.tables()
        document = Store.plan({"database": "w.sqlite"})
        orders, customers = document["views"]
        golden.check(
            {
                "kept": golden.attempt(
                    synthesis.Recipe(
                        document={**document, "views": [orders, customers]},
                        spec=SPEC,
                    ).hold,
                    [tables["orders"], tables["customers"]],
                ),
                "repeated": golden.attempt(
                    synthesis.Recipe(
                        document={
                            **document,
                            "views": [{**orders, "cardinality": "many_to_one"}],
                        },
                        spec=SPEC,
                    ).hold,
                    [tables["orders"]],
                ),
            }
        )

    def test_timing(self, golden):
        orders = Store.tables()["orders"]
        rules = {
            "transaction": asof_view.Transaction(
                recorded="recorded", delay=0.5
            ),
            "event_delay": asof_view.Delay(delay=2.0),
            "non_versioned": asof_view.Unversioned(),
        }
        found = {
            f"{mode}/{event}": synthesis.Agreement.timing(
                asof_view.View(orders, "customer_id", rule, event, "o", True)
            )
            for mode, rule in rules.items()
            for event in ("created", None)
            if mode == "non_versioned" or event
        }
        unread = asof_view.Transaction(recorded="recorded")
        found["unread"] = synthesis.Agreement.timing(
            asof_view.View(orders, "customer_id", unread, "created", "o")
        )
        feature = grammar.Feature(
            name="f", source=0, primitive="sum", value="amount", window=7.0
        )
        nested = grammar.Nested(
            name="f",
            source=0,
            primitive="sum",
            value="amount",
            window=7.0,
            nest=0,
            inner="sum",
        )
        golden.check(
            {
                "timing": found,
                "reason": [
                    synthesis.Agreement.reason(feature, [None]),
                    synthesis.Agreement.reason(
                        nested, [schema.Table(name="o")]
                    ),
                    synthesis.Agreement.reason(
                        feature, [schema.Table(name="o")]
                    ),
                ],
            }
        )

    def test_resolve(self, golden):
        people = [
            ("Maria Gonzalez", "maria.g@example.com"),
            ("Jonathan Smith", "jon.smith@example.com"),
            ("Priya Natarajan", "priya.n@example.com"),
            ("Wei Zhang", "wei.zhang@example.com"),
        ]
        rows = []
        for index, (name, email) in enumerate(people):
            rows.append((index * 2, name, email))
            rows.append((index * 2 + 1, name.replace("a", "A", 1), email))
        frame = pandas.DataFrame(rows, columns=["customer_id", "name", "email"])
        entity = ingest.Entity(
            fields=(
                ingest.Attribute(name="name"),
                ingest.Attribute(name="email", fuzzy=False),
            ),
            passes=(
                ingest.Pass(field="email"),
                ingest.Pass(field="name", kind="prefix"),
            ),
            column="entity_group",
        )
        groups, document = grouping.Grouping(entity=entity).resolve(frame)
        golden.check(
            {
                "groups": groups,
                "document": document,
                "missing": golden.attempt(
                    grouping.Grouping(entity=entity).resolve,
                    frame.drop(columns=["email"]),
                ),
            }
        )
