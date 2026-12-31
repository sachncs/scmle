"""End to end: customers, orders, late events and a mutable dimension."""

import json
import sqlite3

import numpy
import pandas

from benchmarks.qualification import ingest_worlds
from scmle import cli
from scmle.assurance.admissibility import provenance
from scmle.assurance.ingest import asof_view
from scmle.assurance.ingest import profile
from scmle.assurance.ingest import reconcile
import scmle.assurance.ingest.budget
import scmle.assurance.ingest.plan
from scmle.assurance.ingest.synthesize import evaluation
from scmle.assurance.ingest.synthesize import grammar
from scmle.assurance.ingest.synthesize import selection
from scmle.contracts import qualification
from scmle.data.readers import connectors
from scmle.data.relational import stores

SEED = 20240601


class TestIngestPipeline:
    """The ingest pipeline tests."""

    @staticmethod
    def build(path=None):
        rng = numpy.random.default_rng(SEED)
        db = ingest_worlds.new_database("e2e")
        customers = 40
        ingest_worlds.load(
            db,
            "customers",
            pandas.DataFrame(
                {
                    "customer_id": numpy.arange(customers),
                    "segment": rng.choice(["a", "b", "c"], customers),
                }
            ),
        )
        orders = 300
        event = rng.uniform(0, 100, orders).round(1)
        ingest_worlds.load(
            db,
            "orders",
            pandas.DataFrame(
                {
                    "order_id": numpy.arange(orders),
                    "customer_id": rng.integers(0, customers, orders),
                    "created": event,
                    "recorded": (event + rng.exponential(1.5, orders)).round(1),
                    "amount": rng.integers(5, 200, orders).astype(float),
                }
            ),
        )
        items = 900
        ievent = rng.uniform(0, 100, items).round(1)
        late = rng.random(items) < 0.2
        ingest_worlds.load(
            db,
            "events",
            pandas.DataFrame(
                {
                    "order_id": rng.integers(0, orders, items),
                    "created": ievent,
                    "recorded": (
                        ievent
                        + numpy.where(late, rng.uniform(10, 40, items), 0.2)
                    ).round(1),
                    "qty": rng.integers(1, 5, items).astype(float),
                }
            ),
        )
        return db

    @staticmethod
    def frame_of(db, table, order):
        connector = connectors.Database(
            ingest_worlds.URI,
            f"SELECT * FROM {table} ORDER BY {order}",
            db.factory,
        )
        return profile.Reading.untorn(connector, 100).frame

    @staticmethod
    def run_pipeline(db, tmp_path):
        plan = scmle.assurance.ingest.plan.Plan(
            tmp_path / "ingest",
            db.factory,
            scmle.assurance.ingest.plan.Config(
                tables=("customers", "orders", "events"),
                unit="customer",
                target="customers",
            ),
            scmle.assurance.ingest.budget.Budget(),
        )
        summary = plan.execute()
        note = provenance.Attestation(
            attestor="A. Owner",
            role="data owner",
            statement="recorded at commit",
            evidence="log table",
            date="2024-01-01",
            scope="scope",
            expires="2099-01-01",
        )
        rule = asof_view.Transaction(
            recorded="recorded", delay=0.0, attestation=note
        )
        orders = asof_view.View(
            TestIngestPipeline.frame_of(db, "orders", "order_id"),
            "customer_id",
            rule,
            "created",
            "orders",
        )
        events = asof_view.View(
            TestIngestPipeline.frame_of(db, "events", "order_id, created"),
            "order_id",
            rule,
            "created",
            "events",
        )
        dim = asof_view.View(
            TestIngestPipeline.frame_of(db, "customers", "customer_id"),
            "customer_id",
            asof_view.Unversioned(),
            name="customers_now",
        )
        targets = pandas.DataFrame(
            {"customer_id": numpy.arange(40), "moment": numpy.full(40, 70.0)}
        )
        source = grammar.Source(view=orders, anchor="customer_id")
        found = selection.Selection.synthesize(
            evaluation.Context(
                targets=targets,
                moment="moment",
                sources=[
                    source,
                    grammar.Source(
                        view=dim, anchor="customer_id", role=grammar.PARENT
                    ),
                ],
                nests=[grammar.Nest(mid=source, leaf=events, link="order_id")],
                lag=1.0,
            )
        )
        table = found.lineage(1.0, [orders, events, dim])
        report = reconcile.Report.crosscheck(
            db.source(),
            TestIngestPipeline.frame_of(db, "customers", "customer_id"),
            "customers",
        )
        return plan, summary, found, table, report

    def test_pipeline_artifacts_tiers_and_reconciliation(self, tmp_path):
        db = self.build()
        plan, summary, found, table, report = self.run_pipeline(db, tmp_path)
        run_dir = tmp_path / "ingest"
        for name in (
            "ingest_catalog.json",
            "grain_report.json",
            "join_graph.json",
            "ingest_budget.json",
        ):
            assert (run_dir / name).exists()
        assert summary["verdict"] == "match"
        accepted = {
            (link.child, link.child_columns[0], link.parent)
            for link in plan.graph.accepted()
        }
        assert ("orders", "customer_id", "customers") in accepted
        assert ("events", "order_id", "orders") in accepted
        assert found.family == len(found.frame.columns) > 20
        assert any(m["kind"] == "nested" and m["kept"] for m in found.manifest)
        tiers = table.tiers()
        kept = {m["name"]: m for m in found.kept()}
        for name, tier in tiers.items():
            if kept[name]["tables"] == ["customers_now"]:
                assert tier is qualification.Tier.UNVERIFIED
            else:
                assert tier is qualification.Tier.ATTESTED
        assert report.passed
        budget = json.loads((run_dir / "ingest_budget.json").read_text())
        assert budget["partial"] is False

    def test_pipeline_is_reproducible(self, tmp_path):
        first = self.run_pipeline(self.build(), tmp_path / "a")[2]
        second = self.run_pipeline(self.build(), tmp_path / "b")[2]
        pandas.testing.assert_frame_equal(first.frame, second.frame)
        assert first.encode() == second.encode()

    def test_features_count_only_orders_recorded_before_the_cutoff(
        self, tmp_path
    ):
        db = self.build()
        found = self.run_pipeline(db, tmp_path)[2]
        orders = self.frame_of(db, "orders", "order_id")
        known = orders.loc[
            (orders["recorded"] <= 69.0) & (orders["created"] <= 69.0)
        ]
        expected = (
            known.groupby("customer_id").size().reindex(range(40), fill_value=0)
        )
        assert (orders["recorded"] > 69.0).any()
        got = found.frame["orders__count__90d"].to_numpy()
        assert got.tolist() == expected.astype(float).tolist()
        by_event_time = orders.loc[orders["created"] <= 69.0]
        naive = (
            by_event_time.groupby("customer_id")
            .size()
            .reindex(range(40), fill_value=0)
        )
        assert naive.sum() > expected.sum()

    def test_cli_ingest_runs_and_blocks_on_a_coarser_unit(
        self, tmp_path, capsys
    ):
        path = tmp_path / "w.db"
        keeper = sqlite3.connect(path)
        pandas.DataFrame(
            {"customer_id": range(10), "signup_month": [1] * 10}
        ).to_sql("customers", keeper, index=False)
        pandas.DataFrame(
            {"order_id": range(20), "customer_id": [k % 10 for k in range(20)]}
        ).to_sql("orders", keeper, index=False)
        keeper.commit()
        keeper.close()
        out = tmp_path / "out"
        code = cli.Registry.main(
            [
                "ingest",
                "--sqlite",
                str(path),
                "--tables",
                "customers,orders",
                "--unit",
                "customer",
                "--target-table",
                "customers",
                "--output",
                str(out),
            ]
        )
        assert code == 0
        assert json.loads(capsys.readouterr().out)["verdict"] == "match"
        assert (out / "join_graph.json").exists()
        code = cli.Registry.main(
            [
                "ingest",
                "--sqlite",
                str(path),
                "--tables",
                "customers,orders",
                "--unit",
                "customer-month",
                "--target-table",
                "customers",
                "--output",
                str(out),
                "--max-queries",
                "1000",
            ]
        )
        assert code == cli.EXIT_BLOCKED

    def test_cli_source_is_read_only(self, tmp_path):
        path = tmp_path / "w.db"
        keeper = sqlite3.connect(path)
        keeper.execute("CREATE TABLE t (a INTEGER)")
        keeper.execute("INSERT INTO t VALUES (1)")
        keeper.commit()
        keeper.close()
        connection = stores.Store.opener(path)()
        try:
            connection.execute("INSERT INTO t VALUES (2)")
        except sqlite3.OperationalError:
            refused = True
        else:
            refused = False
        assert refused
