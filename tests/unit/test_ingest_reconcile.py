"""Reconciliation of an extract against pushed-down source totals."""

import pytest

from benchmarks.qualification import ingest_worlds
from scmle.assurance.detectors import certificates
from scmle.assurance.ingest import reconcile


class TestIngestReconcile:
    """The ingest reconcile tests."""

    @staticmethod
    def run(kind, seed=5, gate=certificates.Authority.DESCRIPTIVE):
        extract = ingest_worlds.reconcile_world(seed, kind)
        return reconcile.Report.crosscheck(
            extract.db.source(),
            extract.assembled,
            "orders",
            ["amount"],
            [
                reconcile.Cardinality(
                    name="orders-customers",
                    rows=extract.left_rows,
                    output=len(extract.assembled),
                )
            ],
            gate=gate,
        )

    def test_clean_extract_reconciles_with_orphans_present(self):
        report = self.run("clean")
        assert report.passed
        names = [r.item.name for r in report.result.results]
        assert names == [
            "orders.row_count",
            "orders.sum.amount",
            "fanout.orders-customers",
        ]

    @pytest.mark.parametrize("kind", ["fanout", "dropped_rows", "torn_read"])
    def test_planted_defects_are_unexplained(self, kind):
        report = self.run(kind)
        assert not report.passed
        assert not report.result.passed

    def test_gate_decides_whether_the_check_blocks(self):
        descriptive = self.run("fanout")
        assert not descriptive.blocks()
        gating = self.run("fanout", gate=certificates.Authority.GATING)
        assert gating.blocks()

    def test_zero_source_total_is_listed_not_passed(self):
        extract = ingest_worlds.reconcile_world(1, "clean")
        extract.db.execute("UPDATE orders SET amount = 0")
        report = reconcile.Report.crosscheck(
            extract.db.source(), extract.assembled, "orders", ["amount"]
        )
        assert report.unreconciled == ("orders.sum.amount",)
        assert not report.passed
        assert report.encode()["unreconciled"] == ["orders.sum.amount"]

    def test_feature_total_is_compared_with_a_source_aggregate(self):
        extract = ingest_worlds.reconcile_world(2, "clean")
        total = float(
            extract.db.frame("SELECT SUM(amount) AS s FROM orders")["s"][0]
        )
        good = reconcile.Sum(
            name="amount_sum",
            extract=total,
            sql="SELECT SUM(amount) FROM orders",
        )
        bad = reconcile.Sum(
            name="amount_sum",
            extract=total + 5,
            sql="SELECT SUM(amount) FROM orders",
        )
        for item, expected in ((good, True), (bad, False)):
            report = reconcile.Report.crosscheck(
                extract.db.source(),
                extract.assembled,
                "orders",
                totals=[item],
            )
            assert report.passed is expected
