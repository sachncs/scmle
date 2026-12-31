"""The extract is reconciled to the totals the charter declared."""

import pandas
import pytest

from scmle.assurance.charter import ingest
from scmle.assurance.ingest import declared
from scmle.contracts import errors


class TestIngestDeclared:
    """The ingest declared tests."""

    @staticmethod
    def orders():
        return pandas.DataFrame(
            {"order_id": range(1, 101), "amount": [50.0] * 100}
        )

    @staticmethod
    def spec(**changes):
        values = {
            "rows": 100,
            "sums": (ingest.Total(column="amount", total=5000.0),),
            "column": "order_id",
            "checksum": declared.Check.sha(
                TestIngestDeclared.orders()["order_id"]
            ),
        }
        values.update(changes)
        return ingest.Expectation(
            tables=(ingest.Totals(view="orders", **values),)
        )

    def test_matching_totals_pass_and_are_reported(self):
        report = declared.Frames(
            frames={"orders": self.orders()}, tolerance=0.0
        ).reconcile(self.spec())
        assert report["passed"] is True
        assert {c["name"] for c in report["checks"]} == {
            "orders.row_count",
            "orders.sum.amount",
            "orders.checksum.order_id",
        }
        declared.Report(document=report).require()

    def test_a_dropped_row_stops_the_run_with_the_quantity_named(self):
        frame = self.orders().iloc[:-1]
        report = declared.Frames(
            frames={"orders": frame}, tolerance=0.0
        ).reconcile(self.spec())
        failed = {c["name"] for c in report["checks"] if not c["passed"]}
        assert failed == {
            "orders.row_count",
            "orders.sum.amount",
            "orders.checksum.order_id",
        }
        with pytest.raises(errors.BlockedError, match=r"orders\.row_count"):
            declared.Report(document=report).require()

    def test_a_sum_within_the_tolerance_passes_and_beyond_it_fails(self):
        frame = self.orders()
        frame.loc[0, "amount"] = 60.0
        block = self.spec(rows=None, column=None, checksum=None)
        assert not declared.Frames(
            frames={"orders": frame}, tolerance=0.0
        ).reconcile(block)["passed"]
        assert not declared.Frames(
            frames={"orders": frame}, tolerance=0.001
        ).reconcile(block)["passed"]
        assert declared.Frames(
            frames={"orders": frame}, tolerance=0.01
        ).reconcile(block)["passed"]

    def test_a_changed_key_fails_the_checksum_only(self):
        frame = self.orders()
        frame.loc[0, "order_id"] = 999
        block = self.spec(rows=100, sums=())
        report = declared.Frames(
            frames={"orders": frame}, tolerance=0.0
        ).reconcile(block)
        assert [c["name"] for c in report["checks"] if not c["passed"]] == [
            "orders.checksum.order_id"
        ]

    def test_the_checksum_ignores_row_order(self):
        keys = self.orders()["order_id"]
        assert declared.Check.sha(keys) == declared.Check.sha(keys[::-1])

    def test_an_unknown_view_or_column_is_a_config_error(self):
        with pytest.raises(errors.ConfigError, match="view"):
            declared.Frames(frames={}, tolerance=0.0).reconcile(self.spec())
        with pytest.raises(errors.ConfigError, match="column"):
            declared.Frames(
                frames={"orders": self.orders().drop(columns=["amount"])},
                tolerance=0.0,
            ).reconcile(self.spec())

    @staticmethod
    def source_factory(amounts):
        import sqlite3

        def connect():
            connection = sqlite3.connect(":memory:")
            connection.execute(
                "CREATE TABLE orders (order_id INTEGER, amount REAL)"
            )
            connection.executemany(
                "INSERT INTO orders VALUES (?, ?)",
                list(zip(range(1, 101), amounts, strict=True)),
            )
            return connection

        return connect

    def test_the_source_is_queried_and_a_zero_total_is_compared_not_skipped(
        self,
    ):
        block = ingest.Expectation(
            tables=(
                ingest.Totals(
                    view="orders",
                    sums=(ingest.Total(column="amount", total=0.0),),
                    column="order_id",
                    checksum=declared.Check.sha(self.orders()["order_id"]),
                ),
            )
        )
        frame = self.orders().assign(amount=0.0)
        ok = declared.Frames(frames={"orders": frame}, tolerance=0.0).survey({"orders": "orders"}, block, self.source_factory([0.0] * 100))  # fmt: skip
        assert all(c["passed"] for c in ok) and len(ok) == 3
        bad = declared.Frames(frames={"orders": frame.assign(amount=1.0)}, tolerance=0.0).survey({"orders": "orders"}, block, self.source_factory([0.0] * 100))  # fmt: skip
        assert [c["name"] for c in bad if not c["passed"]] == [
            "orders.sum.amount"
        ]

    def test_a_non_numeric_source_total_is_reported_not_taken_as_zero(
        self,
        monkeypatch,
    ):
        # ERR-10 / ERR-14: `except ValueError` swallowed a non-numeric total
        # from the source and compared the extract against zero.
        block = ingest.Expectation(
            tables=(
                ingest.Totals(
                    view="orders",
                    sums=(ingest.Total(column="amount", total=0.0),),
                ),
            )
        )
        monkeypatch.setattr(
            declared.profile.Sql, "scalar", lambda self, sql: "n/a"
        )
        with pytest.raises(errors.InputError, match="non-numeric"):
            declared.Frames(frames={"orders": self.orders()}, tolerance=0.0).survey({"orders": "orders"}, block, self.source_factory([50.0] * 100))  # fmt: skip
