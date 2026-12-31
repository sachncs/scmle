"""Hand-computed checks of the naive point-in-time reference."""

from __future__ import annotations

import math

import pandas
import pytest

from benchmarks.qualification.ingest_naive import aggregate_feature
from benchmarks.qualification.ingest_naive import known_time
from benchmarks.qualification.ingest_naive import lookup_feature
from benchmarks.qualification.ingest_naive import nested_feature
from benchmarks.qualification.ingest_naive import PRIMITIVES

NAN = float("nan")


class IngestNaive:
    """Fixtures and helpers the ingest naive tests share."""

    @staticmethod
    def child(rows: list[tuple[str, float, float]]) -> pandas.DataFrame:
        return pandas.DataFrame(rows, columns=["k", "ev", "v"])


BASE = IngestNaive.child(
    [
        ("a", 2.0, 1.0),
        ("a", 4.0, 3.0),
        ("a", 6.0, NAN),
        ("a", 8.0, 5.0),
        ("b", 9.0, 100.0),
    ]
)


MID = pandas.DataFrame(
    {
        "k": ["a", "a", "a", "b"],
        "id": [1, 2, 3, 4],
        "ev": [2.0, 5.0, 9.0, 3.0],
    }
)
LEAF = pandas.DataFrame(
    {
        "link": [1, 1, 2, 4, 2],
        "ev": [1.0, 2.0, 5.0, 3.0, 9.5],
        "v": [2.0, 4.0, 10.0, 99.0, 50.0],
        "kn": [1.0, 2.0, 5.0, 3.0, 12.0],
    }
)


class TestIngestNaive:
    """The ingest naive tests."""

    @staticmethod
    def targets(moment: float = 10.0) -> pandas.DataFrame:
        return pandas.DataFrame({"k": ["a"], "t": [moment]})

    @staticmethod
    def run(
        name: str,
        frame: pandas.DataFrame = BASE,
        known: str | None = None,
        window: float | None = None,
        lag: float = 0.0,
        moment: float = 10.0,
        delta: float = 0.5,
    ) -> float:
        return aggregate_feature(
            TestIngestNaive.targets(moment),
            "k",
            "t",
            frame,
            "k",
            "ev",
            known,
            "v",
            name,
            window,
            lag,
            delta,
        )[0]

    @pytest.mark.parametrize(
        ("name", "expected"),
        [
            ("count", 4.0),
            ("sum", 9.0),
            ("mean", 3.0),
            ("min", 1.0),
            ("max", 5.0),
            ("std", 2.0),
            ("nunique", 3.0),
            ("last", 5.0),
            ("time_since_last", 2.0),
            ("slope", 9.0 / 14.0),
        ],
    )
    def test_primitives(self, name: str, expected: float) -> None:
        assert self.run(name) == pytest.approx(expected)

    def test_all_primitives_covered(self) -> None:
        assert len(PRIMITIVES) == 10

    def test_empty_scope(self) -> None:
        empty = IngestNaive.child([("b", 1.0, 1.0)])
        expected = {"count": 0.0, "sum": 0.0, "nunique": 0.0}
        for name in PRIMITIVES:
            got = self.run(name, empty)
            if name in expected:
                assert got == expected[name]
            else:
                assert math.isnan(got)

    def test_small_scopes(self) -> None:
        one = IngestNaive.child([("a", 1.0, 7.0)])
        assert math.isnan(self.run("std", one))
        assert math.isnan(self.run("slope", one))
        assert self.run("mean", one) == 7.0
        same = IngestNaive.child([("a", 1.0, 7.0), ("a", 1.0, 9.0)])
        assert math.isnan(self.run("slope", same))

    def test_known_time_fallback(self) -> None:
        row = {"ev": 3.0, "kn": NAN}
        assert known_time(row, "ev", None, 0.5) == 3.5
        assert known_time(row, "ev", "kn", 0.5) == 3.5
        assert known_time({"ev": 3.0, "kn": 4.0}, "ev", "kn", 0.5) == 4.0
        assert known_time({"ev": 3.0, "kn": None}, "ev", "kn", 2.0) == 5.0

    def test_fallback_excludes_row(self) -> None:
        frame = IngestNaive.child([("a", 9.8, 1.0), ("a", 5.0, 2.0)])
        assert self.run("count", frame, delta=0.5) == 1.0
        assert self.run("count", frame, delta=0.1) == 2.0

    def test_late_arrival_excluded(self) -> None:
        frame = BASE.copy()
        frame["kn"] = [2.0, 4.0, 6.0, 11.0, 9.0]
        assert self.run("count", frame, known="kn") == 3.0
        assert self.run("last", frame, known="kn") == 3.0
        frame["kn"] = [2.0, 4.0, 6.0, None, 9.0]
        assert self.run("count", frame, known="kn") == 4.0

    def test_event_after_cutoff_excluded(self) -> None:
        frame = IngestNaive.child([("a", 10.5, 1.0), ("a", 2.0, 2.0)])
        frame["kn"] = [0.0, 0.0]
        assert self.run("count", frame, known="kn") == 1.0

    def test_window_boundary(self) -> None:
        frame = IngestNaive.child(
            [("a", 8.0, 1.0), ("a", 9.0, 2.0), ("a", 10.0, 4.0)]
        )
        assert self.run("count", frame, window=2.0, delta=0.0) == 2.0
        assert self.run("sum", frame, window=2.0, delta=0.0) == 6.0
        assert self.run("count", frame, window=None, delta=0.0) == 3.0

    def test_lag(self) -> None:
        assert self.run("count", moment=12.0, lag=2.0) == 4.0
        assert self.run("count", moment=12.0, lag=4.0) == 3.0
        assert self.run("time_since_last", moment=12.0, lag=4.0) == 2.0

    def test_last_ties(self) -> None:
        frame = IngestNaive.child([("a", 5.0, 1.0), ("a", 5.0, 2.0)])
        frame["kn"] = [6.0, 7.0]
        assert self.run("last", frame, known="kn") == 2.0
        frame["kn"] = [7.0, 6.0]
        assert self.run("last", frame, known="kn") == 1.0
        frame["kn"] = [6.0, 6.0]
        assert self.run("last", frame, known="kn") == 2.0
        frame = IngestNaive.child([("a", 5.0, 1.0), ("a", 5.0, NAN)])
        assert self.run("last", frame) == 1.0

    def test_count_includes_missing_values(self) -> None:
        assert self.run("count") == 4.0
        assert self.run("sum") == 9.0

    def test_lookup(self) -> None:
        got = lookup_feature(
            self.targets(), "k", "t", BASE, "k", "ev", None, "v", 0, 0.5
        )
        assert got == [5.0]

    def test_multiple_targets_in_order(self) -> None:
        tg = pandas.DataFrame({"k": ["b", "a"], "t": [10.0, 5.0]})
        got = aggregate_feature(
            tg, "k", "t", BASE, "k", "ev", None, "v", "sum", None, 0.0, 0.0
        )
        assert got == [100.0, 4.0]

    @staticmethod
    def nested(inner: str, outer: str, **kw: float | None) -> float:
        return nested_feature(
            TestIngestNaive.targets(),
            "k",
            "t",
            MID,
            "k",
            "id",
            "ev",
            None,
            LEAF,
            "link",
            "ev",
            "kn",
            "v",
            inner,
            outer,
            kw.get("inner_w"),
            kw.get("outer_w"),
            0.0,
            0.5,
        )[0]

    def test_nested(self) -> None:
        # inner sums: m1=6, m2=10 (late leaf 9.5 excluded), m3=0.
        assert self.nested("sum", "mean") == pytest.approx(16.0 / 3.0)
        assert self.nested("sum", "count") == 3.0
        assert self.nested("sum", "last") == 0.0
        assert self.nested("sum", "time_since_last") == 1.0
        # inner means: 3, 10, NaN
        assert self.nested("mean", "sum") == 13.0
        assert self.nested("mean", "last") == 10.0
        assert self.nested("mean", "count") == 3.0
        assert self.nested("count", "max") == 2.0
        assert self.nested("sum", "slope") == pytest.approx(-35.0 / 37.0)

    def test_nested_windows(self) -> None:
        # outer window 6 keeps mids with event > 4: m2, m3.
        assert self.nested("sum", "sum", outer_w=6.0) == 10.0
        # inner window 6 keeps leaf events > 4: only m2's ev 5 -> 10.
        assert self.nested("sum", "sum", inner_w=6.0) == 10.0
