"""Targeted tests for grain behaviours the main suite left unpinned."""

import numpy
import pandas
import pytest

from benchmarks.qualification import ingest_worlds
from scmle.assurance.ingest import budget
from scmle.assurance.ingest import grain
from scmle.assurance.ingest import profile
from tests.unit.test_ingest_grain import IngestGrain


class ScriptedSource:
    """A source that records each statement and answers from a script."""

    def __init__(self, answers):
        self.answers = list(answers)
        self.statements = []

    def scalar(self, sql, stage="", unit=""):
        self.statements.append(sql)
        return self.answers.pop(0)


class TestGrainMutants:
    """The grain mutants tests."""

    @staticmethod
    def column(name, distinct, non_null, kind="number"):
        return profile.Aggregates(
            name=name,
            kind=kind,
            present=non_null,
            distinct=distinct,
            minimum=None,
            maximum=None,
        )

    @staticmethod
    def table_of(rows, *columns):
        return profile.Census(name="t", rows=rows, columns=tuple(columns))

    @staticmethod
    def empty_scan(**changes):
        fields = {
            "table": "t",
            "rows": 10,
            "keys": [],
            "measured": {},
            "done": 1,
            "partial": False,
            "tolerance": 0.0,
            "null": 0.0,
        }
        fields.update(changes)
        return grain.Scan(**fields)

    @staticmethod
    def candidate(columns, g3=0.0, nulls=0.0):
        return grain.Candidate(
            columns=columns, g3=g3, nulls=nulls, distinct=5, rows=10, small=True
        )

    def test_stem_keeps_short_words_and_double_s(self):
        assert grain.Unit.stem("bus") == "bus"
        assert grain.Unit.stem("gas") == "gas"
        assert grain.Unit.stem("boss") == "boss"
        assert grain.Unit.stem("class") == "class"
        assert grain.Unit.stem("dogs") == "dog"
        assert grain.Unit.stem("customers") == "customer"

    def test_ties_group_only_equal_ranks_and_need_two_members(self):
        scan = self.empty_scan(
            keys=[
                self.candidate(("a",)),
                self.candidate(("b",)),
                self.candidate(("c", "d")),
            ]
        )
        assert scan.ties() == [[("a",), ("b",)]]
        alone = self.empty_scan(
            keys=[self.candidate(("a",)), self.candidate(("c", "d"))]
        )
        assert alone.ties() == []
        unequal = self.empty_scan(
            keys=[self.candidate(("a",), 0.0), self.candidate(("b",), 0.1)]
        )
        assert unequal.ties() == []

    def test_measure_issues_the_two_grouped_queries_in_upper_case(self):
        source = ScriptedSource([7, 3])
        result = grain.Lattice(
            table=profile.Census(name="tbl", rows=10, columns=()), source=source
        ).measure(("a", "b"))
        assert result == (pytest.approx(0.3), pytest.approx(0.3))
        assert source.statements == [
            (
                'SELECT COUNT(*) FROM (SELECT DISTINCT "a", "b" FROM "tbl" '
                'WHERE "a" IS NOT NULL AND "b" IS NOT NULL)'
            ),
            'SELECT COUNT(*) FROM "tbl" WHERE "a" IS NULL OR "b" IS NULL',
        ]

    def test_measure_of_an_empty_table_is_all_duplicates_and_no_nulls(self):
        assert grain.Lattice(
            table=profile.Census(name="t", rows=0, columns=()),
            source=ScriptedSource([0, 0]),
        ).measure(("a",)) == (1.0, 0.0)
        assert grain.Lattice(
            table=profile.Census(name="t", rows=1, columns=()),
            source=ScriptedSource([1, 0]),
        ).measure(("a",)) == (0.0, 0.0)

    def test_measure_treats_missing_counts_as_zero(self):
        result = grain.Lattice(
            table=profile.Census(name="t", rows=4, columns=()),
            source=ScriptedSource([None, None]),
        ).measure(("a",))
        assert result == (1.0, 0.0)
        assert grain.Lattice(
            table=profile.Census(name="t", rows=4, columns=()),
            source=ScriptedSource([0, 4]),
        ).measure(("a",)) == (1.0, 1.0)
        assert grain.Lattice(
            table=profile.Census(name="t", rows=4, columns=()),
            source=ScriptedSource([4, 1]),
        ).measure(("a",)) == (0.0, 0.25)

    def test_measure_on_a_real_table_counts_nulls_and_distinct_rows(self):
        frame = pandas.DataFrame(
            {"a": [1.0, 1.0, 2.0, None, 3.0], "b": [1, 1, 2, 3, None]}
        )
        source, table = IngestGrain.scan_of(frame)[:2]
        g3, nulls = grain.Lattice(
            table=profile.Census(name="t", rows=table.rows, columns=()),
            source=source,
        ).measure(("a", "b"))
        assert g3 == pytest.approx((5 - 2) / 5)
        assert nulls == pytest.approx(2 / 5)

    def test_bound_ok_uses_the_distinct_product_and_the_smallest_count(self):
        table = self.table_of(
            100,
            self.column("a", 5, 100),
            self.column("b", 10, 100),
            self.column("c", 3, 40),
        )
        assert grain.Lattice(table=table, tolerance=0.5).feasible(("a", "b"))
        assert not grain.Lattice(table=table, tolerance=0.4).feasible(
            ("a", "b")
        )
        assert not grain.Lattice(table=table, tolerance=0.0).feasible(
            ("a", "c")
        )
        assert (
            grain.Lattice(table=table, tolerance=0.0).feasible(("a", "b"))
            is False
        )
        wide = self.table_of(
            100, self.column("a", 100, 100), self.column("c", 2, 40)
        )
        assert not grain.Lattice(table=wide, tolerance=0.0).feasible(("a", "c"))
        assert grain.Lattice(table=wide, tolerance=0.6).feasible(("a", "c"))

    def test_bound_ok_needs_a_row_budget_that_scales_with_the_tolerance(self):
        table = self.table_of(
            10, self.column("a", 6, 10), self.column("b", 2, 10)
        )
        assert grain.Lattice(table=table, tolerance=0.0).feasible(("a", "b"))
        assert grain.Lattice(table=table, tolerance=0.2).feasible(("a", "b"))
        assert grain.Lattice(table=table, tolerance=0.4).feasible(("a",))
        assert not grain.Lattice(table=table, tolerance=0.3).feasible(("a",))
        assert not grain.Lattice(table=table, tolerance=0.7).feasible(("b",))
        assert grain.Lattice(table=table, tolerance=0.8).feasible(("b",))

    def test_bound_ok_counts_a_constant_column_as_one_value_not_two(self):
        table = self.table_of(2, self.column("c", 1, 2))
        assert not grain.Lattice(table=table, tolerance=0.0).feasible(("c",))
        nothing = self.table_of(2, self.column("z", 0, 0))
        assert not grain.Lattice(table=nothing, tolerance=0.0).feasible(("z",))

    def test_single_column_scan_of_an_empty_table(self):
        table = self.table_of(0, self.column("a", 0, 0))
        scan = self.empty_scan(rows=0)
        nonkey = grain.Lattice(table=table).sweep(["a"], scan)
        assert scan.measured == {("a",): (1.0, 0.0)}
        assert scan.keys == []
        assert nonkey == {("a",)}

    def test_single_column_keys_carry_every_measure(self):
        table = self.table_of(
            1000, self.column("k", 1000, 1000), self.column("w", 400, 1000)
        )
        scan = self.empty_scan(rows=1000)
        nonkey = grain.Lattice(table=table).sweep(["k", "w"], scan)
        key = scan.keys[0]
        assert key == grain.Candidate(
            columns=("k",),
            g3=0.0,
            nulls=0.0,
            distinct=1000,
            rows=1000,
            small=False,
        )
        assert nonkey == {("w",)}
        small = self.empty_scan(rows=999)
        grain.Lattice(
            table=self.table_of(999, self.column("k", 999, 999))
        ).sweep(["k"], small)
        assert small.keys == [
            grain.Candidate(
                columns=("k",),
                g3=0.0,
                nulls=0.0,
                distinct=999,
                rows=999,
                small=True,
            )
        ]

    def test_single_column_with_too_many_nulls_cannot_join_a_key(self):
        table = self.table_of(
            10, self.column("n", 5, 6), self.column("m", 5, 10)
        )
        scan = self.empty_scan(rows=10, null=0.3)
        nonkey = grain.Lattice(table=table).sweep(["n", "m"], scan)
        assert scan.measured[("n",)] == (pytest.approx(0.5), pytest.approx(0.4))
        assert nonkey == {("m",)}
        looser = self.empty_scan(rows=10, null=0.4)
        assert grain.Lattice(table=table).sweep(["n", "m"], looser) == {
            ("n",),
            ("m",),
        }

    def test_level_candidates_follow_the_usable_column_order(self):
        names = ["z", "y", "x"]
        table = self.table_of(10, *(self.column(name, 9, 10) for name in names))
        nonkey = {("z",), ("y",), ("x",)}
        candidates, runnable = grain.Lattice(table=table, tolerance=0.0).layer(
            names, nonkey, 2
        )
        assert candidates == [("z", "y"), ("z", "x"), ("y", "x")]
        assert runnable == candidates
        only = {("y",), ("x",)}
        assert grain.Lattice(table=table, tolerance=0.0).layer(names, only, 2)[
            0
        ] == [("y", "x")]
        third = grain.Lattice(table=table, tolerance=0.0).layer(
            names, {("z", "y"), ("z", "x"), ("y", "x")}, 3
        )
        assert third[0] == [("z", "y", "x")]

    def test_a_level_candidate_needs_every_smaller_subset_to_be_a_non_key(self):
        names = ["a", "b", "c"]
        table = self.table_of(10, *(self.column(name, 9, 10) for name in names))
        nonkey = {("a", "b"), ("a", "c")}
        candidates, runnable = grain.Lattice(table=table, tolerance=0.0).layer(
            names, nonkey, 3
        )
        assert candidates == []
        assert runnable == []

    def test_a_non_key_pair_that_was_queried_still_reaches_level_three(self):
        n = 24
        frame = pandas.DataFrame(
            {
                "a": numpy.arange(n) % 4,
                "b": numpy.arange(n) % 6,
                "c": numpy.arange(n) // 12,
            }
        )
        table, scan = IngestGrain.scan_of(frame)[1:]
        assert grain.Lattice(table=table, tolerance=0.0).feasible(("a", "b"))
        assert [k.columns for k in scan.keys] == [("a", "b", "c")]
        assert scan.measured[("a", "b")] == (pytest.approx(0.5), 0.0)
        assert scan.done == 3

    def test_composite_key_candidates_record_distinct_rows_and_smallness(self):
        n = 20
        frame = pandas.DataFrame(
            {"a": numpy.arange(n) % 4, "b": numpy.arange(n) // 4 % 5}
        )
        frame.loc[0, "b"] = frame.loc[4, "b"]
        scan = IngestGrain.scan_of(frame, eps_key=0.1)[2]
        assert [k.columns for k in scan.keys] == [("a", "b")]
        key = scan.keys[0]
        assert key.distinct == 19
        assert key.rows == n
        assert key.small is True
        assert key.g3 == pytest.approx(0.05)
        assert key.nulls == 0.0

    def test_a_composite_key_of_exactly_the_small_table_limit_is_not_small(
        self,
    ):
        n = 1000
        frame = pandas.DataFrame(
            {"a": numpy.arange(n) % 40, "b": numpy.arange(n) // 40}
        )
        scan = IngestGrain.scan_of(frame, size=2)[2]
        assert [k.columns for k in scan.keys] == [("a", "b")]
        assert scan.keys[0].small is False
        assert scan.keys[0].distinct == 1000
        below = IngestGrain.scan_of(frame.iloc[:999], size=2)[2]
        assert below.keys[0].small is True

    def test_infer_keys_records_the_table_and_the_search_state(self):
        frame = pandas.DataFrame({"k": numpy.arange(5), "z": [3, 3, 3, 3, 3]})
        scan = IngestGrain.scan_of(frame)[2]
        assert scan.table == "t"
        assert scan.rows == 5
        assert scan.partial is False
        assert scan.tolerance == 0.0
        assert scan.null == 0.0
        assert scan.done == 2
        assert list(scan.measured) == [("k",)]

    def test_infer_keys_ignores_constant_and_empty_columns(self):
        frame = pandas.DataFrame(
            {
                "k": numpy.arange(6),
                "two": [0, 1] * 3,
                "const": [4] * 6,
                "empty": [None] * 6,
            }
        )
        scan = IngestGrain.scan_of(frame)[2]
        assert set(scan.measured) >= {("k",), ("two",)}
        assert ("const",) not in scan.measured
        assert ("empty",) not in scan.measured
        assert set(scan.measured) == {("k",), ("two",)}

    def test_a_column_with_two_values_is_usable(self):
        frame = pandas.DataFrame({"a": [0, 1, 0, 1], "b": [0, 0, 1, 1]})
        scan = IngestGrain.scan_of(frame)[2]
        assert [k.columns for k in scan.keys] == [("a", "b")]

    def test_the_default_null_tolerance_is_zero(self):
        frame = pandas.DataFrame({"k": [1.0, 2.0, 3.0, None, 5.0]})
        source, table = IngestGrain.scan_of(frame)[:2]
        scan = grain.Lattice(source=source, table=table, tolerance=0.5).search()
        assert scan.keys == []
        assert scan.null == 0.0

    def test_tolerances_may_be_exactly_one_and_the_size_exactly_one(self):
        source, table = IngestGrain.scan_of(pandas.DataFrame({"a": [1, 2, 3]}))[
            :2
        ]
        scan = grain.Lattice(
            source=source, table=table, tolerance=1.0, null=1.0
        ).search(size=1)
        assert scan.done == 1
        assert [k.columns for k in scan.keys] == [("a",)]
        assert (
            grain.Lattice(source=source, table=table, tolerance=0.0, null=1.0)
            .search()
            .null
            == 1.0
        )

    def test_invalid_tolerance_messages_name_the_argument(self):
        source, table = IngestGrain.scan_of(pandas.DataFrame({"a": [1, 2]}))[:2]
        with pytest.raises(ValueError, match=r"^eps_key must be in \[0, 1\]$"):
            grain.Lattice(source=source, table=table, tolerance=-0.1).search()
        with pytest.raises(ValueError, match=r"^eps_null must be in \[0, 1\]$"):
            grain.Lattice(source=source, table=table, null=1.1).search()
        with pytest.raises(ValueError, match=r"^max_size must be at least 1$"):
            grain.Lattice(source=source, table=table).search(size=0)

    @staticmethod
    def build_budgeted(frame):
        meter = budget.Meter(budget.Budget(queries=1000))
        db = ingest_worlds.new_database("gm")
        ingest_worlds.load(db, "t", frame)
        source = profile.Sql(db.factory, meter)
        table = profile.Census.survey(source, "t")
        return source, table, meter

    def test_each_level_charges_two_queries_and_two_scans_per_runnable_set(
        self,
    ):
        n = 24
        frame = pandas.DataFrame(
            {
                "a": numpy.arange(n) % 4,
                "b": numpy.arange(n) % 6,
                "c": numpy.arange(n) // 12,
            }
        )
        source, table, meter = self.build_budgeted(frame)
        queries_before, rows_before = meter.queries, meter.rows
        grain.Lattice(source=source, table=table).search()
        assert meter.queries - queries_before == 4
        assert meter.rows - rows_before == 96

    def test_a_stopped_level_names_the_stage_and_the_level(self):
        frame = pandas.DataFrame(
            {c: numpy.tile(numpy.arange(5), 40) for c in "abc"}
            | {"d": numpy.repeat(numpy.arange(40), 5)}
        )
        source, table = self.build_budgeted(frame)[:2]
        source.meter = budget.Meter(budget.Budget(queries=0))
        scan = grain.Lattice(source=source, table=table).search()
        stop = source.meter.stops[0]
        assert (stop.stage, stop.unit, stop.reason) == (
            "grain",
            "level 2",
            "queries",
        )
        assert scan.partial is True
        other = self.build_budgeted(frame)
        other[0].meter = budget.Meter(budget.Budget(queries=0))
        grain.Lattice(source=other[0], table=other[1]).search(stage="custom")
        assert other[0].meter.stops[0].stage == "custom"

    def test_the_level_charge_is_two_queries_for_each_runnable_set(self):
        frame = pandas.DataFrame(
            {c: numpy.tile(numpy.arange(5), 40) for c in "abc"}
            | {"d": numpy.repeat(numpy.arange(40), 5)}
        )
        source, table = self.build_budgeted(frame)[:2]
        spend = budget.Meter(budget.Budget(queries=1000))
        source.meter = spend
        scan = grain.Lattice(source=source, table=table).search(size=2)
        runnable = [
            cols
            for cols in scan.measured
            if len(cols) == 2 and ("d" in cols or cols == ("a", "b"))
        ]
        assert spend.queries == 2 * len(runnable)
        assert spend.rows == 200 * 2 * len(runnable)

    @staticmethod
    def customers_table():
        frame = pandas.DataFrame(
            {
                "customer_id": [1, 1, 2, 2],
                "customer_name": ["a", "a", "b", "b"],
                "month": [1, 2, 1, 2],
                "order_no": [10, 11, 12, 13],
            }
        )
        source, table, scan = IngestGrain.scan_of(frame)
        return source, table, scan

    def test_a_word_with_several_columns_prefers_the_identifier(self):
        table = self.customers_table()[1]
        columns, questions = grain.Unit(text="customer").align(table)
        assert columns == ("customer_id",)
        assert questions == []

    def test_match_columns_are_returned_in_table_order(self):
        table = self.customers_table()[1]
        columns, questions = grain.Unit(text="month-customer").align(table)
        assert columns == ("customer_id", "month")
        assert questions == []

    def test_match_columns_ask_about_missing_and_ambiguous_words(self):
        table = self.customers_table()[1]
        columns, questions = grain.Unit(text="warehouse customer").align(table)
        assert columns == ()
        assert questions == ["which column is 'warehouse'? found no column"]
        names = profile.Census(
            name="t",
            rows=4,
            columns=(
                self.column("a_xy", 2, 4),
                self.column("b_xy", 2, 4),
                self.column("c", 4, 4),
            ),
        )
        assert grain.Unit(text="xy").align(names) == (
            (),
            ["which column is 'xy'? found columns ['a_xy', 'b_xy']"],
        )

    def test_match_columns_without_grain_words_say_so(self):
        table = self.customers_table()[1]
        assert grain.Unit(text="the one row").align(table) == (
            (),
            ["the unit text has no grain words"],
        )

    def test_unmapped_words_give_a_complete_unknown_verdict(self):
        source, table, scan = self.customers_table()
        verdict = grain.Verdict.judge(source, table, "warehouse", scan)
        assert verdict.verdict == grain.UNKNOWN
        assert verdict.unit == "warehouse"
        assert verdict.columns == ()
        assert verdict.reason == "unit words do not map to columns"
        assert verdict.questions == (
            "which column is 'warehouse'? found no column",
        )
        assert verdict.encode()["blocks"] is True

    def test_a_matching_unit_reports_its_columns_and_reason(self):
        source, table, scan = self.customers_table()
        verdict = grain.Verdict.judge(source, table, "customer month", scan)
        assert verdict.verdict == grain.MATCH
        assert verdict.unit == "customer month"
        assert verdict.columns == ("customer_id", "month")
        assert verdict.reason == "unit columns are a key"
        assert verdict.questions == ()
        assert not verdict.blocks

    def test_a_finer_table_names_the_first_key_it_found(self):
        source, table, scan = self.customers_table()
        verdict = grain.Verdict.judge(source, table, "customer", scan)
        assert verdict.verdict == grain.FINER
        assert verdict.unit == "customer"
        assert verdict.columns == ("customer_id",)
        assert verdict.reason == (
            "unit columns repeat; the table is keyed by "
            f"{list(scan.keys[0].columns)}, so aggregation is needed"
        )
        assert len(scan.keys) > 1
        assert not verdict.blocks

    def test_a_table_without_any_key_gives_the_full_unknown_verdict(self):
        frame = pandas.DataFrame(
            {"customer_id": [1, 1, 2, 2], "x": [0, 0, 1, 1]}
        )
        source, table, scan = IngestGrain.scan_of(frame)
        verdict = grain.Verdict.judge(source, table, "customer", scan)
        assert verdict.verdict == grain.UNKNOWN
        assert verdict.unit == "customer"
        assert verdict.columns == ("customer_id",)
        assert verdict.reason == "no key found at the declared tolerance"
        assert verdict.questions == ("which columns identify a row?",)
        assert verdict.blocks

    def test_a_coarser_table_names_the_subset_that_is_a_key(self):
        frame = pandas.DataFrame(
            {"customer_id": [1, 2, 3, 4], "month": [1, 1, 2, 2]}
        )
        source, table, scan = IngestGrain.scan_of(frame)
        verdict = grain.Verdict.judge(source, table, "customer month", scan)
        assert verdict.verdict == grain.COARSER
        assert verdict.unit == "customer month"
        assert verdict.columns == ("customer_id", "month")
        assert verdict.reason == (
            "['customer_id'] is already a key, so rows are coarser than the unit"
        )
        assert verdict.questions == ()
        assert verdict.blocks

    def test_subset_verdict_stops_with_a_question_when_the_budget_does(self):
        verdict = grain.Verdict.shrink("u", ("a", "b"), lambda cols: None)
        assert verdict == grain.Verdict(
            verdict=grain.UNKNOWN,
            unit="u",
            columns=("a", "b"),
            reason="budget stopped the unit check",
            questions=("raise the ingest budget",),
        )
        assert grain.Verdict.shrink("u", ("a", "b"), lambda cols: False) is None
        assert grain.Verdict.shrink("u", ("a",), lambda cols: True) is None

    def test_subset_verdict_reports_the_first_subset_in_size_order(self):
        seen = []

        def identifies(cols):
            seen.append(cols)
            return cols == ("c",)

        verdict = grain.Verdict.shrink("u", ("a", "b", "c"), identifies)
        assert verdict.verdict == grain.COARSER
        assert verdict.unit == "u"
        assert verdict.columns == ("a", "b", "c")
        assert verdict.reason == (
            "['c'] is already a key, so rows are coarser than the unit"
        )
        assert seen == [("a",), ("b",), ("c",)]

    def test_the_unit_check_charges_the_unit_stage_and_stops_on_budget(self):
        frame = pandas.DataFrame(
            {
                "customer_id": [1, 1, 2, 2],
                "month": [1, 2, 1, 2],
                "x": [0, 1, 2, 3],
            }
        )
        db = ingest_worlds.new_database("uv")
        ingest_worlds.load(db, "t", frame)
        source = profile.Sql(db.factory)
        table = profile.Census.survey(source, "t")
        scan = grain.Lattice(source=source, table=table).search(size=1)
        source.meter = budget.Meter(budget.Budget(queries=0))
        verdict = grain.Verdict.judge(source, table, "customer month", scan)
        assert verdict.verdict == grain.UNKNOWN
        assert verdict.reason == "budget stopped the unit check"
        assert verdict.questions == ("raise the ingest budget",)
        assert verdict.unit == "customer month"
        assert verdict.columns == ("customer_id", "month")
        stop = source.meter.stops[0]
        assert (stop.stage, stop.unit) == ("unit", "customer_id,month")

    def test_the_unit_check_measures_unseen_sets_once_and_charges_for_them(
        self,
    ):
        frame = pandas.DataFrame(
            {
                "customer_id": [1, 1, 2, 2],
                "month": [1, 2, 1, 2],
                "x": [0, 1, 2, 3],
            }
        )
        db = ingest_worlds.new_database("uw")
        ingest_worlds.load(db, "t", frame)
        source = profile.Sql(db.factory)
        table = profile.Census.survey(source, "t")
        scan = grain.Lattice(source=source, table=table).search(size=1)
        spend = budget.Meter(budget.Budget(queries=100))
        source.meter = spend
        before = source.queries
        verdict = grain.Verdict.judge(source, table, "customer month", scan)
        assert verdict.verdict == grain.MATCH
        assert ("customer_id", "month") in scan.measured
        assert source.queries - before == 2
        assert spend.queries == 2
        assert spend.rows == 8

    def test_a_set_that_cannot_be_a_key_is_never_queried_by_the_unit_check(
        self,
    ):
        frame = pandas.DataFrame(
            {"customer_id": [1, 1, 2, 2], "month": [1, 2, 1, 2]}
        )
        db = ingest_worlds.new_database("ux")
        ingest_worlds.load(db, "t", frame)
        source = profile.Sql(db.factory)
        table = profile.Census.survey(source, "t")
        scan = grain.Lattice(source=source, table=table).search(size=1)
        before = source.queries
        verdict = grain.Verdict.judge(source, table, "customer", scan)
        assert source.queries == before
        assert verdict.verdict == grain.UNKNOWN

    def test_match_columns_follow_the_table_order_not_the_alphabet(self):
        table = profile.Census(
            name="t",
            rows=4,
            columns=(self.column("zone", 2, 4), self.column("alpha", 2, 4)),
        )
        assert grain.Unit(text="alpha zone").align(table) == (
            ("zone", "alpha"),
            [],
        )

    def test_a_verdict_serializes_every_field_and_whether_it_blocks(self):
        verdict = grain.Verdict(
            verdict=grain.UNKNOWN,
            unit="u",
            columns=("a", "b"),
            reason="why",
            questions=("q1", "q2"),
        )
        assert verdict.encode() == {
            "verdict": "unknown",
            "unit": "u",
            "columns": ["a", "b"],
            "reason": "why",
            "questions": ["q1", "q2"],
            "blocks": True,
        }
        match = grain.Verdict(
            verdict=grain.MATCH, unit="u", columns=("a",), reason="ok"
        )
        assert match.encode()["questions"] == []
        assert match.encode()["blocks"] is False
        assert (
            grain.Verdict(
                verdict=grain.FINER, unit="u", columns=(), reason="r"
            ).blocks
            is False
        )
        assert (
            grain.Verdict(
                verdict=grain.COARSER, unit="u", columns=(), reason="r"
            ).blocks
            is True
        )

    def test_a_scan_serializes_keys_ties_and_state(self):
        scan = self.empty_scan(
            keys=[self.candidate(("a",)), self.candidate(("b",))], done=2
        )
        document = scan.encode()
        assert document["table"] == "t"
        assert document["rows"] == 10
        assert document["keys"][0] == {
            "columns": ["a"],
            "g3": 0.0,
            "nulls": 0.0,
            "distinct": 5,
            "rows": 10,
            "small": True,
        }
        assert document["ties"] == [[["a"], ["b"]]]
        assert document["levels"] == 2
        assert document["partial"] is False
        assert document["tolerances"] == {"key": 0.0, "null": 0.0}
