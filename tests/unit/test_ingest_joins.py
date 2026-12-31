"""Join discovery by exact inclusion with conservative acceptance."""

import numpy
import pandas

from benchmarks.qualification import ingest_worlds
from scmle.assurance.ingest import budget
from scmle.assurance.ingest import grain
from scmle.assurance.ingest import joins
from scmle.assurance.ingest import profile


class TestIngestJoins:
    """The ingest joins tests."""

    @staticmethod
    def graph_of(db, tables, declared=(), eps_fk=0.0):
        source = db.source()
        catalog = profile.Catalog.inventory(source, tables)
        scans = {
            t.name: grain.Lattice(source=source, table=t).search()
            for t in catalog.tables
        }
        return (
            source,
            catalog,
            scans,
            joins.Discovery(
                source=source, catalog=catalog, scans=scans, tolerance=eps_fk
            ).discover(declared=declared),
        )

    @staticmethod
    def two_tables(child_col="customer_id", child_values=None, parents=40):
        db = ingest_worlds.new_database("j")
        ingest_worlds.load(
            db,
            "customer",
            pandas.DataFrame({"id": numpy.arange(1, parents + 1)}),
        )
        values = (
            child_values
            if child_values is not None
            else numpy.arange(1, 101) % parents + 1
        )
        ingest_worlds.load(
            db,
            "fact",
            pandas.DataFrame({"id": numpy.arange(100), child_col: values}),
        )
        return db

    @staticmethod
    def find(graph, column):
        return [link for link in graph.links if link.child_columns == (column,)]

    def test_named_exact_containment_is_accepted(self):
        db = self.two_tables()
        graph = self.graph_of(db, ["customer", "fact"])[3]
        link = self.find(graph, "customer_id")[0]
        assert link.decision == joins.ACCEPTED
        assert link.cardinality == joins.MANY_TO_ONE
        assert link.containment == 1.0

    def test_coincidental_inclusion_stays_a_candidate(self):
        db = self.two_tables(child_col="qty")
        graph = self.graph_of(db, ["customer", "fact"])[3]
        link = self.find(graph, "qty")[0]
        assert link.decision == joins.CANDIDATE
        assert not link.joinable
        assert graph.questions()

    def test_partial_containment_is_candidate_or_absent(self):
        values = numpy.arange(1, 101) % 60 + 1  # 41..60 have no parent
        db = self.two_tables(child_values=values)
        strict = self.graph_of(db, ["customer", "fact"], eps_fk=0.0)[3]
        assert self.find(strict, "customer_id") == []
        loose = self.graph_of(db, ["customer", "fact"], eps_fk=0.5)[3]
        link = self.find(loose, "customer_id")[0]
        assert link.decision == joins.CANDIDATE
        assert 0.5 < link.containment < 1.0

    def test_declared_key_is_accepted_and_violation_is_flagged(self):
        declared = (
            joins.Reference(
                child="fact",
                child_columns=("qty",),
                parent="customer",
                parent_columns=("id",),
            ),
        )
        db = self.two_tables(child_col="qty")
        graph = self.graph_of(db, ["customer", "fact"], declared)[3]
        link = self.find(graph, "qty")[0]
        assert link.declared and link.decision == joins.ACCEPTED
        bad = self.two_tables(child_values=numpy.arange(1, 101) + 30)
        broken = (
            joins.Reference(
                child="fact",
                child_columns=("customer_id",),
                parent="customer",
                parent_columns=("id",),
            ),
        )
        graph = self.graph_of(bad, ["customer", "fact"], broken)[3]
        link = self.find(graph, "customer_id")[0]
        assert link.decision == joins.VIOLATED

    def test_twin_parents_are_resolved_by_table_name_or_asked(self):
        db = ingest_worlds.new_database("twin")
        for name in ("user", "account"):
            ingest_worlds.load(
                db, name, pandas.DataFrame({"id": numpy.arange(1, 51)})
            )
        ingest_worlds.load(
            db,
            "fact",
            pandas.DataFrame(
                {
                    "id": numpy.arange(100),
                    "user_id": numpy.arange(100) % 50 + 1,
                    "owner_id": numpy.arange(100) % 50 + 1,
                }
            ),
        )
        graph = self.graph_of(db, ["user", "account", "fact"])[3]
        named = self.find(graph, "user_id")
        assert {link.parent: link.decision for link in named} == {
            "user": joins.ACCEPTED,
            "account": joins.CANDIDATE,
        }
        assert all(
            link.decision == joins.CANDIDATE
            for link in self.find(graph, "owner_id")
        )

    def test_many_to_many_is_reported_and_never_accepted(self):
        db = ingest_worlds.new_database("m2m")
        ingest_worlds.load(
            db, "a", pandas.DataFrame({"id": range(30), "tag": [0, 1, 2] * 10})
        )
        ingest_worlds.load(
            db, "b", pandas.DataFrame({"id": range(30), "tag": [0, 1, 2] * 10})
        )
        source, catalog, scans, graph = self.graph_of(db, ["a", "b"])
        found = joins.Discovery(
            source=source, catalog=catalog, scans=scans
        ).overlap()
        assert [link.cardinality for link in found] == [joins.MANY_TO_MANY]
        assert not found[0].joinable
        assert all(link.child_columns != ("tag",) for link in graph.accepted())

    @staticmethod
    def many_to_many_world():
        db = ingest_worlds.new_database("m2m-budget")
        for name in ("a", "b", "c"):
            ingest_worlds.load(
                db,
                name,
                pandas.DataFrame({"id": range(30), "tag": [0, 1, 2] * 10}),
            )
        return db

    def test_many_to_many_charges_the_budget_per_pair_and_stops_at_a_boundary(
        self,
    ):
        db = self.many_to_many_world()
        plain = db.source()
        catalog = profile.Catalog.inventory(plain, ["a", "b", "c"])
        scans = {
            t.name: grain.Lattice(source=plain, table=t).search()
            for t in catalog.tables
        }
        free = joins.Discovery(
            source=plain, catalog=catalog, scans=scans
        ).overlap()
        assert len(free) == 3

        # room for exactly one pair (60 rows scanned, two queries)
        meter = budget.Meter(budget.Budget(scanned=60))
        limited = profile.Sql(db.factory, meter)
        found = joins.Discovery(
            source=limited, catalog=catalog, scans=scans
        ).overlap()
        assert len(found) == 1
        assert meter.rows == 60
        assert [stop.stage for stop in meter.stops] == ["many_to_many"]
        assert meter.stops[0].reason == "rows"
        assert meter.partial

    def test_many_to_many_without_a_meter_or_with_room_is_unchanged(self):
        db = self.many_to_many_world()
        plain = db.source()
        catalog = profile.Catalog.inventory(plain, ["a", "b", "c"])
        scans = {
            t.name: grain.Lattice(source=plain, table=t).search()
            for t in catalog.tables
        }
        meter = budget.Meter(budget.Budget())
        roomy = profile.Sql(db.factory, meter)
        assert (
            len(
                joins.Discovery(
                    source=roomy, catalog=catalog, scans=scans
                ).overlap()
            )
            == 3
        )
        assert not meter.partial

    def test_paths_go_up_and_down_to_depth_two_without_revisiting(self):
        jw = ingest_worlds.surrogate_world(4)
        source = jw.db.source()
        catalog = profile.Catalog.inventory(source, jw.tables)
        scans = {
            t.name: grain.Lattice(source=source, table=t).search()
            for t in catalog.tables
        }
        declared = tuple(
            joins.Reference(
                child=c, child_columns=(col,), parent=p, parent_columns=("id",)
            )
            for c, col, p in jw.truth
        )
        graph = joins.Discovery(
            source=source, catalog=catalog, scans=scans
        ).discover(declared=declared)
        found = graph.paths("fact", 2)
        assert found
        assert all(len(p) <= 2 for p in found)
        for path in found:
            seen = ["fact"]
            for step in path:
                assert step.source == seen[-1]
                seen.append(step.target)
            assert len(set(seen)) == len(seen)
        assert graph.paths("fact", 0) == []
        assert {p[0].direction for p in found} == {"up"}
        assert {p[0].direction for p in graph.paths("customer", 1)} == {"down"}

    def test_surrogate_worlds_have_no_spurious_accepts(self):
        spurious = 0
        for seed in range(30):
            jw = ingest_worlds.surrogate_world(seed)
            graph = self.graph_of(jw.db, jw.tables)[3]
            spurious += sum(
                (link.child, link.child_columns[0], link.parent) not in jw.truth
                for link in graph.accepted()
            )
        assert spurious == 0

    def test_name_supports_rules(self):
        assert grain.Unit.corroborated(("customer_id",), "customer", ("id",))
        assert grain.Unit.corroborated(("customer_id",), "customers", ("id",))
        assert grain.Unit.corroborated(("user_id",), "accounts", ("user_id",))
        assert not grain.Unit.corroborated(("qty",), "customer", ("id",))
        assert not grain.Unit.corroborated(("label",), "account", ("label",))
        assert grain.Unit.corroborated(("a", "b"), "t", ("a", "b"))
