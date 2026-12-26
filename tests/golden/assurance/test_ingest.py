"""Golden behaviour of relational ingest: profile, keys, joins, features."""

import datetime
import json
import sqlite3

import numpy
import pandas

from scmle.assurance.admissibility import provenance
import scmle.assurance.charter.ingest
from scmle.assurance.ingest import asof_view
from scmle.assurance.ingest import budget
from scmle.assurance.ingest import declared
from scmle.assurance.ingest import entities
from scmle.assurance.ingest import grain
from scmle.assurance.ingest import joins
from scmle.assurance.ingest import plan
from scmle.assurance.ingest import profile
from scmle.assurance.ingest import reconcile
from scmle.assurance.ingest import synthesize
from scmle.assurance.ingest.entities import blocking
from scmle.assurance.ingest.entities import fitting
from scmle.assurance.ingest.entities import resolution
from scmle.assurance.ingest.entities import sampling
from scmle.assurance.ingest.entities import similarity
from scmle.assurance.ingest.synthesize import evaluation
from scmle.assurance.ingest.synthesize import grammar
from scmle.assurance.ingest.synthesize import selection
from scmle.contracts import qualification
from scmle.data.readers import connectors
from tests.golden.assurance.worlds import Pending

TABLES = ("customers", "orders", "events")
TODAY = datetime.date(2026, 6, 1)


class World:
    """A small customers, orders and late events database on disk."""

    @staticmethod
    def frames(seed=20240601):
        rng = numpy.random.default_rng(seed)
        customers = 20
        orders = 120
        items = 300
        event = rng.uniform(0, 100, orders).round(1)
        ievent = rng.uniform(0, 100, items).round(1)
        late = rng.random(items) < 0.2
        return {
            "customers": pandas.DataFrame(
                {
                    "customer_id": numpy.arange(customers),
                    "segment": rng.choice(["a", "b", "c"], customers),
                }
            ),
            "orders": pandas.DataFrame(
                {
                    "order_id": numpy.arange(orders),
                    "customer_id": rng.integers(0, customers, orders),
                    "created": event,
                    "recorded": (event + rng.exponential(1.5, orders)).round(1),
                    "amount": rng.integers(5, 200, orders).astype(float),
                }
            ),
            "events": pandas.DataFrame(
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
        }

    @staticmethod
    def database(path):
        frames = World.frames()
        with sqlite3.connect(path) as keeper:
            for name, frame in frames.items():
                frame.to_sql(name, keeper, index=False, if_exists="replace")
        return frames, plan.opener(path)

    @staticmethod
    def views(frames):
        note = provenance.Attestation(
            "A. Owner",
            "data owner",
            "recorded at commit",
            "log table",
            "2024-01-01",
            "scope",
            "2099-01-01",
        )
        rule = asof_view.Timing(asof_view.TRANSACTION, "recorded", 0.0, note)
        orders = asof_view.View(
            frames["orders"], "customer_id", rule, "created", "orders"
        )
        events = asof_view.View(
            frames["events"], "order_id", rule, "created", "events"
        )
        dim = asof_view.View(
            frames["customers"],
            "customer_id",
            asof_view.Timing(asof_view.NON_VERSIONED),
            name="customers_now",
        )
        return orders, events, dim

    @staticmethod
    def ticks():
        state = {"now": 0.0}

        def clock():
            state["now"] += 0.001
            return state["now"]

        return clock


class TestPlan:
    def test_execute(self, golden, tmp_path):
        factory = World.database(tmp_path / "world.db")[1]
        run = plan.Plan(
            tmp_path / "ingest",
            factory,
            plan.Config(tables=TABLES, unit="customer", target="customers"),
            budget.Budget(),
            clock=lambda: 0.0,
        )
        summary = run.execute()
        written = {
            p.name: json.loads(p.read_text(encoding="utf-8"))
            for p in sorted((tmp_path / "ingest").glob("*.json"))
        }
        persisted = plan.persist(tmp_path / "other", "x.json", {"a": 1})
        golden.check(
            "ingest_plan",
            {
                "summary": summary,
                "written": written,
                "persist": [persisted, persisted.read_text(encoding="utf-8")],
                "declarations": plan.declarations(
                    [
                        {
                            "child": "orders",
                            "child_columns": ["customer_id"],
                            "parent": "customers",
                            "parent_columns": ["customer_id"],
                        }
                    ]
                ),
                "declarations_bad": golden.outcome(
                    plan.declarations, [{"child": "x"}]
                ),
            },
        )

    def test_budget(self, golden, tmp_path):
        factory = World.database(tmp_path / "world.db")[1]
        run = plan.Plan(
            tmp_path / "ingest",
            factory,
            plan.Config(
                tables=TABLES,
                unit="order",
                target="orders",
                declared=plan.declarations(
                    [
                        {
                            "child": "events",
                            "child_columns": ["order_id"],
                            "parent": "orders",
                            "parent_columns": ["order_id"],
                        }
                    ]
                ),
            ),
            budget.Budget(queries=12),
            clock=lambda: 0.0,
        )
        golden.check("ingest_plan_budget", {"summary": run.execute()})


class TestProfile:
    def test_sql(self, golden, tmp_path):
        factory = World.database(tmp_path / "world.db")[1]
        source = profile.Sql(factory)
        catalog = profile.inventory(source, TABLES)
        connector = connectors.Database(
            "sqlite://ingest/world",
            "SELECT * FROM orders ORDER BY order_id",
            factory,
        )
        golden.check(
            "ingest_profile",
            {
                "quote": [
                    profile.quote("a"),
                    golden.outcome(profile.quote, 'we"ird'),
                ],
                "quoting": profile.quoting(["a", "b c"]),
                "statement": profile.statement(
                    "SELECT {c} FROM {t}", c='"a"', t='"b"'
                ),
                "fetch": source.fetch("SELECT COUNT(*) FROM orders"),
                "scalar": source.scalar("SELECT SUM(amount) FROM orders"),
                "columns": source.columns("events"),
                "classify": [
                    profile.classify(v)
                    for v in (
                        1,
                        1.5,
                        "x",
                        None,
                        b"b",
                        True,
                    )
                ],
                "survey": profile.survey(source, "orders"),
                "inventory": catalog.to_dict(),
                "fingerprint": catalog.fingerprint,
                "table": catalog.table("customers"),
                "column": catalog.table("orders").column("amount"),
                "deterministic": [
                    profile.deterministic(q)
                    for q in (
                        "SELECT * FROM t ORDER BY id",
                        "SELECT * FROM t",
                        "SELECT random() FROM t ORDER BY 1",
                    )
                ],
                "slurp": profile.slurp(connector, 50),
                "untorn": profile.untorn(connector, 50),
                "untorn_unordered": golden.outcome(
                    profile.untorn,
                    connectors.Database(
                        "sqlite://ingest/world", "SELECT * FROM orders", factory
                    ),
                    50,
                ),
            },
        )


class TestGrainJoins:
    def test_keys(self, golden, tmp_path):
        factory = World.database(tmp_path / "world.db")[1]
        source = profile.Sql(factory)
        catalog = profile.inventory(source, TABLES)
        scans = {t: grain.keysearch(source, catalog.table(t)) for t in TABLES}
        graph = joins.discover(source, catalog, scans)
        orders = catalog.table("orders")
        golden.check(
            "ingest_grain",
            {
                "stem": [
                    grain.stem(w)
                    for w in ("orders", "customers", "classes", "id")
                ],
                "tokenize": [
                    grain.tokenize(n) for n in ("customerId", "order_line_no")
                ],
                "grains": [grain.grains(u) for u in ("customer", "order line")],
                "scans": {t: s.to_dict() for t, s in scans.items()},
                "ties": {t: s.ties() for t, s in scans.items()},
                "identifying": grain.identifying(1.0, 0.0, scans["orders"]),
                "measure": grain.measure(source, "orders", ["order_id"], 120),
                "feasible": [
                    grain.feasible(orders, ["order_id"], 0.0),
                    grain.feasible(orders, ["amount"], 0.0),
                ],
                "sweep": grain.sweep(
                    orders, ["order_id", "customer_id"], scans["orders"]
                ),
                "align": grain.align("customer", catalog.table("customers")),
                "shrink": grain.shrink(
                    "customer",
                    ("customer_id", "segment"),
                    lambda c: c == ("customer_id",),
                ),
                "judge": [
                    grain.judge(
                        source,
                        catalog.table("customers"),
                        "customer",
                        scans["customers"],
                    ),
                    grain.judge(source, orders, "invoice", scans["orders"]),
                ],
                "joins": graph.to_dict(),
                "accepted": graph.accepted(),
                "questions": graph.questions(),
                "corroborated": [
                    joins.corroborated(
                        ["customer_id"], "customers", ["customer_id"]
                    ),
                    joins.corroborated(["x"], "customers", ["customer_id"]),
                ],
                "contained": joins.contained(
                    source,
                    "orders",
                    ["customer_id"],
                    "customers",
                    ["customer_id"],
                ),
                "count": joins.count(source, "orders", ["customer_id"]),
                "match": joins.match(
                    catalog,
                    "orders",
                    ["customer_id"],
                    "customers",
                    ["customer_id"],
                ),
                "couple": joins.couple(catalog, scans),
                "link_measure": joins.measure(
                    source,
                    catalog,
                    scans,
                    "events",
                    ("order_id",),
                    "orders",
                    ("order_id",),
                    False,
                    0.0,
                ),
                "arbitrate": joins.arbitrate(graph.links),
                "overlap": joins.overlap(source, catalog, scans),
                "paths": joins.paths(graph, "customers"),
                "step": [
                    (s.source, s.target)
                    for p in joins.paths(graph, "customers")
                    for s in p
                ],
            },
        )


class TestReconcile:
    def test_totals(self, golden, tmp_path):
        frames, factory = World.database(tmp_path / "world.db")
        source = profile.Sql(factory)
        spec = scmle.assurance.charter.ingest.Expectation(
            (
                scmle.assurance.charter.ingest.Totals(
                    "orders",
                    rows=120,
                    sums=(
                        scmle.assurance.charter.ingest.Total(
                            "amount", float(frames["orders"]["amount"].sum())
                        ),
                    ),
                    column="amount",
                    checksum=declared.sha(frames["orders"]["amount"]),
                ),
                scmle.assurance.charter.ingest.Totals("customers", rows=21),
            )
        )
        report = reconcile.crosscheck(
            source,
            frames["orders"],
            "orders",
            measures=["amount"],
            joins=[reconcile.Cardinality("orders-customers", 120, 120)],
            feature_totals=[
                reconcile.Sum(
                    "amount",
                    float(frames["orders"]["amount"].sum()),
                    "SELECT SUM(amount) FROM orders",
                )
            ],
        )
        broken = reconcile.crosscheck(
            source, frames["orders"].iloc[:100], "orders", measures=["amount"]
        )
        surveyed = declared.survey(
            frames,
            {"orders": "orders", "customers": "customers"},
            spec,
            factory,
            0.0,
        )
        shape = reconcile.fingerprint()
        golden.check(
            "ingest_reconcile",
            {
                "crosscheck": report.to_dict(),
                "passed": [report.passed, broken.passed],
                "broken": broken.to_dict(),
                "blocks": [reconcile.blocks(report), reconcile.blocks(broken)],
                "authority": reconcile.authority(tmp_path),
                "fingerprint_shape": len(shape),
                "sha": declared.sha(pandas.Series([1.0, 2.0, None])),
                "check": [
                    declared.check("rows", 10, 10, 0.0, 0.0),
                    declared.check("rows", 9, 10, 0.1, 0.0),
                ],
                "locate": declared.locate(
                    frames["orders"].iloc[:4], "orders", "amount"
                ),
                "locate_missing": golden.outcome(
                    declared.locate, frames["orders"], "orders", "nope"
                ),
                "reconcile": declared.reconcile(frames, spec, 0.0),
                "query": declared.query(
                    source,
                    frames["orders"][["amount"]],
                    "orders",
                    ["amount"],
                    0.0,
                ),
                "compare": declared.compare(
                    "orders",
                    frames["orders"],
                    "orders",
                    spec.tables[0],
                    source,
                    0.0,
                ),
                "survey": surveyed,
                "require": [
                    golden.outcome(declared.require, {"checks": []}),
                    golden.outcome(declared.require, {"checks": surveyed}),
                ],
            },
        )


class TestViews:
    def test_views(self, golden):
        frames = World.frames()
        orders, events, dim = World.views(frames)
        targets = pandas.DataFrame(
            {"customer_id": numpy.arange(20), "moment": numpy.full(20, 70.0)}
        )
        prepared = asof_view.View.freeze(orders, frames["orders"])
        meter = budget.Meter(
            budget.Budget(queries=3, scanned=500, seconds=10.0),
            clock=World.ticks(),
        )
        admitted = [meter.admit("profile", "t", rows) for rows in (200,) * 4]
        golden.check(
            "ingest_views",
            {
                "convert": asof_view.convert(pandas.Series([1.5, 2.0])),
                "stamp": asof_view.stamp(pandas.Series([0.0, 86400.0])),
                "weakest": asof_view.weakest(
                    [qualification.Tier.CONFIRMED, qualification.Tier.ATTESTED]
                ),
                "timing": [
                    orders.rule.tier(TODAY),
                    dim.rule.tier(TODAY),
                    orders.rule.tier(),
                ],
                "tier": [orders.tier, events.tier, dim.tier],
                "visible": orders.visible(
                    evaluation.outcomes(
                        targets.iloc[:5], "customer_id", "moment", 1.0, orders
                    )
                ),
                "freeze": prepared(),
                "evidence": [
                    orders.evidence(TODAY),
                    dim.evidence(TODAY),
                    events.evidence(TODAY),
                ],
                "bad_timing": golden.outcome(asof_view.Timing, "magic"),
                "budget": budget.Budget(queries=3).to_dict(),
                "stop": budget.Stop("profile", "t", "out of queries").to_dict(),
                "admitted": admitted,
                "meter": meter.to_dict(),
                "shortfall": [
                    meter.shortfall(10),
                    budget.Meter(
                        budget.Budget(), clock=World.ticks()
                    ).shortfall(10),
                ],
                "partial": meter.partial,
            },
        )


class TestEntities:
    def test_resolution(self, golden):
        records = pandas.DataFrame(
            {
                "name": [
                    "John Smith",
                    "Jon Smith",
                    "Mary Jones",
                    "Marie Jones",
                    "Ann Lee",
                    "Anne Lee",
                    "Bob Stone",
                    "Robert Stone",
                ],
                "zip": [
                    "1000",
                    "1000",
                    "2000",
                    "2000",
                    "3000",
                    "3000",
                    "4000",
                    "4001",
                ],
                "dob": [
                    "1980",
                    "1980",
                    "1975",
                    None,
                    "1990",
                    "1990",
                    "1960",
                    "1960",
                ],
            }
        )
        fields = [
            blocking.Field("name", fuzzy=True),
            blocking.Field("zip"),
            blocking.Field("dob"),
        ]
        passes = [blocking.Pass("zip"), blocking.Pass("name", "soundex")]
        pairs, skipped = blocking.pairing(records, passes)
        levels = entities.compare(records, fields, pairs)
        model = fitting.em(levels)
        truth = {(0, 1), (2, 3), (4, 5), (6, 7)}
        weights = numpy.linspace(-2, 6, len(pairs))
        result = entities.resolve(
            records,
            fields,
            passes,
            labeler=lambda i, j: (i, j) in truth,
            reviewer="r",
            per_band=5,
            seed=0,
        )
        golden.check(
            "ingest_entities",
            {
                "normalize": [
                    similarity.normalize(v)
                    for v in (
                        " Jöhn  SMITH ",
                        None,
                        12,
                    )
                ],
                "jaro": similarity.jaro("martha", "marhta"),
                "jarowinkler": similarity.jarowinkler("dixon", "dicksonx"),
                "soundex": [
                    similarity.soundex(w)
                    for w in ("Robert", "Rupert", "", "Ashcraft")
                ],
                "pairing": [pairs, skipped],
                "pass_key": [
                    [p.key(v) for v in ("John Smith", "1000", None)]
                    for p in passes
                ],
                "compare": levels,
                "em": model,
                "weights": model.weights(levels),
                "components": fitting.components(6, [(0, 1), (1, 2), (4, 5)]),
                "isolate": resolution.isolate(10, 3, 0.5, 2),
                "resolve": result,
                "resolution": result.to_dict(),
                "grade": resolution.grade(
                    [0, 0, 1, 1, 2, 2, 3, 4], result, sorted(truth)
                ),
                "stratify": sampling.stratify(numpy.arange(10), 3),
                "appraise": sampling.appraise(
                    weights,
                    pairs,
                    1.0,
                    lambda i, j: (i, j) in truth,
                    "r",
                    3,
                    0,
                    bands=3,
                    draws=200,
                ),
                "calibrate": sampling.calibrate(
                    weights,
                    pairs,
                    0.3,
                    lambda i, j: (i, j) in truth,
                    "r",
                    3,
                    0.9,
                    0,
                ),
                "calibrate_unlabeled": sampling.calibrate(
                    weights, pairs, 0.3, None, "", 3, 0.9, 0
                ),
                "weakest": sampling.weakest(weights, weights > 1),
                "cutoffs": sampling.cutoffs(
                    [
                        sampling.Band(-2.0, 0.0, 5, 5, 0),
                        sampling.Band(0.0, 3.0, 5, 5, 3),
                        sampling.Band(3.0, 6.0, 5, 5, 5),
                    ],
                    0.9,
                ),
            },
        )


class TestSynthesize:
    def test_features(self, golden):
        frames = World.frames()
        orders, events, dim = World.views(frames)
        targets = pandas.DataFrame(
            {"customer_id": numpy.arange(20), "moment": numpy.full(20, 70.0)}
        )
        source = grammar.Source(orders, "customer_id")
        parent = grammar.Source(dim, "customer_id", synthesize.PARENT)
        nests = [grammar.Nest(source, events, "order_id")]
        specs = grammar.propose([source, parent], nests)
        found = synthesize.synthesize(
            targets,
            "moment",
            [source, parent],
            nests,
            lag_days=1.0,
            max_features=40,
        )
        table = synthesize.lineage(
            found, 1.0, [orders, events, dim], today=TODAY
        )
        rows = orders.visible(
            evaluation.outcomes(targets, "customer_id", "moment", 1.0, orders)
        )
        golden.check(
            "ingest_synthesize",
            {
                "caption": [grammar.caption(None), grammar.caption(7.0)],
                "sift": grammar.sift(source),
                "roll": grammar.roll(
                    0, "orders", ["amount"], ["segment"], [None, 30.0]
                ),
                "nest": grammar.nest([source], nests, [30.0]),
                "propose": specs,
                "expression": [s.expression() for s in specs],
                "outcomes": evaluation.outcomes(
                    targets, "customer_id", "moment", 1.0, orders
                ),
                "visible": rows,
                "fold": [
                    golden.outcome(evaluation.fold, rows, p, v, w, 20)
                    for p, v, w in (
                        ("sum", "amount", 30.0),
                        ("count", None, None),
                        ("slope", "amount", 90.0),
                        ("time_since_last", None, 7.0),
                    )
                ],
                "aggregate": golden.outcome(
                    evaluation.aggregate,
                    rows,
                    "mean",
                    "amount",
                    pandas.RangeIndex(20),
                ),
                "slope": golden.outcome(evaluation.slope, rows, "amount"),
                "evaluate": evaluation.evaluate(
                    specs[0], targets, "moment", [source, parent], nests, 1.0
                ),
                "describe": selection.describe(
                    specs[0], [source, parent], nests, 1.0
                ),
                "fingerprint": selection.fingerprint(pandas.Series([1.0, 2.0])),
                "synthesize": found.to_dict(),
                "frame": found.frame,
                "kept": found.kept(),
                "lineage": table.to_dict(),
                "tiers": table.tiers(TODAY),
                "strict": golden.outcome(
                    synthesize.synthesize,
                    targets,
                    "moment",
                    [source, parent],
                    nests,
                    lag_days=1.0,
                    max_features=5,
                    strict=True,
                ),
            },
        )


@Pending.mark("ingest_ledger", "enlist and plurality write the ledger")
class TestLedgerFeatures:
    def test_enlist(self, golden, tmp_path):
        from fractions import Fraction

        from scmle.assurance.ledger import ledger
        from scmle.assurance.ledger import online_fdr

        frames = World.frames()
        orders = World.views(frames)[0]
        targets = pandas.DataFrame(
            {"customer_id": numpy.arange(20), "moment": numpy.full(20, 70.0)}
        )
        found = synthesize.synthesize(
            targets,
            "moment",
            [grammar.Source(orders, "customer_id")],
            lag_days=1.0,
            max_features=10,
        )
        book = ledger.Ledger.create(
            tmp_path / "ledger.jsonl",
            charter_hash="c" * 64,
            config=online_fdr.Settings(online_fdr.ELOND, Fraction(1, 10)),
            alpha_confirm=Fraction(1, 20),
            seed=7,
        )
        golden.check(
            "ingest_ledger",
            {
                "enlist": selection.enlist(book, found),
                "plurality": [
                    golden.outcome(selection.plurality, 10, book),
                    golden.outcome(selection.plurality, 4, book),
                ],
            },
        )
