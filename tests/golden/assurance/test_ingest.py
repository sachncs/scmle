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
from scmle.data.relational import stores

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
        return frames, stores.Store.opener(path)

    @staticmethod
    def views(frames):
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
            frames["orders"], "customer_id", rule, "created", "orders"
        )
        events = asof_view.View(
            frames["events"], "order_id", rule, "created", "events"
        )
        dim = asof_view.View(
            frames["customers"],
            "customer_id",
            asof_view.Unversioned(),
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
        persisted = plan.Plan(
            tmp_path / "other", factory, plan.Config(tables=TABLES)
        ).persist("x.json", {"a": 1})
        golden.check(
            "ingest_plan",
            {
                "summary": summary,
                "written": written,
                "persist": [persisted, persisted.read_text(encoding="utf-8")],
                "declarations": plan.Config.declarations(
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
                    plan.Config.declarations, [{"child": "x"}]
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
                declared=plan.Config.declarations(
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
        catalog = profile.Catalog.inventory(source, TABLES)
        connector = connectors.Database(
            "sqlite://ingest/world",
            "SELECT * FROM orders ORDER BY order_id",
            factory,
        )
        golden.check(
            "ingest_profile",
            {
                "quote": [
                    profile.Sql.quote("a"),
                    golden.outcome(profile.Sql.quote, 'we"ird'),
                ],
                "quoting": profile.Sql.quoting(["a", "b c"]),
                "statement": profile.Sql.statement(
                    "SELECT {c} FROM {t}", c='"a"', t='"b"'
                ),
                "fetch": source.fetch("SELECT COUNT(*) FROM orders"),
                "scalar": source.scalar("SELECT SUM(amount) FROM orders"),
                "columns": source.columns("events"),
                "classify": [
                    profile.Aggregates.classify(v)
                    for v in (
                        1,
                        1.5,
                        "x",
                        None,
                        b"b",
                        True,
                    )
                ],
                "survey": profile.Census.survey(source, "orders"),
                "inventory": catalog.encode(),
                "fingerprint": catalog.fingerprint,
                "table": catalog.table("customers"),
                "column": catalog.table("orders").column("amount"),
                "deterministic": [
                    profile.Reading.deterministic(q)
                    for q in (
                        "SELECT * FROM t ORDER BY id",
                        "SELECT * FROM t",
                        "SELECT random() FROM t ORDER BY 1",
                    )
                ],
                "slurp": profile.Reading.slurp(connector, 50),
                "untorn": profile.Reading.untorn(connector, 50),
                "untorn_unordered": golden.outcome(
                    profile.Reading.untorn,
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
        catalog = profile.Catalog.inventory(source, TABLES)
        scans = {
            t: grain.Lattice(source=source, table=catalog.table(t)).search()
            for t in TABLES
        }
        graph = joins.Discovery(
            source=source, catalog=catalog, scans=scans
        ).discover()
        orders = catalog.table("orders")
        probe = joins.Probe(source=source, catalog=catalog)
        golden.check(
            "ingest_grain",
            {
                "stem": [
                    grain.Unit.stem(w)
                    for w in ("orders", "customers", "classes", "id")
                ],
                "tokenize": [
                    grain.Unit.tokenize(n)
                    for n in ("customerId", "order_line_no")
                ],
                "grains": [
                    grain.Unit(text=u).grains()
                    for u in ("customer", "order line")
                ],
                "scans": {t: s.encode() for t, s in scans.items()},
                "ties": {t: s.ties() for t, s in scans.items()},
                "identifying": scans["orders"].identifying(1.0, 0.0),
                "measure": grain.Lattice(table=orders, source=source).measure(
                    ["order_id"]
                ),
                "feasible": [
                    grain.Lattice(table=orders, tolerance=0.0).feasible(
                        ["order_id"]
                    ),
                    grain.Lattice(table=orders, tolerance=0.0).feasible(
                        ["amount"]
                    ),
                ],
                "sweep": grain.Lattice(table=orders).sweep(
                    ["order_id", "customer_id"], scans["orders"]
                ),
                "align": grain.Unit(text="customer").align(
                    catalog.table("customers")
                ),
                "shrink": grain.Verdict.shrink(
                    "customer",
                    ("customer_id", "segment"),
                    lambda c: c == ("customer_id",),
                ),
                "judge": [
                    grain.Verdict.judge(
                        source,
                        catalog.table("customers"),
                        "customer",
                        scans["customers"],
                    ),
                    grain.Verdict.judge(
                        source, orders, "invoice", scans["orders"]
                    ),
                ],
                "joins": graph.encode(),
                "accepted": graph.accepted(),
                "questions": graph.questions(),
                "corroborated": [
                    grain.Unit.corroborated(
                        ["customer_id"], "customers", ["customer_id"]
                    ),
                    grain.Unit.corroborated(
                        ["x"], "customers", ["customer_id"]
                    ),
                ],
                "contained": probe.contained(
                    "orders",
                    ["customer_id"],
                    "customers",
                    ["customer_id"],
                ),
                "count": probe.count("orders", ["customer_id"]),
                "match": probe.match(
                    "orders",
                    ["customer_id"],
                    "customers",
                    ["customer_id"],
                ),
                "couple": joins.Discovery(
                    source=source, catalog=catalog, scans=scans
                ).couple(),
                "link_measure": joins.Discovery(
                    source=source, catalog=catalog, scans=scans, tolerance=0.0
                ).measure(
                    "events", ("order_id",), "orders", ("order_id",), False
                ),
                "arbitrate": joins.Joins(links=tuple(graph.links)).arbitrate(),
                "overlap": joins.Discovery(
                    source=source, catalog=catalog, scans=scans
                ).overlap(),
                "paths": graph.paths("customers"),
                "step": [
                    (s.source, s.target)
                    for p in graph.paths("customers")
                    for s in p
                ],
            },
        )


class TestReconcile:
    def test_totals(self, golden, tmp_path):
        frames, factory = World.database(tmp_path / "world.db")
        source = profile.Sql(factory)
        spec = scmle.assurance.charter.ingest.Expectation(
            tables=(
                scmle.assurance.charter.ingest.Totals(
                    view="orders",
                    rows=120,
                    sums=(
                        scmle.assurance.charter.ingest.Total(
                            column="amount",
                            total=float(frames["orders"]["amount"].sum()),
                        ),
                    ),
                    column="amount",
                    checksum=declared.Check.sha(frames["orders"]["amount"]),
                ),
                scmle.assurance.charter.ingest.Totals(
                    view="customers", rows=21
                ),
            )
        )
        report = reconcile.Report.crosscheck(
            source,
            frames["orders"],
            "orders",
            measures=["amount"],
            joins=[
                reconcile.Cardinality(
                    name="orders-customers", rows=120, output=120
                )
            ],
            totals=[
                reconcile.Sum(
                    name="amount",
                    extract=float(frames["orders"]["amount"].sum()),
                    sql="SELECT SUM(amount) FROM orders",
                )
            ],
        )
        broken = reconcile.Report.crosscheck(
            source, frames["orders"].iloc[:100], "orders", measures=["amount"]
        )
        surveyed = declared.Frames(frames=frames, tolerance=0.0).survey(
            {"orders": "orders", "customers": "customers"}, spec, factory
        )
        shape = reconcile.Report.fingerprint()
        golden.check(
            "ingest_reconcile",
            {
                "crosscheck": report.encode(),
                "passed": [report.passed, broken.passed],
                "broken": broken.encode(),
                "blocks": [report.blocks(), broken.blocks()],
                "authority": reconcile.Report.authority(tmp_path),
                "fingerprint_shape": len(shape),
                "sha": declared.Check.sha(pandas.Series([1.0, 2.0, None])),
                "check": [
                    declared.Check(
                        name="rows", extract=10, source=10, gap=0.0, limit=0.0
                    ).encode(),
                    declared.Check(
                        name="rows", extract=9, source=10, gap=0.1, limit=0.0
                    ).encode(),
                ],
                "locate": declared.Frames(
                    frames={"orders": frames["orders"].iloc[:4]}, tolerance=0.0
                ).locate("orders", "amount"),
                "locate_missing": golden.outcome(
                    declared.Frames(
                        frames={"orders": frames["orders"]}, tolerance=0.0
                    ).locate,
                    "orders",
                    "nope",
                ),
                "reconcile": declared.Frames(
                    frames=frames, tolerance=0.0
                ).reconcile(spec),
                "query": declared.Frames(frames={}, tolerance=0.0).query(
                    source, frames["orders"][["amount"]], "orders", ["amount"]
                ),
                "compare": declared.Frames(
                    frames={"orders": frames["orders"]}, tolerance=0.0
                ).compare("orders", "orders", spec.tables[0], source),
                "survey": surveyed,
                "require": [
                    golden.outcome(
                        declared.Report(document={"checks": []}).require
                    ),
                    golden.outcome(
                        declared.Report(document={"checks": surveyed}).require
                    ),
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
                "convert": asof_view.Times(
                    values=pandas.Series([1.5, 2.0])
                ).days(),
                "stamp": asof_view.Times(
                    values=pandas.Series([0.0, 86400.0])
                ).stamp(),
                "weakest": asof_view.Timing.weakest(
                    [qualification.Tier.CONFIRMED, qualification.Tier.ATTESTED]
                ),
                "timing": [
                    orders.rule.tier(TODAY),
                    dim.rule.tier(TODAY),
                    orders.rule.tier(),
                ],
                "tier": [orders.tier, events.tier, dim.tier],
                "visible": orders.visible(
                    evaluation.Context(
                        targets=targets.iloc[:5],
                        moment="moment",
                        sources=(),
                        lag=1.0,
                    ).outcomes("customer_id", orders)
                ),
                "freeze": prepared(),
                "evidence": [
                    orders.evidence(TODAY),
                    dim.evidence(TODAY),
                    events.evidence(TODAY),
                ],
                "bad_timing": golden.outcome(
                    asof_view.Timing.build, mode="magic"
                ),
                "budget": budget.Budget(queries=3).encode(),
                "stop": budget.Stop(
                    stage="profile", unit="t", reason="out of queries"
                ).encode(),
                "admitted": admitted,
                "meter": meter.encode(),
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
            blocking.Field(name="name", fuzzy=True),
            blocking.Field(name="zip"),
            blocking.Field(name="dob"),
        ]
        passes = [blocking.Exact(field="zip"), blocking.Soundex(field="name")]
        pairs, skipped = blocking.Blocking(passes=passes).pairs(records)
        levels = entities.Resolver(fields=fields).compare(records, pairs)
        model = fitting.Model.fit(levels)
        truth = {(0, 1), (2, 3), (4, 5), (6, 7)}
        weights = numpy.linspace(-2, 6, len(pairs))
        result = entities.Resolver(
            fields=fields,
            passes=passes,
            labeler=lambda i, j: (i, j) in truth,
            reviewer="r",
            quota=5,
            seed=0,
        ).resolve(records)
        golden.check(
            "ingest_entities",
            {
                "normalize": [
                    similarity.Text.normalize(v)
                    for v in (
                        " Jöhn  SMITH ",
                        None,
                        12,
                    )
                ],
                "jaro": similarity.Text("martha").jaro("marhta"),
                "jarowinkler": similarity.Text("dixon").jarowinkler("dicksonx"),
                "soundex": [
                    similarity.Text(w).soundex()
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
                "components": fitting.Forest(6).components(
                    [(0, 1), (1, 2), (4, 5)]
                ),
                "isolate": resolution.Resolution.isolate(10, 3, 0.5, 2),
                "resolve": result,
                "resolution": result.encode(),
                "grade": resolution.Quality.grade(
                    [0, 0, 1, 1, 2, 2, 3, 4], result, sorted(truth)
                ),
                "stratify": sampling.Sample.stratify(numpy.arange(10), 3),
                "appraise": sampling.Sample(
                    weights=weights,
                    pairs=pairs,
                    labeler=lambda i, j: (i, j) in truth,
                    reviewer="r",
                    quota=3,
                    seed=0,
                ).appraise(1.0, bands=3, draws=200),
                "calibrate": sampling.Sample(
                    weights=weights,
                    pairs=pairs,
                    labeler=lambda i, j: (i, j) in truth,
                    reviewer="r",
                    quota=3,
                    seed=0,
                ).calibrate(0.3, 0.9),
                "calibrate_unlabeled": sampling.Sample(
                    weights=weights,
                    pairs=pairs,
                    labeler=None,
                    reviewer="",
                    quota=3,
                    seed=0,
                ).calibrate(0.3, 0.9),
                "weakest": sampling.Sample(weights=weights, pairs=()).weakest(
                    weights > 1
                ),
                "cutoffs": sampling.Estimate(
                    precision=(0.0, 0.0, 0.0),
                    recall=(0.0, 0.0, 0.0),
                    bands=(
                        sampling.Band(
                            low=-2.0, high=0.0, pairs=5, sampled=5, matches=0
                        ),
                        sampling.Band(
                            low=0.0, high=3.0, pairs=5, sampled=5, matches=3
                        ),
                        sampling.Band(
                            low=3.0, high=6.0, pairs=5, sampled=5, matches=5
                        ),
                    ),
                    reviewer="",
                ).cutoffs(0.9),
            },
        )


class TestSynthesize:
    def test_features(self, golden):
        frames = World.frames()
        orders, events, dim = World.views(frames)
        targets = pandas.DataFrame(
            {"customer_id": numpy.arange(20), "moment": numpy.full(20, 70.0)}
        )
        source = grammar.Source(view=orders, anchor="customer_id")
        parent = grammar.Source(
            view=dim, anchor="customer_id", role=grammar.PARENT
        )
        nests = [grammar.Nest(mid=source, leaf=events, link="order_id")]
        specs = grammar.Grammar(sources=[source, parent], nests=nests).propose()
        found = selection.Selection.synthesize(
            evaluation.Context(
                targets=targets,
                moment="moment",
                sources=[source, parent],
                nests=nests,
                lag=1.0,
            ),
            cap=40,
        )
        table = found.lineage(1.0, [orders, events, dim], today=TODAY)
        rows = orders.visible(
            evaluation.Context(
                targets=targets, moment="moment", sources=(), lag=1.0
            ).outcomes("customer_id", orders)
        )
        golden.check(
            "ingest_synthesize",
            {
                "caption": [
                    grammar.Feature.caption(None),
                    grammar.Feature.caption(7.0),
                ],
                "sift": source.sift(),
                "roll": grammar.Grammar(sources=(), windows=[None, 30.0]).roll(
                    0, "orders", ["amount"], ["segment"]
                ),
                "nest": grammar.Grammar(
                    sources=[source], nests=nests, windows=[30.0]
                ).nest(),
                "propose": specs,
                "expression": [s.expression() for s in specs],
                "outcomes": evaluation.Context(
                    targets=targets, moment="moment", sources=(), lag=1.0
                ).outcomes("customer_id", orders),
                "visible": rows,
                "fold": [
                    golden.outcome(
                        evaluation.Primitive.named(p).fold, rows, v, w, 20
                    )
                    for p, v, w in (
                        ("sum", "amount", 30.0),
                        ("count", None, None),
                        ("slope", "amount", 90.0),
                        ("time_since_last", None, 7.0),
                    )
                ],
                "aggregate": golden.outcome(
                    evaluation.Primitive.named("mean").reduce,
                    rows,
                    "amount",
                    pandas.RangeIndex(20),
                ),
                "slope": golden.outcome(
                    evaluation.Slope.regress, rows, "amount"
                ),
                "evaluate": specs[0].evaluate(
                    evaluation.Context(
                        targets=targets,
                        moment="moment",
                        sources=[source, parent],
                        nests=nests,
                        lag=1.0,
                    )
                ),
                "describe": specs[0].describe(
                    evaluation.Context(
                        targets=targets,
                        moment="moment",
                        sources=[source, parent],
                        nests=nests,
                        lag=1.0,
                    )
                ),
                "fingerprint": selection.Selection.fingerprint(
                    pandas.Series([1.0, 2.0])
                ),
                "synthesize": found.encode(),
                "frame": found.frame,
                "kept": found.kept(),
                "lineage": table.encode(),
                "tiers": table.tiers(TODAY),
                "strict": golden.outcome(
                    selection.Selection.synthesize,
                    evaluation.Context(
                        targets=targets,
                        moment="moment",
                        sources=[source, parent],
                        nests=nests,
                        lag=1.0,
                    ),
                    cap=5,
                    strict=True,
                ),
            },
        )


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
        found = selection.Selection.synthesize(
            evaluation.Context(
                targets=targets,
                moment="moment",
                sources=[grammar.Source(view=orders, anchor="customer_id")],
                lag=1.0,
            ),
            cap=10,
        )
        book = ledger.Ledger.create(
            tmp_path / "ledger.jsonl",
            charter_hash="c" * 64,
            config=online_fdr.Settings(
                rule=online_fdr.ELOND, alpha=Fraction(1, 10)
            ),
            alpha=Fraction(1, 20),
            seed=7,
        )
        golden.check(
            "ingest_ledger",
            {
                "enlist": found.enlist(book),
                "plurality": [
                    golden.outcome(selection.Selection.plurality, 10, book),
                    golden.outcome(selection.Selection.plurality, 4, book),
                ],
            },
        )
