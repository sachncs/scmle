"""Golden behaviour of the admissibility rules, graphs and records."""

import datetime
import json

import numpy
import pandas

from scmle.assurance.admissibility import asof
from scmle.assurance.admissibility import attestations
from scmle.assurance.admissibility import dag
from scmle.assurance.admissibility import independence
from scmle.assurance.admissibility import plants
from scmle.assurance.admissibility import provenance
from scmle.assurance.admissibility import reconciliation
from scmle.assurance.admissibility import rules
from scmle.assurance.detectors import certificates
from scmle.contracts import qualification

SCOPE = "charter-hash-1"
TODAY = datetime.date(2026, 6, 1)


class World:
    """Small deterministic inputs shared by the tests below."""

    @staticmethod
    def log(seed=0, n=30, entries=60):
        rng = numpy.random.default_rng(seed)
        log = pandas.DataFrame(
            {
                "key": rng.integers(0, n // 2, entries),
                "written_at": rng.integers(0, 20, entries).astype(float),
                "value": rng.integers(0, 1000, entries).astype(float),
            }
        )
        rows = pandas.DataFrame(
            {
                "key": rng.integers(0, n // 2, n),
                "moment": rng.integers(0, 22, n).astype(float),
            }
        )
        rows["stored"] = rng.integers(0, 1000, n).astype(float)
        return rows, log

    @staticmethod
    def attestation(scope=SCOPE, date="2026-01-01", expires="2026-12-31"):
        return provenance.Attestation(
            "A. Owner",
            "data owner",
            "recorded before the moment",
            "ticket DATA-1",
            date,
            scope,
            expires,
        )

    @staticmethod
    def graph():
        edges = [
            ("Z", "T"),
            ("Z", "Y"),
            ("T", "M"),
            ("M", "Y"),
            ("T", "C"),
            ("Y", "C"),
            ("W", "Z"),
        ]
        return dag.Dag.build(edges, "expert", extra_nodes=["V"])

    @staticmethod
    def frame(rows=300, seed=0):
        rng = numpy.random.default_rng(seed)
        w = rng.normal(size=rows)
        z = w + rng.normal(size=rows)
        t = z + rng.normal(size=rows)
        m = t + rng.normal(size=rows)
        y = m + z + rng.normal(size=rows)
        c = t + y + rng.normal(size=rows)
        v = rng.normal(size=rows)
        return pandas.DataFrame(
            {"W": w, "Z": z, "T": t, "M": m, "Y": y, "C": c, "V": v}
        )

    @staticmethod
    def pedigrees():
        lag = provenance.Lead(provenance.Cutoff.LAG, 3600.0)
        stamp = provenance.Lead(provenance.Cutoff.TIMESTAMP, 0.0)
        unknown = provenance.Lead(provenance.Cutoff.UNKNOWN, None)
        return (
            provenance.Pedigree(
                "T",
                provenance.Origin.INSTRUMENT,
                "sensor",
                provenance.Stamp.EVENT_TIME,
                provenance.Overwritten.NEVER,
                ("v1",),
                stamp,
                provenance.Provenance.LOG,
                provenance.Availability.YES,
                reconstruction=provenance.Reconstruction(50, 0, 0.0),
            ),
            provenance.Pedigree(
                "Z",
                provenance.Origin.DERIVED,
                "etl",
                provenance.Stamp.BATCH_TIME,
                provenance.Overwritten.ON_UPDATE,
                (),
                lag,
                provenance.Provenance.ATTESTED,
                provenance.Availability.YES,
                World.attestation(),
            ),
            provenance.Pedigree(
                "M",
                provenance.Origin.MANUAL,
                "clerk",
                provenance.Stamp.UNKNOWN,
                provenance.Overwritten.UNKNOWN,
                (),
                unknown,
                provenance.Provenance.NONE,
                provenance.Availability.UNKNOWN,
            ),
            provenance.Pedigree(
                "C",
                provenance.Origin.SYSTEM_DEFAULT,
                "app",
                provenance.Stamp.EVENT_TIME,
                provenance.Overwritten.NEVER,
                (),
                stamp,
                provenance.Provenance.LOG,
                provenance.Availability.NO,
                reconstruction=provenance.Reconstruction(100, 2, 0.05),
            ),
        )


class TestAsof:
    def test_recall(self, golden):
        rows, log = World.log()
        joined = asof.recall(rows, log, "key", "moment", "written_at", "value")
        golden.check(
            "admissibility_asof",
            {
                "convert": asof.convert(pandas.Series([3.0, 1.5])),
                "convert_dates": asof.convert(
                    pandas.Series(
                        pandas.to_datetime(
                            ["2026-01-01T00:00", "2026-03-01T12:00"]
                        )
                    )
                ),
                "convert_text": golden.outcome(
                    asof.convert, pandas.Series(["a"])
                ),
                "recall": joined,
                "agrees": asof.agrees(rows["stored"], joined["reconstructed"]),
                "classify": asof.classify(rows["stored"], joined),
                "disagree": asof.disagree(
                    rows, log, "key", "moment", "stored", "written_at", "value"
                ),
            },
        )


class TestAttestations:
    def test_apply(self, golden, tmp_path):
        items = [
            attestations.Affidavit("copy", World.attestation(), 3600.0),
            attestations.Affidavit(
                "other", World.attestation(scope="elsewhere"), 0.0
            ),
            attestations.Affidavit(
                "late", World.attestation(expires="2026-02-01"), 1.0
            ),
        ]
        document = {
            "schema_version": 2,
            "attestations": [a.to_dict() for a in items],
        }
        path = tmp_path / "attest.json"
        path.write_text(json.dumps(document), encoding="utf-8")
        legacy = {
            "format_version": 1,
            "attestations": [
                {
                    "column": "copy",
                    "name_or_id": "A",
                    "role": "r",
                    "statement": "s",
                    "evidence": "e",
                    "date": "2026-01-01",
                    "expires": "2026-12-31",
                    "scope": SCOPE,
                    "lead_seconds": 5,
                }
            ],
        }
        old = tmp_path / "old.json"
        old.write_text(json.dumps(legacy), encoding="utf-8")
        duplicate = tmp_path / "dup.json"
        duplicate.write_text(
            json.dumps(
                {
                    "schema_version": 2,
                    "attestations": [items[0].to_dict(), items[0].to_dict()],
                }
            ),
            encoding="utf-8",
        )
        golden.check(
            "admissibility_attestations",
            {
                "field": items[0].field(),
                "to_dict": items[0].to_dict(),
                "from_dict": attestations.Affidavit.from_dict(
                    items[0].to_dict()
                ),
                "forward": attestations.forward(
                    {"attestations": legacy["attestations"]}
                ),
                "backward": attestations.backward(
                    {"attestations": document["attestations"]}
                ),
                "travel_other": attestations.travel(
                    {"attestations": "x"}, lambda *a: a
                ),
                "load": attestations.load(path),
                "load_legacy": attestations.load(old),
                "load_duplicate": golden.outcome(attestations.load, duplicate),
                "load_missing": golden.outcome(
                    attestations.load, tmp_path / "absent.json"
                ),
                "apply": attestations.apply(items, SCOPE, "2026-06-01"),
                "apply_bad_day": golden.outcome(
                    attestations.apply, items, SCOPE, "June"
                ),
                "bad_record": golden.outcome(
                    attestations.Affidavit, "", World.attestation(), 1.0
                ),
            },
        )


class TestDag:
    def test_queries(self, golden):
        graph = World.graph()
        edges = graph.edges
        nodes = graph.nodes
        golden.check(
            "admissibility_dag",
            {
                "graph": graph,
                "status": graph.status,
                "observed": graph.observed,
                "parents": {n: graph.parents(n) for n in nodes},
                "children": {n: graph.children(n) for n in nodes},
                "ancestors": {n: graph.ancestors(n) for n in nodes},
                "descendants": {n: graph.descendants(n) for n in nodes},
                "adjusts": [
                    graph.adjusts("T", "Y", ["Z"]),
                    graph.adjusts("T", "Y", ["M"]),
                    graph.adjusts("T", "Y", []),
                    graph.adjusts("T", "Y", ["Z", "C"]),
                ],
                "candidates": graph.candidates("T", "Y"),
                "deconfound": graph.deconfound("T", "Y"),
                "require": golden.outcome(graph.require, ["T", "nope"]),
                "to_dict": graph.to_dict(),
                "digest": graph.digest(),
                "artifact": graph.artifact(),
                "restore": dag.Dag.restore(graph.artifact()),
                "latent": dag.Dag.build(
                    [("U", "T"), ("U", "Y"), ("T", "Y")], "t", latent=["U"]
                ).deconfound("T", "Y"),
                "cycle": golden.outcome(
                    dag.Dag.build, [("a", "b"), ("b", "a")], "t"
                ),
                "successors": dag.successors(edges),
                "ancestry": dag.ancestry(edges),
                "reach": dag.reach({"W"}, dag.successors(edges)),
                "separated": [
                    dag.separated(nodes, edges, {"T"}, {"Y"}, {"Z", "M"}),
                    dag.separated(nodes, edges, {"T"}, {"Y"}, {"Z"}),
                    dag.separated(nodes, edges, {"W"}, {"T"}, {"Z"}),
                    dag.separated(nodes, edges, {"Z"}, {"M"}, {"T", "C"}),
                ],
            },
        )


class TestIndependence:
    def test_falsify(self, golden):
        frame = World.frame()
        nominal = pandas.DataFrame(
            {
                "a": numpy.tile(["x", "y", "z"], 40),
                "b": numpy.repeat(["p", "q"], 60),
                "c": numpy.tile(["u", "v"], 60),
            }
        )
        graph = World.graph()
        statements, skipped = independence.entail(graph)
        report = independence.falsify(graph, frame, run_seed=3)
        wrong = dag.Dag.build([("T", "Y"), ("W", "Y")], "t", extra_nodes=["Z"])
        golden.check(
            "admissibility_independence",
            {
                "residuals": independence.residuals(
                    frame[["Y"]].to_numpy()[:6], frame[["Z"]].to_numpy()[:6]
                ),
                "correlate": independence.correlate(frame, "T", "Y", ["Z"]),
                "fisher_z": independence.fisher_z(frame, "W", "T", ["Z"]),
                "stratified_chi2": independence.stratified_chi2(
                    nominal, "a", "b", ["c"]
                ),
                "nominal": [
                    independence.nominal(nominal["a"]),
                    independence.nominal(frame["T"]),
                ],
                "test": [
                    independence.test(frame, "W", "Y", ["Z"]),
                    independence.test(nominal, "a", "c", []),
                ],
                "entail": [statements, skipped],
                "falsify": report,
                "falsified": report.falsified,
                "checks": report.checks,
                "describe": independence.describe(report),
                "wrong": independence.describe(
                    independence.falsify(wrong, frame, run_seed=1)
                ),
                "statement": [s.text() for s in statements],
            },
        )


class TestPlants:
    def test_tables(self, golden):
        rng = numpy.random.default_rng(4)
        frame = pandas.DataFrame(
            {
                "a": rng.normal(size=40),
                "b": rng.choice(["x", "y"], 40),
                "y": (rng.normal(size=40) > 0).astype(int),
            }
        )
        numbers = frame.assign(y=rng.normal(size=40))
        out = {
            "names": plants.names(["a", "b", "y"]),
            "copy": plants.copy(frame, 1),
            "table": plants.table(frame, "y", 2, False),
            "table_continuous": plants.table(numbers, "y", 2, True),
        }
        for defect in plants.DEFECTS:
            out[f"plant_{defect}"] = plants.plant(frame["y"], defect, 3, False)
            out[f"plant_{defect}_continuous"] = plants.plant(
                numbers["y"], defect, 3, True
            )
        classes = plants.Classes(frame["y"], numpy.random.default_rng(5))
        out["classes_encode"] = classes.encode(frame["y"])
        golden.check("admissibility_plants", out)


class TestProvenance:
    def test_records(self, golden):
        records = World.pedigrees()
        table = provenance.Dictionary.covering(
            ["T", "Z", "M", "C", "X"], records
        )
        layout = records[1].to_dict()
        golden.check(
            "admissibility_provenance",
            {
                "parse": provenance.parse("2026-02-03", "d"),
                "parse_bad": golden.outcome(provenance.parse, "3 Feb", "d"),
                "lead": [
                    provenance.Lead.unknown(),
                    records[1].lead.given,
                    records[1].lead.to_dict(),
                    provenance.Lead.from_dict({"kind": "lag", "seconds": 2}),
                ],
                "attestation": [
                    World.attestation().effective(TODAY),
                    World.attestation().effective(datetime.date(2027, 1, 1)),
                    provenance.Attestation.from_dict(
                        World.attestation().to_dict()
                    ),
                ],
                "reconstruction": [
                    records[3].reconstruction.rate,
                    records[3].reconstruction.passed,
                    records[3].reconstruction.to_dict(),
                ],
                "tier": {r.name: r.tier(TODAY) for r in records},
                "to_dict": [r.to_dict() for r in records],
                "from_dict": [
                    provenance.Pedigree.from_dict(r.to_dict()) for r in records
                ],
                "promote": provenance.promote(dict(layout)),
                "demote": provenance.demote(dict(layout)),
                "undeclared": provenance.undeclared("X"),
                "forward": provenance.forward({"fields": [dict(layout)]}),
                "backward": provenance.backward({"fields": [dict(layout)]}),
                "table": table,
                "covering_get": table.get("X"),
                "get_missing": golden.outcome(table.get, "nope"),
                "tiers": table.tiers(TODAY),
                "dictionary": table.to_dict(),
                "roundtrip": provenance.Dictionary.from_dict(table.to_dict()),
                "digest": table.digest(),
            },
        )


class TestReconciliation:
    def test_reconcile(self, golden):
        explanation = reconciliation.Explanation(
            reconciliation.Mechanism.FILTER, "test rows dropped", 5.0, "ops"
        )
        items = [
            reconciliation.Item("rows", 100.0, 100.0, "warehouse"),
            reconciliation.Item(
                "revenue", 95.0, 100.0, "ledger", (explanation,)
            ),
            reconciliation.Item("orders", 80.0, 100.0, "ledger"),
            reconciliation.Item(
                "late",
                99.5,
                100.0,
                "ledger",
                (
                    reconciliation.Explanation(
                        reconciliation.Mechanism.LATE_ARRIVAL, "lag", 0.2
                    ),
                ),
            ),
        ]
        result = reconciliation.reconcile(items, tolerance=0.01)
        golden.check(
            "admissibility_reconciliation",
            {
                "gap": [i.gap for i in items],
                "settle": [reconciliation.settle(i) for i in items],
                "settle_tolerant": reconciliation.settle(
                    items[3],
                    0.01,
                    certificates.Authority.GATING,
                    qualification.Subset.EXPLORATION,
                ),
                "reconcile": result,
                "passed": result.passed,
                "checks": result.checks,
                "to_dict": result.to_dict(),
                "verdict": result.results[1].to_dict(),
                "explanation": [
                    explanation.to_dict(),
                    reconciliation.Explanation.from_dict(explanation.to_dict()),
                ],
            },
        )


class TestRules:
    def test_decisions(self, golden):
        records = World.pedigrees()
        graph = World.graph()
        table = provenance.Dictionary.covering(
            ["T", "Z", "M", "C", "V"], records
        )
        out = {}
        for mode in rules.Mode:
            for record in records:
                key = f"{mode.value}_{record.name}"
                out[f"diagnose_{key}"] = rules.diagnose(record, 60.0)
                timing = rules.clock(
                    record,
                    mode,
                    60.0,
                    TODAY,
                    False,
                    certificates.Authority.DESCRIPTIVE,
                )
                out[f"clock_{key}"] = timing
                out[f"forecastable_{key}"] = rules.forecastable(
                    record, mode, 7200.0, TODAY
                )
                out[f"trace_{key}"] = rules.trace(
                    timing, record.name, graph, "T", "Y", mode
                )
                out[f"adjudicate_{key}"] = rules.adjudicate(
                    record,
                    graph,
                    "T",
                    "Y",
                    mode,
                    suspect=True,
                    leakage_gate=certificates.Authority.GATING,
                )
        predictive = rules.build(
            table,
            "predictive",
            today=TODAY,
            suspects={"Z": True},
            leakage_gate={"Z": certificates.Authority.GATING},
        )
        causal = rules.build(
            table,
            "causal",
            rules.Mode.PERMISSIVE,
            today=TODAY,
            graph=graph,
            treatment="T",
            outcome="Y",
        )
        out.update(
            {
                "authority": [
                    rules.authority(certificates.Authority.GATING, "x"),
                    rules.authority({"x": certificates.Authority.GATING}, "x"),
                    rules.authority({"x": certificates.Authority.GATING}, "y"),
                ],
                "build_predictive": predictive,
                "build_causal": causal,
                "names": {
                    a.value: predictive.names(a) for a in rules.Admission
                },
                "to_dict": [predictive.to_dict(), causal.to_dict()],
                "decision": rules.Decision.from_dict(
                    predictive.decisions[0].to_dict()
                ),
                "bad_kind": golden.outcome(rules.build, table, "nonsense"),
            }
        )
        golden.check("admissibility_rules", out)
