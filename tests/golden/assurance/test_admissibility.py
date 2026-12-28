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
            attestor="A. Owner",
            role="data owner",
            statement="recorded before the moment",
            evidence="ticket DATA-1",
            date=date,
            scope=scope,
            expires=expires,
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
        return dag.Dag.build(edges, "expert", isolated=["V"])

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
        lag = provenance.Lead(kind=provenance.Cutoff.LAG, seconds=3600.0)
        stamp = provenance.Lead(kind=provenance.Cutoff.TIMESTAMP, seconds=0.0)
        unknown = provenance.Lead(kind=provenance.Cutoff.UNKNOWN, seconds=None)
        return (
            provenance.Pedigree(
                name="T",
                origin=provenance.Origin.INSTRUMENT,
                writer="sensor",
                stamp=provenance.Stamp.EVENT_TIME,
                overwritten=provenance.Overwritten.NEVER,
                definitions=("v1",),
                lead=stamp,
                provenance=provenance.Provenance.LOG,
                availability=provenance.Availability.YES,
                reconstruction=provenance.Reconstruction(
                    rows=50, mismatched=0, tolerance=0.0
                ),
            ),
            provenance.Pedigree(
                name="Z",
                origin=provenance.Origin.DERIVED,
                writer="etl",
                stamp=provenance.Stamp.BATCH_TIME,
                overwritten=provenance.Overwritten.ON_UPDATE,
                definitions=(),
                lead=lag,
                provenance=provenance.Provenance.ATTESTED,
                availability=provenance.Availability.YES,
                attestation=World.attestation(),
            ),
            provenance.Pedigree(
                name="M",
                origin=provenance.Origin.MANUAL,
                writer="clerk",
                stamp=provenance.Stamp.UNKNOWN,
                overwritten=provenance.Overwritten.UNKNOWN,
                definitions=(),
                lead=unknown,
                provenance=provenance.Provenance.NONE,
                availability=provenance.Availability.UNKNOWN,
            ),
            provenance.Pedigree(
                name="C",
                origin=provenance.Origin.SYSTEM_DEFAULT,
                writer="app",
                stamp=provenance.Stamp.EVENT_TIME,
                overwritten=provenance.Overwritten.NEVER,
                definitions=(),
                lead=stamp,
                provenance=provenance.Provenance.LOG,
                availability=provenance.Availability.NO,
                reconstruction=provenance.Reconstruction(
                    rows=100, mismatched=2, tolerance=0.05
                ),
            ),
        )


class TestAsof:
    def test_recall(self, golden):
        rows, log = World.log()
        changes = asof.Changelog(
            log=log, key="key", stamp="written_at", value="value"
        )
        joined = changes.recall(rows, "moment")
        golden.check(
            "admissibility_asof",
            {
                "convert": asof.Changelog.seconds(pandas.Series([3.0, 1.5])),
                "convert_dates": asof.Changelog.seconds(
                    pandas.Series(
                        pandas.to_datetime(
                            ["2026-01-01T00:00", "2026-03-01T12:00"]
                        )
                    )
                ),
                "convert_text": golden.outcome(
                    asof.Changelog.seconds, pandas.Series(["a"])
                ),
                "recall": joined,
                "agrees": asof.Status.agrees(
                    rows["stored"], joined["reconstructed"]
                ),
                "classify": asof.Status.classify(rows["stored"], joined),
                "disagree": changes.disagree(rows, "moment", "stored"),
            },
        )


class TestAttestations:
    def test_apply(self, golden, tmp_path):
        items = [
            attestations.Affidavit(
                column="copy", attestation=World.attestation(), seconds=3600.0
            ),
            attestations.Affidavit(
                column="other",
                attestation=World.attestation(scope="elsewhere"),
                seconds=0.0,
            ),
            attestations.Affidavit(
                column="late",
                attestation=World.attestation(expires="2026-02-01"),
                seconds=1.0,
            ),
        ]
        document = {
            "schema_version": 2,
            "attestations": [a.encode() for a in items],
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
                    "attestations": [items[0].encode(), items[0].encode()],
                }
            ),
            encoding="utf-8",
        )
        golden.check(
            "admissibility_attestations",
            {
                "field": items[0].field(),
                "to_dict": items[0].encode(),
                "from_dict": attestations.Affidavit.decode(items[0].encode()),
                "load": attestations.Affidavit.load(path),
                "load_legacy": golden.outcome(attestations.Affidavit.load, old),
                "load_duplicate": golden.outcome(
                    attestations.Affidavit.load, duplicate
                ),
                "load_missing": golden.outcome(
                    attestations.Affidavit.load, tmp_path / "absent.json"
                ),
                "apply": attestations.Applied.apply(items, SCOPE, "2026-06-01"),
                "apply_bad_day": golden.outcome(
                    attestations.Applied.apply, items, SCOPE, "June"
                ),
                "bad_record": golden.outcome(
                    lambda: attestations.Affidavit(
                        column="", attestation=World.attestation(), seconds=1.0
                    )
                ),
            },
        )


class TestDag:
    def test_queries(self, golden):
        graph = World.graph()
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
                "to_dict": graph.encode(),
                "digest": graph.digest(),
                "artifact": graph.artifact(),
                "restore": dag.Dag.restore(graph.artifact()),
                "latent": dag.Dag.build(
                    [("U", "T"), ("U", "Y"), ("T", "Y")], "t", latent=["U"]
                ).deconfound("T", "Y"),
                "cycle": golden.outcome(
                    dag.Dag.build, [("a", "b"), ("b", "a")], "t"
                ),
                "successors": graph.successors(),
                "ancestry": graph.ancestry(),
                "reach": dag.Dag.reach({"W"}, graph.successors()),
                "separated": [
                    graph.separated({"T"}, {"Y"}, {"Z", "M"}),
                    graph.separated({"T"}, {"Y"}, {"Z"}),
                    graph.separated({"W"}, {"T"}, {"Z"}),
                    graph.separated({"Z"}, {"M"}, {"T", "C"}),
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
        statements, skipped = independence.Statement.entail(graph)
        report = independence.Falsification.falsify(graph, frame, seed=3)
        wrong = dag.Dag.build([("T", "Y"), ("W", "Y")], "t", isolated=["Z"])
        golden.check(
            "admissibility_independence",
            {
                "residuals": independence.Independence.residuals(
                    frame[["Y"]].to_numpy()[:6], frame[["Z"]].to_numpy()[:6]
                ),
                "correlate": independence.Independence.correlate(
                    frame, "T", "Y", ["Z"]
                ),
                "fisher_z": independence.Independence.fisher(
                    frame, "W", "T", ["Z"]
                ),
                "stratified_chi2": independence.Independence.stratified(
                    nominal, "a", "b", ["c"]
                ),
                "nominal": [
                    independence.Independence.nominal(nominal["a"]),
                    independence.Independence.nominal(frame["T"]),
                ],
                "test": [
                    independence.Independence.test(frame, "W", "Y", ["Z"]),
                    independence.Independence.test(nominal, "a", "c", []),
                ],
                "entail": [statements, skipped],
                "falsify": report,
                "falsified": report.falsified,
                "checks": report.checks,
                "describe": report.describe(),
                "wrong": independence.Falsification.falsify(
                    wrong, frame, seed=1
                ).describe(),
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
            "names": plants.Plants.names(["a", "b", "y"]),
            "copy": plants.Plants(seed=1).copy(frame),
            "table": plants.Plants(seed=2, continuous=False).table(frame, "y"),
            "table_continuous": plants.Plants(seed=2, continuous=True).table(
                numbers, "y"
            ),
        }
        for defect in plants.DEFECTS:
            out[f"plant_{defect}"] = plants.Plants(
                seed=3, continuous=False
            ).plant(frame["y"], defect)
            out[f"plant_{defect}_continuous"] = plants.Plants(
                seed=3, continuous=True
            ).plant(numbers["y"], defect)
        classes = plants.Classes(frame["y"], numpy.random.default_rng(5))
        out["classes_encode"] = classes.encode(frame["y"])
        golden.check("admissibility_plants", out)


class TestProvenance:
    def test_records(self, golden):
        records = World.pedigrees()
        table = provenance.Dictionary.covering(
            ["T", "Z", "M", "C", "X"], records
        )
        golden.check(
            "admissibility_provenance",
            {
                "parse": provenance.Attestation.parse("2026-02-03", "d"),
                "parse_bad": golden.outcome(
                    provenance.Attestation.parse, "3 Feb", "d"
                ),
                "lead": [
                    provenance.Lead.unknown(),
                    records[1].lead.given,
                    records[1].lead.encode(),
                    provenance.Lead.decode({"kind": "lag", "seconds": 2}),
                ],
                "attestation": [
                    World.attestation().effective(TODAY),
                    World.attestation().effective(datetime.date(2027, 1, 1)),
                    provenance.Attestation.decode(World.attestation().encode()),
                ],
                "reconstruction": [
                    records[3].reconstruction.rate,
                    records[3].reconstruction.passed,
                    records[3].reconstruction.encode(),
                ],
                "tier": {r.name: r.tier(TODAY) for r in records},
                "to_dict": [r.encode() for r in records],
                "from_dict": [
                    provenance.Pedigree.decode(r.encode()) for r in records
                ],
                "undeclared": provenance.Pedigree.undeclared("X"),
                "table": table,
                "covering_get": table.get("X"),
                "get_missing": golden.outcome(table.get, "nope"),
                "tiers": table.tiers(TODAY),
                "dictionary": table.encode(),
                "roundtrip": provenance.Dictionary.decode(table.encode()),
                "digest": table.digest(),
            },
        )


class TestReconciliation:
    def test_reconcile(self, golden):
        explanation = reconciliation.Explanation(
            mechanism=reconciliation.Mechanism.FILTER,
            detail="test rows dropped",
            amount=5.0,
            attestor="ops",
        )
        items = [
            reconciliation.Item(
                name="rows", extract=100.0, source=100.0, origin="warehouse"
            ),
            reconciliation.Item(
                name="revenue",
                extract=95.0,
                source=100.0,
                origin="ledger",
                explanations=(explanation,),
            ),
            reconciliation.Item(
                name="orders", extract=80.0, source=100.0, origin="ledger"
            ),
            reconciliation.Item(
                name="late",
                extract=99.5,
                source=100.0,
                origin="ledger",
                explanations=(
                    reconciliation.Explanation(
                        mechanism=reconciliation.Mechanism.LATE_ARRIVAL,
                        detail="lag",
                        amount=0.2,
                    ),
                ),
            ),
        ]
        result = reconciliation.Reconciliation.reconcile(items, 0.01)
        golden.check(
            "admissibility_reconciliation",
            {
                "gap": [i.gap for i in items],
                "settle": [i.settle() for i in items],
                "settle_tolerant": items[3].settle(
                    0.01,
                    certificates.Authority.GATING,
                    qualification.Subset.EXPLORATION,
                ),
                "reconcile": result,
                "passed": result.passed,
                "checks": result.checks,
                "to_dict": result.encode(),
                "verdict": result.results[1].encode(),
                "explanation": [
                    explanation.encode(),
                    reconciliation.Explanation.decode(explanation.encode()),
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
                out[f"diagnose_{key}"] = rules.Rule(lag=60.0).diagnose(record)
                timing = rules.Rule(
                    mode=mode, lag=60.0, today=TODAY
                ).forecastable(
                    record, False, certificates.Authority.DESCRIPTIVE
                )
                out[f"clock_{key}"] = timing
                out[f"forecastable_{key}"] = rules.Rule(
                    mode=mode, lag=7200.0, today=TODAY
                ).forecastable(record)
                out[f"trace_{key}"] = rules.Rule(mode=mode).trace(
                    timing, record.name, graph, "T", "Y"
                )
                out[f"adjudicate_{key}"] = rules.Rule(mode=mode).adjudicate(
                    record,
                    graph,
                    "T",
                    "Y",
                    suspect=True,
                    gate=certificates.Authority.GATING,
                )
        predictive = rules.Admissibility.build(
            table,
            "predictive",
            rules.Rule(today=TODAY),
            suspects={"Z": True},
            gates={"Z": certificates.Authority.GATING},
        )
        causal = rules.Admissibility.build(
            table,
            "causal",
            rules.Rule(mode=rules.Mode.PERMISSIVE, today=TODAY),
            graph=graph,
            treatment="T",
            outcome="Y",
        )
        out.update(
            {
                "authority": [
                    certificates.Authority.GATING,
                    {"x": certificates.Authority.GATING}.get(
                        "x", certificates.Authority.DESCRIPTIVE
                    ),
                    {"x": certificates.Authority.GATING}.get(
                        "y", certificates.Authority.DESCRIPTIVE
                    ),
                ],
                "build_predictive": predictive,
                "build_causal": causal,
                "names": {
                    a.value: predictive.names(a) for a in rules.Admission
                },
                "to_dict": [predictive.encode(), causal.encode()],
                "decision": rules.Decision.decode(
                    predictive.decisions[0].encode()
                ),
                "bad_kind": golden.outcome(
                    rules.Admissibility.build, table, "nonsense", rules.Rule()
                ),
            }
        )
        golden.check("admissibility_rules", out)
