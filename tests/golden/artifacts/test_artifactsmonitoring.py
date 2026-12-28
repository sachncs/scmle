"""Golden outputs of the monitoring layer (`scmle.monitoring`).

`scmle.monitoring.sequential_tests` and `scmle.monitoring.champion` (with
`Understudy.settle`, which runs it) are deferred: see
test_artifactsdeferred.py.
"""

import json

import numpy
import pandas

from scmle.artifacts import bundle
from scmle.assurance.robustness import shift
from scmle.contracts import data
from scmle.contracts import observability
from scmle.contracts import tasks
from scmle.data import reference
from scmle.evaluation import metrics
import scmle.models.registry
from scmle.monitoring import abtest
from scmle.monitoring import alerts
from scmle.monitoring import behaviour
from scmle.monitoring import events
from scmle.monitoring import incidents
from scmle.monitoring import labels
from scmle.monitoring import monitor
from scmle.monitoring import shadow
from scmle.monitoring import slo
import scmle.monitoring.observability
from scmle.preparation import preprocessing

# Keys of records stamped with the wall clock or a fresh identifier.
CLOCK = (
    "timestamp",
    "observed",
    "started",
    "elapsed",
    "latency_ms",
    "duration_ms",
    "request_id",
    "at",
)


class Traffic:
    """Seeded traffic and two small bundles trained on it."""

    plan = data.Blueprint(numeric=("a", "b"), categorical=())

    @staticmethod
    def frame(rows=600, seed=0):
        rng = numpy.random.default_rng(seed)
        frame = pandas.DataFrame(
            {"a": rng.normal(size=rows), "b": rng.normal(size=rows)}
        )
        signal = frame.a + 0.3 * frame.b + rng.normal(0, 0.5, rows)
        frame["y"] = (signal > 0).astype(int)
        return frame

    @staticmethod
    def bundle(name, frame):
        features = frame.drop(columns="y")
        fitted = (
            preprocessing.Candidate(plan=Traffic.plan)
            .instantiate(
                scmle.models.registry.Catalog.stock().get(name),
                tasks.Task.BINARY,
                0,
            )
            .fit(features, frame.y)
        )
        return bundle.Bundle.create(
            fitted,
            Traffic.plan,
            features,
            "y",
            "binary_classification",
            "roc_auc",
            name,
            reference=None,
        )

    @staticmethod
    def pair():
        good = Traffic.bundle("logistic_regression", Traffic.frame())
        weak = Traffic.bundle("decision_tree", Traffic.frame(120, seed=5))
        return good, weak

    @staticmethod
    def arm(model, frame):
        features = frame.drop(columns="y")
        return abtest.Arm(
            predictions=numpy.asarray(model.predict(features)),
            outcomes=frame.y.to_numpy(),
            probabilities=numpy.asarray(model.predict_proba(features)),
            classes=numpy.asarray(model.classes),
        )


class Service:
    """Service-level fixtures."""

    @staticmethod
    def target(samples=2):
        return slo.Slo(
            name="prediction-latency",
            metric="p95_latency_ms",
            kind=observability.Indicator.LATENCY,
            maximum=250.0,
            window=7,
            samples=samples,
            owner="ml-on-call",
            runbook="https://runbooks.example/prediction-latency",
            route="on-call",
        )

    @staticmethod
    def sample(value, timestamp, name="p95_latency_ms"):
        return observability.Sample(
            name=name,
            kind=observability.Indicator.LATENCY,
            value=value,
            unit="ms",
            timestamp=timestamp,
        )

    @staticmethod
    def policy(retention=30, fields=("email",)):
        return observability.Requirements(
            retention=retention,
            signals=(observability.Indicator.LATENCY,),
            fields=fields,
            thresholds={"latency_p95_ms": 250.0},
        )


class TestComparisons:
    def test_abtest(self, golden):
        good, weak = Traffic.pair()
        found = {}
        for name, (control, treatment) in {
            "better": (weak, good),
            "worse": (good, weak),
            "same": (good, good),
        }.items():
            found[name] = abtest.Comparison.compare(
                tasks.Task.BINARY,
                "roc_auc",
                Traffic.arm(control, Traffic.frame(800, seed=10)),
                Traffic.arm(treatment, Traffic.frame(800, seed=11)),
                bootstraps=50,
            )
        found["few"] = abtest.Comparison.compare(
            tasks.Task.BINARY,
            "roc_auc",
            Traffic.arm(weak, Traffic.frame(60, seed=16)),
            Traffic.arm(good, Traffic.frame(60, seed=17)),
        )
        arm = Traffic.arm(good, Traffic.frame(200, seed=3))
        found["tally"] = arm.tally(
            numpy.arange(200),
            metrics.CATALOG.resolve("roc_auc", tasks.Task.BINARY),
            behaviour.Behaviour.of(tasks.Task.BINARY),
        )
        golden.check("monitoringabtest", found)

    def test_shadow(self, golden):
        good, weak = Traffic.pair()
        fresh = Traffic.frame(500, seed=3)
        understudy = shadow.Understudy(good, weak)
        served = understudy.observe(fresh.drop(columns="y"))
        golden.check(
            "monitoringshadow",
            {
                "served": served[:20],
                "agreement": understudy.agreement(),
                "empty": golden.outcome(
                    shadow.Understudy(good, weak).agreement
                ),
            },
        )


class TestWatcher:
    def test_watcher(self, golden):
        frame = Traffic.frame()
        good = Traffic.bundle("logistic_regression", frame)
        features = frame.drop(columns="y")
        scores = pandas.Series(good.predict_proba(features)[:, 1], name="score")
        good.reference = reference.Baseline.build(
            features, Traffic.plan, scores, "score", {"roc_auc": 0.9}
        )
        watcher = monitor.Watcher(good)
        shifted = Traffic.frame(300, seed=9)
        shifted["a"] = shifted.a + 1.5
        drift = watcher.drift(shifted.drop(columns="y"))
        performance = watcher.performance(shifted.drop(columns="y"), shifted.y)
        thresholds = monitor.Thresholds()
        golden.check(
            "monitoringwatcher",
            {
                "infer": watcher.infer(shifted.drop(columns="y").head(5)),
                "drift": drift,
                "share": drift.share,
                "performance": performance,
                "weighted": watcher.performance(
                    shifted.drop(columns="y"),
                    shifted.y,
                    propensity=pandas.Series(numpy.full(300, 0.5)),
                ),
                "grade": watcher.grade({"roc_auc": 0.7}, {"roc_auc": 0.9}),
                "assess": watcher.assess(shifted.drop(columns="y"), shifted.y),
                "unlabelled": watcher.assess(frame.drop(columns="y")),
                "advise": monitor.Recommendation.advise(
                    drift, performance, thresholds
                ),
                "rules": [
                    rule.evaluate(drift, performance, thresholds)
                    for rule in (
                        monitor.Degradation(),
                        monitor.Inputs(),
                        monitor.Outputs(),
                        monitor.Novelty(),
                    )
                ],
                "status": [thresholds.status(v) for v in (0.05, 0.1, 0.2, 0.3)],
                "reweigh": monitor.Watcher.reweigh(
                    pandas.Series([0.5, 0.25, 1.0])
                ),
                "refused": golden.outcome(
                    monitor.Watcher.reweigh, pandas.Series([0.0, 0.5])
                ),
            },
        )


class TestLabels:
    def test_labels(self, golden):
        rng = numpy.random.default_rng(0)
        cases = 2000
        z = rng.standard_normal(cases)
        loss = (rng.random(cases) < numpy.where(z > 0, 0.3, 0.05)).astype(float)
        pi = numpy.where(z > 0, 0.9, 0.15)
        seen = rng.random(cases) < pi
        audit = rng.random(cases) < 0.05
        estimate = labels.Estimate.weigh(
            numpy.where(seen, loss, numpy.nan), seen, pi, None, 0.15
        )
        complete = labels.Estimate.weigh(
            numpy.array([0.0, 1.0, 1.0, 0.0]),
            numpy.ones(4, bool),
            None,
            None,
            0.0,
        )
        audited = labels.Estimate.weigh(
            numpy.where(seen | audit, loss, numpy.nan),
            seen | audit,
            None,
            audit,
            0.05,
        )
        bypass = pandas.DataFrame({"x": rng.normal(size=80)})
        modelled = pandas.DataFrame({"x": rng.normal(size=80)})
        circular = shift.Kernel(seed=0, permutations=49, alpha=0.05).test(
            modelled, bypass
        )
        golden.check(
            "monitoringlabels",
            {
                "matured": [
                    labels.Estimate.matured(3, 5, 2),
                    labels.Estimate.matured(3, 4, 2),
                    golden.outcome(labels.Estimate.matured, 0, 1, -1),
                ],
                "actionable": {m.value: m.actionable for m in labels.Mechanism},
                "classify": [
                    labels.Mechanism.classify(
                        numpy.ones(4, bool), None, None, 0.0
                    ),
                    labels.Mechanism.classify(seen, pi, None, 0.15),
                    labels.Mechanism.classify(seen, None, audit, 0.05),
                    labels.Mechanism.classify(seen, None, None, 0.05),
                ],
                "weigh": [estimate, complete, audited],
                "signed": labels.Estimate.weigh(
                    numpy.where(seen, loss - 0.5, numpy.nan),
                    seen,
                    pi,
                    None,
                    0.15,
                    signed=True,
                ),
                "randomization": [
                    labels.Uniformity.test(rng.random(5000) < 0.05, 0.05),
                    labels.Uniformity.test(rng.random(5000) < 0.08, 0.05),
                    golden.outcome(
                        labels.Uniformity.test, numpy.zeros(5, bool), 1.0
                    ),
                ],
                "circularity": circular,
                "assessment": [
                    labels.Loop(rate=0.0, check=None).verdict,
                    labels.Loop(rate=0.2, check=None).verdict,
                    labels.Loop(rate=0.2, check=circular).verdict,
                ],
                "worst": labels.Mechanism.worst([estimate, complete, audited]),
            },
        )


class TestService:
    def test_slo(self, golden):
        target = Service.target()
        observed = "2026-10-20T12:00:00+00:00"
        healthy = (
            Service.sample(100.0, "2026-10-19T12:00:00+00:00"),
            Service.sample(200.0, "2026-10-20T12:00:00+00:00"),
        )
        breach = (*healthy, Service.sample(400.0, "2026-10-20T11:00:00+00:00"))
        golden.check(
            "monitoringslo",
            {
                "pass": slo.Assessment.evaluate(
                    target, healthy, observed_at=observed
                ),
                "required": slo.Assessment.evaluate(
                    target, healthy, observed_at=observed
                ).required,
                "breach": slo.Assessment.evaluate(
                    target, breach, observed_at=observed
                ),
                "short": slo.Assessment.evaluate(
                    target, healthy[:1], observed_at=observed
                ),
                "stale": slo.Assessment.evaluate(
                    target, healthy, observed_at="2026-12-20T12:00:00+00:00"
                ),
                "future": golden.outcome(
                    slo.Assessment.evaluate,
                    target,
                    healthy,
                    observed_at="2026-10-01T12:00:00+00:00",
                ),
                "partition": target.partition(
                    breach,
                    scmle.monitoring.observability.Evaluation.parse(
                        observed, "observed"
                    ),
                ),
                "require": [
                    slo.Slo.require("x", "f"),
                    golden.outcome(slo.Slo.require, "", "f"),
                    golden.outcome(slo.Slo.require, 3, "f"),
                ],
                "parse": [
                    golden.outcome(
                        scmle.monitoring.observability.Evaluation.parse,
                        "nonsense",
                        "f",
                    ),
                    golden.outcome(
                        scmle.monitoring.observability.Evaluation.parse,
                        "2026-10-20T12:00:00",
                        "f",
                    ),
                ],
                "target": target,
            },
        )

    def test_incidents(self, golden, tmp_path):
        target = Service.target(samples=1)
        breached = slo.Assessment.evaluate(
            target,
            (Service.sample(400.0, "2026-10-20T12:00:00+00:00"),),
            observed_at="2026-10-20T12:00:00+00:00",
        )
        workflow = incidents.Incidents(tmp_path / "incidents.jsonl")
        opened = workflow.open(
            breached,
            opened_at="2026-10-20T12:01:00+00:00",
            run_id="run-42",
            rollback_target="model-previous",
        )
        again = workflow.open(
            breached,
            opened_at="2026-10-20T12:01:00+00:00",
            run_id="run-42",
            rollback_target="model-previous",
        )
        early = golden.outcome(
            workflow.resolve,
            opened.identifier,
            actor="operator",
            resolved_at="2026-10-20T12:03:00+00:00",
            resolution="rolled back",
            evidence_digest="sha256:fix",
        )
        acknowledged = workflow.acknowledge(
            opened.identifier,
            actor="operator",
            acknowledged_at="2026-10-20T12:02:00+00:00",
        )
        resolved = workflow.resolve(
            opened.identifier,
            actor="operator",
            resolved_at="2026-10-20T12:03:00+00:00",
            resolution="rolled back",
            evidence_digest="sha256:fix",
        )
        golden.check(
            "monitoringincidents",
            {
                "opened": opened,
                "idempotent": opened == again,
                "early": early,
                "acknowledged": acknowledged,
                "resolved": resolved,
                "records": workflow.records(),
                "read": workflow.read(),
                "require": workflow.require(opened.identifier),
                "unknown": golden.outcome(workflow.require, "missing"),
                "identify": target.identify("2026-10-20T12:00:00+00:00"),
                "digest": incidents.Incidents.digest({"a": 1, "b": "x"}),
                "fromdict": incidents.Incident.decode(resolved.encode()),
                "proceed": golden.outcome(opened.proceed, resolved),
                "requirefield": [
                    slo.Slo.require("x", "f"),
                    golden.outcome(slo.Slo.require, "", "f"),
                ],
                "phases": [phase.value for phase in incidents.Phase],
            },
        )

    def test_observability(self, golden):
        policy = Service.policy()
        strict = observability.Requirements(
            retention=1,
            signals=(
                observability.Indicator.LATENCY,
                observability.Indicator.ERROR,
            ),
            fields=(),
            thresholds={"latency_p95_ms": 250.0},
        )
        samples = [
            Service.sample(
                300.0, "2026-10-20T10:00:00+00:00", "latency_p95_ms"
            ),
            Service.sample(100.0, "2026-10-10T10:00:00+00:00", "old"),
            Service.sample(100.0, "2026-10-21T10:00:00+00:00", "future"),
        ]
        golden.check(
            "monitoringobservability",
            {
                "pass": scmle.monitoring.observability.Evaluation.evaluate(
                    [
                        Service.sample(
                            100.0, "2026-10-20T10:00:00+00:00", "latency_p95_ms"
                        )
                    ],
                    policy,
                    observed_at="2026-10-20T10:01:00+00:00",
                ),
                "fail": scmle.monitoring.observability.Evaluation.evaluate(
                    samples, strict, observed_at="2026-10-20T10:01:00+00:00"
                ),
                "parse": [
                    golden.outcome(
                        scmle.monitoring.observability.Evaluation.parse,
                        "bad",
                        "f",
                    ),
                    golden.outcome(
                        scmle.monitoring.observability.Evaluation.parse,
                        "2026-10-20T10:00:00",
                        "f",
                    ),
                ],
            },
        )

    def test_alerts(self, golden, tmp_path):
        alert = alerts.Alert.assemble(
            route="on-call",
            severity="high",
            title="model SLO breached",
            details={"run_id": "run-1", "rollback_target": "model-0"},
            evidence={"slo_status": "breached", "observed_maximum": 0.9},
            created_at="2026-10-20T12:00:00+00:00",
        )
        dispatcher = alerts.Dispatcher(
            {"on-call": alerts.Jsonl(tmp_path / "sink.jsonl")},
            tmp_path / "deliveries.jsonl",
        )
        first = dispatcher.dispatch(alert)
        second = dispatcher.dispatch(alert)
        missing = alerts.Alert.assemble(
            route="pager",
            severity="low",
            title="t",
            details={},
            evidence={},
            created_at="2026-10-20T12:00:00+00:00",
        )
        golden.check(
            "monitoringalerts",
            {
                "alert": alert,
                "first": first,
                "second": second,
                "missing": golden.outcome(dispatcher.dispatch, missing),
                "delivered": dispatcher.delivered(),
                "sink": [
                    json.loads(line)
                    for line in (tmp_path / "sink.jsonl")
                    .read_text()
                    .splitlines()
                ],
                "journal": [
                    json.loads(line)
                    for line in (tmp_path / "deliveries.jsonl")
                    .read_text()
                    .splitlines()
                ],
                "insecure": golden.outcome(alerts.Pager, "http://x.example"),
                "jsonl": alerts.Jsonl(tmp_path / "other.jsonl").deliver(alert),
            },
            masked=CLOCK,
        )


class TestEvents:
    def test_events(self, golden, tmp_path):
        frame = Traffic.frame(50)
        good = Traffic.bundle("logistic_regression", frame)
        rows = frame.drop(columns="y").head(4)
        log = events.Journal(
            tmp_path / "p.jsonl",
            policy=Service.policy(fields=("a",)),
            run="run-1",
        )
        served = log.chronicle(good, rows, ["e1", "e2", "e3", "e4"])
        recorded = log.record({"e1": 1, "e2": 0, "e9": 1})
        loaded = log.load()
        log.append("note", {"x": 1})
        golden.check(
            "monitoringevents",
            {
                "served": served,
                "recorded": recorded,
                "loaded": loaded,
                "misaligned": golden.outcome(
                    log.chronicle, good, rows, ["only"]
                ),
                "sidecar": log.sidecar.name,
                "lines": [
                    json.loads(line)
                    for line in (tmp_path / "p.jsonl").read_text().splitlines()
                ],
                "prune": log.prune("2026-10-20T12:00:00+00:00"),
                "purge": log.purge("2099-10-20T12:00:00+00:00"),
                "moment": golden.outcome(
                    events.Journal.moment,
                    '{"timestamp": "2026-10-20T12:00:00Z"}',
                ),
                "fingerprint": events.Journal.fingerprint(rows),
                "unwrap": [
                    events.Journal.unwrap(numpy.int64(3)),
                    events.Journal.unwrap([1, 2]),
                    events.Journal.unwrap({"a": numpy.float64(0.5)}),
                ],
            },
            masked=CLOCK,
        )
