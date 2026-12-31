"""Characterisation of the operations package.

Windowed signals and their classification, cost lines, logs, metrics,
signed webhooks, the response desk, recovery outcomes, the telemetry spool
and the continuous-evaluation helpers are each called on small fixed
inputs (fixed clocks, seeds and trace ids) and compared with `data/*.json`.
"""

import types

import numpy
import pandas
import pytest

from scmle.contracts import observability
from scmle.operations import classify
from scmle.operations import controller
from scmle.operations import cost
from scmle.operations import lifecycle
from scmle.operations import logs
from scmle.operations import metrics
from scmle.operations import notify
from scmle.operations import recovery
from scmle.operations import respond
from scmle.operations import signals
from scmle.operations import spool
from scmle.operations.continuous import policies
from scmle.operations.continuous import promotion
from scmle.operations.continuous import records
from scmle.security import audit
from tests import support_continuous
from tests import support_ops
from tests import support_release
import tests.simulation.world

STAMP = "2026-11-05T10:00:00+00:00"
TRACE = "0123456789abcdef0123456789abcdef"
DIGEST = "sha256:" + "a" * 64


class Window:
    """Signal rows where the named ones breach and the rest are fine."""

    names = [
        ("server_error_rate", signals.Category.INFRASTRUCTURE, 0.05, "max"),
        ("availability", signals.Category.INFRASTRUCTURE, 0.99, "min"),
        ("latency_p95_seconds", signals.Category.INFRASTRUCTURE, 1.0, "max"),
        ("invalid_request_rate", signals.Category.DATA_QUALITY, 0.05, "max"),
        (
            "feature_missing_increase",
            signals.Category.DATA_QUALITY,
            0.05,
            "max",
        ),
        ("unseen_category_rate", signals.Category.DATA_QUALITY, 0.2, "max"),
        ("feature_psi_max", signals.Category.DATA_QUALITY, 0.25, "max"),
        ("windowed_loss", signals.Category.MODEL_PERFORMANCE, 0.15, "max"),
    ]

    def rows(self, **states):
        made = []
        for name, category, threshold, direction in self.names:
            state = states.get(name, "ok")
            status = {
                "ok": signals.Status.OK,
                "breach": signals.Status.BREACHED,
                "unseen": signals.Status.INSUFFICIENT_DATA,
            }[state]
            value = {
                "ok": threshold / 2,
                "breach": threshold * 2,
                "unseen": None,
            }[state]
            made.append(
                signals.Signal(
                    name=name,
                    category=category,
                    status=status,
                    value=value,
                    threshold=threshold,
                    direction=direction,
                    samples=100,
                )
            )
        return made


class Wire:
    """A webhook transport that replays a script of status codes."""

    def __init__(self, script):
        self.script = list(script)
        self.seen = []
        self.waits = []

    def send(self, request):
        self.seen.append(request)
        step = self.script[min(len(self.seen) - 1, len(self.script) - 1)]
        if isinstance(step, Exception):
            raise step
        return step

    def sender(self, kind="pager", attempts=3):
        return notify.Sender(
            kind,
            "https://hooks.example.test/x",
            "shared-secret",
            self.send,
            attempts=attempts,
            sleep=self.waits.append,
            clock=lambda: 1000.0,
        )


class TestSignals:
    """The windowed monitor and its signal rows."""

    def test_monitor(self, golden):
        healthy = support_ops.SupportOps.monitor()
        support_ops.SupportOps.healthy_traffic(healthy)
        healthy.sense(
            support_ops.START, support_ops.SupportOps.frame(300, seed=1)
        )
        healthy.observe(support_ops.START, [0.0] * 90 + [1.0] * 10)
        scarce = support_ops.SupportOps.monitor(minimum=50)
        support_ops.SupportOps.healthy_traffic(scarce, count=10)
        drifted = support_ops.SupportOps.monitor()
        drifted.sense(
            support_ops.START,
            support_ops.SupportOps.frame(400, seed=2, shift=25.0),
        )
        missing = support_ops.SupportOps.monitor()
        missing.sense(
            support_ops.START,
            support_ops.SupportOps.frame(400, seed=3, missing=0.4),
        )
        failing = support_ops.SupportOps.monitor(window=60.0)
        support_ops.SupportOps.healthy_traffic(failing, status=500, count=100)
        start = support_ops.START
        golden.check(
            "operations_signals_monitor",
            {
                "healthy": [r.encode() for r in healthy.evaluate(start + 20)],
                "scarce": [r.encode() for r in scarce.evaluate(start + 5)],
                "drifted": [r.encode() for r in drifted.evaluate(start + 1)],
                "missing": [r.encode() for r in missing.evaluate(start + 1)],
                "failing": [r.encode() for r in failing.evaluate(start + 20)],
                "expired": [r.encode() for r in failing.evaluate(start + 500)],
            },
        )

    def test_functions(self, golden):
        profile = support_ops.SupportOps.profile()
        frames = [
            support_ops.SupportOps.frame(200, seed=5, missing=0.1, unseen=0.1)
        ]
        rows = support_ops.SupportOps.monitor().evaluate(support_ops.START)
        judge = signals.Monitor(
            signals.Window(minimum=30), signals.Thresholds()
        )
        golden.check(
            "operations_signals_functions",
            {
                "judge": [
                    signals.Signal.judge(
                        "x",
                        signals.Category.INFRASTRUCTURE,
                        0.2,
                        0.1,
                        "max",
                        50,
                        30,
                    ),
                    signals.Signal.judge(
                        "y",
                        signals.Category.INFRASTRUCTURE,
                        0.95,
                        0.99,
                        "min",
                        50,
                        30,
                    ),
                    signals.Signal.judge(
                        "z",
                        signals.Category.DATA_QUALITY,
                        None,
                        0.1,
                        "max",
                        5,
                        30,
                        note="few",
                    ),
                ],
                "misses": [
                    signals.Monitor.misses([1, 0, 1], [1, 1, 1]),
                    golden.attempt(signals.Monitor.misses, [1], [1, 2]),
                ],
                "measure": judge.measure(profile, frames[0]),
                "quality": [r.encode() for r in judge.quality(profile, frames)],
                "convert": [
                    row.sample(STAMP, {"model_version": "v1"})
                    for row in rows
                    if row.value is not None
                ],
                "window": golden.attempt(signals.Window, sampling=0.0),
            },
        )


class TestClassify:
    """Fault classification and the notification it produces."""

    def test_classify(self, golden):
        window = Window()
        cases = {
            "none": {},
            "infrastructure": {"server_error_rate": "breach"},
            "outage": {"availability": "breach", "server_error_rate": "breach"},
            "data": {"feature_missing_increase": "breach"},
            "model": {"windowed_loss": "breach"},
            "mixed": {"feature_psi_max": "breach", "windowed_loss": "breach"},
            "all": {
                "server_error_rate": "breach",
                "invalid_request_rate": "breach",
                "windowed_loss": "breach",
            },
            "partial": {"windowed_loss": "unseen"},
            "blind": {name: "unseen" for name, *rest in window.names},
        }
        found = {
            name: classify.Classification.classify(
                window.rows(**states)
            ).encode()
            for name, states in cases.items()
        }
        breach = classify.Classification.classify(
            window.rows(server_error_rate="breach")
        )
        golden.check(
            "operations_classify",
            {
                "verdicts": [v.value for v in classify.Verdict],
                "found": found,
                "notification": breach.notification(
                    "inc-1", "v1", DIGEST, TRACE, STAMP
                ),
                "caveat": classify.Reading.of(
                    classify.Verdict.DATA_QUALITY
                ).caveats({}, ["windowed_loss"]),
            },
        )


class TestCost:
    """Declared-rate cost lines grouped by service and version."""

    def test_report(self, golden):
        rates = cost.Rates(
            vcpu_second=0.000024,
            gib_second=0.0000025,
            per_thousand_requests=0.40,
            per_gb_egress=0.12,
            source="declared",
        )
        usages = [
            cost.Usage.allocate("serve", "v1", 1.0, 2.0, 3600, 100000, 1.5),
            cost.Usage.allocate("serve", "v2", 1.0, 2.0, 1800, 50000, 0.5),
            cost.Usage.allocate("batch", "v1", 4.0, 8.0, 600),
        ]
        golden.check(
            "operations_cost",
            {
                "line": usages[0].cost(rates),
                "report": rates.report(usages),
                "empty": rates.report([]),
                "bad": [
                    golden.attempt(
                        cost.Rates, vcpu_second=-1.0, gib_second=0.0, source="x"
                    ),
                    golden.attempt(
                        cost.Rates, vcpu_second=1.0, gib_second=1.0, source=" "
                    ),
                    golden.attempt(
                        cost.Usage,
                        service="s",
                        version="v",
                        vcpu_seconds=float("nan"),
                        gib_seconds=0.0,
                    ),
                ],
            },
        )


class TestLogs:
    """Structured logs and trace propagation."""

    def test_logs(self, golden, tmp_path):
        lines = []
        journal = logs.Journal(
            "serve", "v1", DIGEST, sink=lines.append, clock=lambda: 1234.56789
        )
        emitted = journal.emit(
            "info", "hello", TRACE, user="u", password="p", api_token="t"
        )
        header = logs.Trace(TRACE).header()
        golden.check(
            "operations_logs",
            {
                "emitted": emitted,
                "lines": lines,
                "header": header[:36] + header[52:],
                "extract": [
                    logs.Trace.parse(header),
                    logs.Trace.parse(None),
                    logs.Trace.parse("00-bad-header"),
                    logs.Trace.parse("00-" + "0" * 32 + "-" + "1" * 16 + "-01"),
                ],
                "propagate": logs.Trace.propagate(header),
                "short": golden.attempt(logs.Trace("short").header),
                "scrub": journal.scrub(
                    {
                        "token": "x",
                        "nested": {"secret_key": "y", "ok": [1, {"auth": 2}]},
                        "url": "https://user:pass@host/x",
                    }
                ),
                "level": golden.attempt(journal.emit, "loud", "x", TRACE),
                "reserved": golden.attempt(
                    journal.emit, "info", "x", TRACE, ts=1
                ),
                "neither": golden.attempt(logs.Journal, "s", "v", "d"),
            },
        )


class TestMetrics:
    """The Prometheus registry and the service instrumentation."""

    def test_registry(self, golden):
        registry = metrics.Registry(buckets=(0.1, 1.0, 10.0))
        registry.increment("requests_total", {"route": "/p"}, text="Requests.")
        registry.increment("requests_total", {"route": "/p"}, 2.0)
        registry.set("ready", 1.0, text="Readiness.")
        for value in [0.05, 0.5, 0.5, 5.0, 50.0]:
            registry.observe("latency_seconds", value, {"route": "/p"})
        histogram = registry.histogram("latency_seconds", {"route": "/p"})
        instrumented = metrics.Registry()
        service = metrics.Instrumentation(instrumented, "v1", DIGEST)
        for status, seconds in [
            (200, 0.01),
            (200, 0.2),
            (500, 1.5),
            (422, 0.1),
        ]:
            service.tally("/predict", status, seconds)
        golden.check(
            "operations_metrics",
            {
                "freeze": metrics.Labels.freeze({"b": "2", "a": "1"}),
                "escape": metrics.Labels.escape('a"b\\c\nd'),
                "stringify": metrics.Labels((("a", "1"),)).render(
                    (("le", "+Inf"),)
                ),
                "spell": [
                    metrics.Sample(v).spell()
                    for v in [
                        1.0,
                        0.5,
                        float("inf"),
                        float("-inf"),
                        float("nan"),
                        3,
                    ]
                ],
                "render": registry.render(),
                "tabulate": registry.tabulate("latency_seconds"),
                "value": registry.value("requests_total", {"route": "/p"}),
                "total": registry.total("requests_total"),
                "quantiles": [histogram.quantile(q) for q in (0.5, 0.95, 1.0)],
                "series": {
                    str(k): v
                    for k, v in registry.series("requests_total").items()
                },
                "requests": instrumented.total(
                    metrics.Instrumentation.REQUESTS
                ),
                "summary": service.summary(),
                "servicerender": instrumented.render(),
                "badname": golden.attempt(registry.increment, "bad name"),
                "badbuckets": golden.attempt(
                    metrics.Registry, buckets=(1.0, 0.5)
                ),
            },
        )


class TestNotify:
    """Signed webhook deliveries and routing by severity."""

    def test_sender(self, golden):
        note = {
            "severity": "critical",
            "summary": "down",
            "incident_id": "inc-1",
        }
        good = Wire([202])
        delivered = good.sender().send(note)
        request = good.seen[0]
        flaky = Wire([503, TimeoutError("slow"), 200])
        retried = flaky.sender().send(note)
        final = Wire([400])
        refused = final.sender().send(note)
        pager = Wire([200]).sender("pager")
        ticket = Wire([200]).sender("ticket")
        golden.check(
            "operations_notify",
            {
                "delivered": delivered.encode(),
                "request": {
                    "url": request.url,
                    "headers": dict(request.headers),
                    "body": request.body,
                },
                "verify": [
                    notify.Signature("shared-secret").verify(
                        request.headers, request.body, 1000.0
                    ),
                    notify.Signature("other").verify(
                        request.headers, request.body, 1000.0
                    ),
                    notify.Signature("shared-secret").verify(
                        request.headers, request.body, 9000.0
                    ),
                    notify.Signature("shared-secret").verify(
                        {}, request.body, 1000.0
                    ),
                ],
                "sign": notify.Signature("k").sign("1000", b"{}"),
                "retried": retried.encode(),
                "retrywaits": flaky.waits,
                "refused": refused.encode(),
                "routed": [
                    d.encode()
                    for d in notify.Notifier(pager, ticket).notify(note)
                ],
                "warning": [
                    d.encode()
                    for d in notify.Notifier(pager, ticket).notify(
                        dict(note, severity="warning")
                    )
                ],
                "missing": [
                    d.encode()
                    for d in notify.Notifier(None, ticket).notify(note)
                ],
                "bad": [
                    golden.attempt(notify.Sender, "sms", "https://x", "k"),
                    golden.attempt(notify.Sender, "pager", "https://x", ""),
                    golden.attempt(notify.Signature, ""),
                ],
            },
        )


class TestRespond:
    """The desk that classifies, notifies, retains and audits."""

    def test_desk(self, golden, tmp_path):
        log = audit.Log.open(tmp_path / "audit.jsonl")
        desk = respond.Desk(
            tmp_path / "ops",
            log,
            notify.Notifier(
                Wire([200]).sender("pager"), Wire([200]).sender("ticket")
            ),
            "v1",
            DIGEST,
            clock=lambda: 2000.0,
        )
        window = Window()
        breach = desk.handle(window.rows(availability="breach"), trace_id=TRACE)
        quiet = desk.handle(window.rows(), trace_id=TRACE)
        golden.check(
            "operations_respond",
            {
                "breach": breach.encode(),
                "quiet": quiet.encode(),
                "retained": desk.retained(),
                "unknown": golden.attempt(
                    desk.act, "inc-x", "op", "acknowledged", "n"
                ),
                "badaction": golden.attempt(
                    desk.act, breach.incident, "op", "ignored", "n"
                ),
                "acted": golden.attempt(
                    desk.act, breach.incident, "op", "acknowledged", "seen"
                ),
                "expired": desk.expire(3000.0),
                "after": desk.retained(),
            },
            masks=("head", "at", "hash", "prev"),
        )


class TestRecovery:
    """Recovery objectives, outcomes and the fault runner."""

    def test_runner(self, golden, monkeypatch):
        monkeypatch.delenv(recovery.TIME_SCALE_ENV, raising=False)
        plain = recovery.Scale.read().stretch(3.0)
        monkeypatch.setenv(recovery.TIME_SCALE_ENV, "2.5")
        stretched = recovery.Scale.read().stretch(3.0)
        monkeypatch.setenv(recovery.TIME_SCALE_ENV, "-1")
        negative = golden.attempt(recovery.Scale.read)
        monkeypatch.delenv(recovery.TIME_SCALE_ENV)

        def good():
            return recovery.Outcome(
                fault="process_kill",
                checks={"restarted": True},
                measurements=[
                    recovery.Measurement(
                        component="service", rto=1.0, lost=0, method="timer"
                    )
                ],
            )

        def bad():
            return recovery.Outcome(
                fault="corrupted_bundle",
                checks={"refused": False},
                measurements=[
                    recovery.Measurement(
                        component="service", rto=None, lost=None, method="x"
                    )
                ],
            )

        ticks = iter(float(i) for i in range(1000))
        runner = recovery.Runner(
            {"process_kill": good, "corrupted_bundle": bad},
            clock=lambda: next(ticks),
        )
        golden.check(
            "operations_recovery",
            {
                "scaled": [plain, stretched],
                "negative": negative,
                "run": runner.run(["process_kill", "corrupted_bundle"]),
                "measurement": recovery.Measurement(
                    component="ledger", rto=2.0, lost=3, method="m"
                ).problems(),
            },
        )


class TestSpool:
    """The telemetry spool that keeps samples while a sink is down."""

    def test_spool(self, golden, tmp_path):
        sample = observability.Sample(
            name="latency_p95_seconds",
            kind=observability.Indicator.LATENCY,
            value=0.35,
            unit="s",
            timestamp=STAMP,
            labels={"model_version": "v1"},
        )
        sent = []
        state = {"up": False}

        def send(batch):
            if not state["up"]:
                raise ConnectionError("down")
            sent.append(len(batch))
            return len(batch)

        box = spool.Spool(tmp_path / "spool.jsonl", send, size=2)
        added = box.add([sample, sample, sample])
        down = box.flush()
        state["up"] = True
        up = box.flush()
        golden.check(
            "operations_spool",
            {
                "added": added,
                "down": down,
                "up": up,
                "sent": sent,
                "pending": box.pending(),
                "lines": box.lines(),
            },
        )


class TestContinuous:
    """Policy decisions, post-promotion checks and dataset records."""

    def spec(self, name="m", better="higher", margin=0.0, primary=True):
        return promotion.Indicator(
            name=name,
            kind="business",
            better=better,
            margin=margin,
            primary=primary,
        )

    def test_promotion(self, golden):
        rng = numpy.random.default_rng(0)
        before = {"a": rng.normal(0, 1, 40).tolist(), "b": [0.0] * 40}
        after = {"a": rng.normal(1, 1, 40).tolist(), "b": [0.0] * 40}
        specs = [self.spec("a"), self.spec("b", primary=False)]
        units = [f"u{i}" for i in range(40)]
        card = promotion.Scorecard(specs=specs, resamples=200)
        single = promotion.Scorecard(specs=(self.spec(),), resamples=100)
        golden.check(
            "operations_continuous_promotion",
            {
                "contrast": promotion.Scorecard(
                    specs=(), resamples=200, seed=1
                ).contrast(numpy.arange(50.0), numpy.arange(50.0) + 10, 0.05),
                "judge": single.judge(
                    self.spec(), numpy.zeros(30), numpy.ones(30), 0.05
                ),
                "scarce": single.judge(
                    self.spec(), numpy.ones(29), numpy.ones(40), 0.05
                ),
                "reassess": card.reassess(before, after),
                "reserve": promotion.Holdback(
                    fraction=0.2, salt="rel-1"
                ).reserve(units),
                "balance": card.balance(
                    {"a": [0.0] * 10}, {"a": [0.0] * 90}, 0.5, 0.001
                ),
                "attribute": card.attribute(
                    "helped", {"flag": False, "p_value": 0.5}
                ),
                "check": card.check(before, after, fraction=0.5),
                "invalid": [
                    golden.attempt(
                        promotion.Scorecard(specs=[]).reassess, {}, {}
                    ),
                    golden.attempt(promotion.Holdback, fraction=1.0, salt="s"),
                ],
            },
        )

    def test_policies(self, golden):
        window = Window()
        cases = {
            "quiet": (window.rows(), False, None, None),
            "alarm": (window.rows(), True, 10.0, 50),
            "breach": (window.rows(windowed_loss="breach"), False, None, None),
            "stale": (window.rows(), False, 400.0, None),
            "cooling": (window.rows(windowed_loss="breach"), True, 1.0, 3),
        }
        policy = policies.Policy(staleness=180.0)
        golden.check(
            "operations_continuous_policies",
            {name: policy.decide(*args) for name, args in cases.items()},
        )

    def test_records(self, golden, tmp_path):
        frame = pandas.DataFrame(
            {"b": [2.5, None], "a": ["x", "y"]}, index=[7, 9]
        )
        history = records.History(tmp_path / "h.jsonl")
        first = history.record("training", 12.34567, model="m")
        second = history.record("review", 13.0)
        golden.check(
            "operations_continuous_records",
            {
                "serialize": records.Dataset(frame=frame).encode(),
                "stamp": records.Dataset(frame=frame).stamp(),
                "history": [first, second],
                "select": history.select("review"),
                "absent": golden.attempt(
                    records.Dataset.load, tmp_path, "0" * 64
                ),
            },
        )


class TestLifecycle:
    """Fresh-data splitting and fingerprints."""

    def test_lifecycle(self, golden, tmp_path):
        frame = pandas.DataFrame(
            {
                "t": pandas.date_range("2026-01-01", periods=20, freq="D"),
                "g": [i % 5 for i in range(20)],
                "x": numpy.arange(20.0),
            }
        )
        path = tmp_path / "file.bin"
        path.write_bytes(b"content")
        cadence = lifecycle.Cadence()
        timed = cadence.bisect(frame, types.SimpleNamespace(time_column="t"))
        grouped = cadence.bisect(
            frame.drop(columns="t"), types.SimpleNamespace(group_column="g")
        )
        plain = cadence.bisect(frame[["x"]], types.SimpleNamespace())
        golden.check(
            "operations_lifecycle",
            {
                "fingerprint": lifecycle.Ledger.fingerprint(frame),
                "timed": [timed[0]["x"], timed[1]["x"]],
                "grouped": [grouped[0]["x"], grouped[1]["x"]],
                "plain": [plain[0]["x"], plain[1]["x"]],
                "checksum": controller.Feed.checksum(path),
            },
        )


@pytest.mark.usefixtures("certified")
class TestEvaluation:
    """Continuous evaluation: a degradation, a review and a retrain."""

    def test_degraded(self, golden, tmp_path):
        loop, evaluation, ignored, called = (
            support_continuous.SupportContinuous.degraded(tmp_path)
        )
        decision = evaluation.review(
            support_continuous.SupportContinuous.loss_signals(0.4)
        )
        target = next(e for e in loop.survey() if e.id == decision.escalation)
        loop.reply(
            target.id, support_continuous.SupportContinuous.reply_to(target)
        )
        trained = evaluation.execute(target.id)
        release, plane, store = (
            support_continuous.SupportContinuous.release_world(
                tmp_path / "release"
            )
        )
        refused = evaluation.replace(
            "c1",
            release,
            plane,
            support_continuous.SupportContinuous.candidate_for(store),
            support_release.KEY,
        )
        golden.check(
            "operations_continuous_evaluation",
            {
                "decision": decision.encode(),
                "found": evaluation.find(),
                "trained": trained,
                "called": called,
                "nominations": evaluation.nominations(),
                "history": evaluation.history.rows(),
                "kinds": [r["kind"] for r in loop.ledger.rows],
                "refused": refused.encode(),
                "calls": plane.calls,
            },
        )


@pytest.mark.usefixtures("certified")
class TestController:
    """The inbox controller over a short simulated stream."""

    def test_ticks(self, golden, tmp_path):
        world = tests.simulation.world.World(
            tmp_path,
            tests.simulation.world.World.make_stream(batches=6, size=20),
        )
        world.deliver(0)
        world.deliver(1, corrupt=True)
        first = world.controller().tick(world.inbox)
        world.deliver(2)
        again = world.controller().tick(world.inbox)
        idle = world.controller().tick(world.inbox)
        machine = world.controller()
        golden.check(
            "operations_controller",
            {
                "first": first.encode(),
                "again": again.encode(),
                "idle": idle.encode(),
                "status": machine.status(),
                "rows": [
                    {"kind": r["kind"], "body": r["body"]}
                    for r in machine.loop.ledger.rows
                ],
            },
        )
