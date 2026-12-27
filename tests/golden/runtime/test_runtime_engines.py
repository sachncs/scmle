"""Golden tests: budget, limits, deadline, engine, plugins, logs, tracing."""

import importlib
import io
import json
import logging
import math
import multiprocessing
import time

import pytest

from scmle.contracts import tasks
from scmle.runtime import budget
from scmle.runtime import deadline
from scmle.runtime import engine
from scmle.runtime import launcher
from scmle.runtime import limits
from scmle.runtime import logs
from scmle.runtime import plugins
from scmle.runtime import resource_observation
from scmle.runtime import scheduler
from scmle.runtime import state
from scmle.runtime import tracing
from scmle.runtime import worker
from tests.golden import extras


class Estimate:
    """A fixed preparation cost model: a base plus a share of the budget."""

    def __call__(self, rows, columns, classes, seconds):
        return 2.0 + 0.1 * seconds + rows * columns * 1e-6


class Engine:
    """A tiny engine the worker can fit, rebuild and call."""

    def __init__(self, scale=1.0):
        self.scale = scale
        self.total = 0.0

    def fit(self, features, target, weights):
        self.total = float(sum(target)) * self.scale

    def predict(self, features):
        return [self.total * value for value in features]

    def __getstate__(self):
        return {"scale": self.scale, "total": self.total}

    def __setstate__(self, stored):
        self.scale = stored["scale"]
        self.total = stored["total"]


class Step:
    """A workflow-like item for the `NAMES` dependency."""

    def __init__(self, name, needs=()):
        self.name = name
        self.needs = tuple(needs)


class Ingest:
    """A stage class for the `CLASSES` dependency."""

    requires = ()
    state = state.Progress.VALIDATING


class Train:
    """Needs `Ingest`."""

    requires = (Ingest,)
    state = state.Progress.TRAINING


class Profile:
    """Needs `Ingest`; runs before training by lifecycle state."""

    requires = (Ingest,)
    state = state.Progress.PROFILING
    recorded = "profilestage"


class TestBudget:
    """Cost models and the post-training reserve."""

    def test_models(self, golden):
        shapes = [(100, 5, 0), (5000, 40, 2), (20000, 12, 7)]
        out = {}
        for rows, columns, classes in shapes:
            key = f"{rows}x{columns}x{classes}"
            seconds = 600.0
            shape = budget.Shape(rows=rows, columns=columns, classes=classes)
            tested = budget.Shape(
                rows=rows // 5, columns=columns, classes=classes
            )
            full = shape.reservation(seconds)
            least = shape.floor(seconds)
            out[key] = {
                "factor": shape.factor(),
                "cheapest": budget.Shape(rows=rows, columns=columns).cheapest(),
                "grow": shape.grow(),
                "boosted": shape.boosted(3),
                "predict": tested.predict(),
                "bootstrap": tested.bootstrap(),
                "bootstrapdraws": tested.bootstrap(300),
                "reservation": full,
                "floor": least,
                "shrinkall": shape.shrink(seconds, 1e9),
                "shrinkhalf": shape.shrink(
                    seconds,
                    (sum(full.values()) + sum(least.values())) / 2,
                ),
                "shrinknone": shape.shrink(seconds, 0.0),
                "refuse": golden.attempt(
                    budget.Reserve(seconds).prepared, seconds
                ),
            }
        golden.check(out)

    def test_reserve(self, golden):
        reserve = budget.Reserve(120.0)
        unprovisioned = golden.attempt(reserve.minimum)
        parts = reserve.provision(2000, 10, 2, Estimate())
        tight = budget.Reserve(5.0)
        tight.provision(2000, 10, 2, Estimate())
        golden.check(
            {
                "unprovisioned": unprovisioned,
                "parts": parts,
                "total": reserve.total,
                "settle": reserve.settle(30.0),
                "minimum": reserve.minimum(),
                "minimummeasured": reserve.minimum(4.0),
                "smallest": reserve.smallest(),
                "smallestmeasured": reserve.smallest(4.0),
                "measured": reserve.measured(),
                "admit": golden.attempt(reserve.admit),
                "tight": golden.attempt(tight.admit),
            }
        )


class TestLimits:
    """The resource governor and the supervised call."""

    def test_governor(self, golden):
        spec = tasks.Resources(budget=100, memory=1000.0, cpu=4, workers=3)
        governor = limits.Governor(spec)
        cooperative = limits.Governor(
            tasks.Resources(budget=50, workers=2, enforcement="cooperative")
        )
        report = governor.report()
        report["time_budget"].pop("elapsed_seconds")
        report["memory"].pop("observed_peak_gb")
        golden.check(
            {
                "workers": [governor.workers, cooperative.workers],
                "threadcap": [governor.threadcap, cooperative.threadcap],
                "hard": [governor.hard, cooperative.hard],
                "explain": [
                    governor.explain("killed"),
                    cooperative.explain("killed"),
                ],
                "span": governor.until("finish") - governor.started,
                "trials": governor.until("trials") - governor.started,
                "phase": golden.attempt(governor.until, "lunch"),
                "skip": governor.skip(first=True),
                "overdueshort": governor.overdue(1.0),
                "overduelong": governor.overdue(1e6) is not None,
                "deadlinepositive": governor.deadline() > 0,
                "exceeds": governor.exceeds(),
                "report": report,
                "phases": limits.PHASES,
            }
        )

    def test_supervisor(self, golden, tmp_path):
        guarded = tmp_path / "script.py"
        guarded.write_text(
            "import os\n\nif __name__ == '__main__':\n    run()\nrun()\n"
        )
        golden.check(
            {
                "run": limits.Supervisor(ceiling=60.0).run(math.sqrt, 16.0),
                "failure": golden.attempt(
                    limits.Supervisor(ceiling=60.0).run, math.sqrt, -1.0
                ),
                "guardedinside": launcher.Launcher.guarded(str(guarded), 4),
                "guardedoutside": launcher.Launcher.guarded(str(guarded), 5),
                "guardedmissing": launcher.Launcher.guarded(
                    str(tmp_path / "none.py"), 1
                ),
                "guard": launcher.Launcher(
                    context=multiprocessing.get_context("fork")
                ).guard(),
                "watermark": limits.Table.watermark() > 0,
            }
        )


class TestDeadline:
    """The served process that answers calls under deadlines."""

    def test_answer(self, golden):
        golden.check(
            {
                "ping": deadline.Host(state="state").answer(deadline.PING),
                "call": deadline.Host(state="abc", targets=(str,)).answer(
                    (0, "upper", {})
                ),
            }
        )

    def test_server(self, golden):
        server = deadline.Server("abc", targets=(str,))
        try:
            ready = server.ready(time.monotonic() + 60)
            upper = server.call(0, "upper", {}, time.monotonic() + 60)
            failure = golden.attempt(
                server.call, 0, "nonexistent", {}, time.monotonic() + 60
            )
        finally:
            server.stop()
        golden.check(
            {"ready": ready, "upper": upper, "failure": failure["error"]}
        )


class TestEngine:
    """Dependency ordering of stages and steps."""

    def test_names(self, golden):
        steps = [Step("c", ["a", "b"]), Step("b", ["a"]), Step("a"), Step("d")]
        cycle = [Step("x", ["y"]), Step("y", ["x"])]
        title = engine.NAMES.title
        golden.check(
            {
                "order": [s.name for s in engine.NAMES.order(steps)],
                "layers": [
                    [s.name for s in layer]
                    for layer in engine.NAMES.layers(steps)
                ],
                "ready": [
                    s.name for s in engine.NAMES.ready([steps[2]], steps)
                ],
                "cycle": golden.attempt(engine.NAMES.order, cycle),
                "missing": golden.attempt(
                    engine.NAMES.vet, [Step("q", ["zz"])]
                ),
                "twice": golden.attempt(
                    engine.NAMES.vet, [Step("q"), Step("q")]
                ),
                "title": [title("plain"), title(Step("s"))],
            }
        )

    def test_classes(self, golden):
        stages = [Train(), Profile(), Ingest()]
        golden.check(
            {
                "order": [
                    engine.CLASSES.recorded(type(s))
                    for s in engine.CLASSES.order(stages)
                ],
                "layers": [
                    [engine.CLASSES.recorded(type(s)) for s in layer]
                    for layer in engine.CLASSES.layers(stages)
                ],
                "missing": golden.attempt(engine.CLASSES.vet, [Train()]),
                "recorded": [
                    engine.CLASSES.recorded(Profile),
                    engine.CLASSES.recorded(Train),
                ],
                "lifecycle": engine.LIFECYCLE,
            }
        )


class TestPlugins:
    """The plugin registry."""

    def test_registry(self, golden):
        registry = plugins.Registry()
        registry.enrol(plugins.Kind.METRICS, "one", 1)
        taken = golden.attempt(registry.enrol, plugins.Kind.METRICS, "one", 2)
        registry.enrol(plugins.Kind.METRICS, "one", 3, replace=True)
        registry.enrol(plugins.Kind.READERS, "csv", "reader")
        found = registry.find(plugins.Kind.METRICS, "one")
        unknown = golden.attempt(registry.find, plugins.Kind.STAGES, "x")
        registry.withdraw(plugins.Kind.METRICS, "one")
        registry.withdraw(plugins.Kind.METRICS, "absent")
        discovery = registry.discover(plugins.Kind.TRANSFORMERS)
        golden.check(
            {
                "taken": taken,
                "found": found,
                "unknown": unknown,
                "metrics": registry.entries(plugins.Kind.METRICS),
                "readers": registry.entries(plugins.Kind.READERS),
                "nouns": {k.value: k.noun for k in plugins.Kind},
                "groups": {k.value: v for k, v in plugins.GROUPS.items()},
                "discoverytype": type(discovery).__name__,
            }
        )


class TestLogs:
    """Log handlers, scopes and degraded paths."""

    def test_handlers(self, golden):
        logger = logging.getLogger("scmle.golden.logs")
        logger.propagate = False
        logger.setLevel(logging.INFO)
        texts = {}
        for structured in (False, True):
            stream = io.StringIO()
            made = logs.Handler(structured, stream)
            logger.addHandler(made)
            try:
                with logs.Stamp.bind(run="r1"):
                    with logs.Stamp.bind(request="q2"):
                        logger.info("hello %s", "world")
                    logger.info("outer")
            finally:
                logger.removeHandler(made)
            lines = stream.getvalue().splitlines()
            if structured:
                lines = [json.loads(line) for line in lines]
                for line in lines:
                    line["time"] = "<time>"
            else:
                lines = [line.split(" ", 2)[2] for line in lines]
            texts["json" if structured else "text"] = lines
        package = logging.getLogger(logs.PACKAGE)
        before = list(package.handlers)
        level = package.level
        try:
            first = logs.Handler.configure("WARNING")
            second = logs.Handler.configure(logging.DEBUG, structured=True)
            installed = [
                h for h in package.handlers if getattr(h, "convention", 0)
            ]
            count = len(installed)
            kinds = type(second.formatter).__name__
        finally:
            for h in list(package.handlers):
                if h not in before:
                    package.removeHandler(h)
            package.setLevel(level)
        with pytest.warns(logs.Degraded) as caught:
            logs.Degraded.warn(logger, "lost %s", "x")
        golden.check(
            {
                "lines": texts,
                "configured": [count, kinds, first is not second],
                "degraded": [str(w.message) for w in caught],
            }
        )


class TestTracing:
    """Optional OpenTelemetry spans."""

    def test_spans(self, golden):
        extras.Extras.need("tracing")
        exporter = importlib.import_module(
            "opentelemetry.sdk.trace.export.in_memory_span_exporter"
        ).InMemorySpanExporter()
        tracer = tracing.Tracing()
        off = tracer.active
        with tracer.span("noop"):
            tracer.annotate("ignored", 1)
        enabled = tracer.enable(exporter, environ={"OTEL_SERVICE_NAME": "g"})
        with tracer.span("outer", {"a": 1}):
            tracer.annotate("b", "two")
            with tracer.span("inner"):
                pass
        failing = golden.attempt(self.fail, tracer)
        carrier = {
            "traceparent": "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01"
        }
        with tracer.span("remote", carrier=carrier):
            pass
        tracer.flush()
        tracer.disable()
        spans = exporter.get_finished_spans()
        golden.check(
            {
                "off": off,
                "enabled": enabled,
                "active": tracer.active,
                "failing": failing,
                "spans": [
                    {
                        "name": s.name,
                        "attributes": dict(s.attributes),
                        "parent": s.parent is not None,
                        "service": s.resource.attributes["service.name"],
                        "status": s.status.status_code.name,
                        "remotetrace": format(s.context.trace_id, "032x")
                        == carrier["traceparent"][3:35],
                    }
                    for s in spans
                ],
            }
        )

    @staticmethod
    def fail(tracer):
        with tracer.span("failing"):
            raise ValueError("inside")


class TestObservation:
    """Host observation for capability gates."""

    def test_observe(self, golden, tmp_path):
        observed = resource_observation.Observation.observe(tmp_path).encode()
        golden.check(
            {
                "keys": sorted(observed),
                "schema": observed["schema_version"],
                "disk": observed["disk_path"],
                "environment": sorted(observed["environment"]),
                "unknown": [
                    observed["environment"]["gpu_available"],
                    observed["environment"]["network_available"],
                ],
                "sources": {
                    name: entry["source"]
                    for name, entry in observed["observations"].items()
                },
                "present": [
                    resource_observation.Observation.present("numpy"),
                    resource_observation.Observation.present("nonexistentpkg"),
                ],
                "inventory": sorted(
                    resource_observation.Observation.inventory()
                ),
                "wrong": golden.attempt(
                    resource_observation.Observation,
                    object(),
                    captured="",
                    disk="",
                    observations={},
                    sources={},
                ),
            }
        )


class TestWorker:
    """The model worker's request handler."""

    def test_handle(self, golden):
        path = f"{Engine.__module__}.Engine"
        server = worker.Worker()
        fitted = server.handle(
            "fit", (path, {"scale": 2.0}, None, [1, 2, 3], None)
        )
        missing = server.handle("call", (path, "s1", None, "predict", [1, 2]))
        called = server.handle("call", (path, "s1", fitted, "predict", [1, 2]))
        cached = server.handle("call", (path, "s1", None, "predict", [3]))
        golden.check(
            {
                "fitted": fitted,
                "missing": missing,
                "called": called,
                "cached": cached,
                "resolve": worker.Worker.resolve("json.dumps").__name__,
                "rebuild": worker.Worker.rebuild(path, fitted).predict([1]),
                "cache": list(server.cache),
            }
        )


class TestSerial:
    """The executor base and its serial backend."""

    def test_errors(self, golden):
        golden.check(
            {
                "serial": golden.attempt(
                    scheduler.Serial().map, int, ["1", "x"]
                ),
            }
        )
