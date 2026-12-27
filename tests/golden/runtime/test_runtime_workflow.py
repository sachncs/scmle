"""Golden tests: workflow definition, local executor and scheduler."""

import dataclasses
import json

from scmle.runtime import retry
from scmle.storage import objectstore
from scmle.workflow import definition
import scmle.workflow.executor
import scmle.workflow.schedule

KEYS = {"ml-owner": "owner-signing-key-0001", "second": "second-key-0002"}
HIDDEN = ("token", "owner", "lease")


class Clock:
    """A clock whose sleeps advance it."""

    def __init__(self, now=1_000_000.0):
        self.now = now
        self.sleeps = []

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


class Handlers:
    """Handlers that log calls and return small outputs."""

    def __init__(self, failing=()):
        self.calls = []
        self.failing = set(failing)

    def make(self, name):
        def run(context):
            self.calls.append([name, context.attempt])
            context.spend(1.5)
            if name in self.failing:
                raise retry.TransientError(f"{name} failed")
            return {"step": name, "key": context.key[:8]}

        return run

    def table(self, workflow):
        return {
            step.name: self.make(step.name)
            for step in workflow.steps
            if step.kind is not definition.Kind.APPROVAL
        }


class Flows:
    """Workflows used by the tests."""

    @staticmethod
    def pipeline(schedule=None, name="scmle-pipeline"):
        flow = definition.scaffold(
            name=name,
            approvers=("ml-owner", "second"),
            schedule=schedule,
            cost_budget=100.0,
        )
        steps = tuple(
            dataclasses.replace(
                step,
                retries=retry.Retries(
                    attempts=2,
                    base_delay_seconds=2.0,
                    factor=2.0,
                    max_delay_seconds=60.0,
                ),
                expiry=7200.0,
                timeout=600.0,
            )
            for step in flow.steps
        )
        return definition.Workflow(
            flow.name, flow.version, steps, flow.schedule, budget=flow.budget
        )

    @staticmethod
    def executor(store, flow, handlers, clock, **options):
        made = scmle.workflow.executor.Executor(
            flow,
            store,
            handlers.table(flow),
            approver_keys=KEYS,
            clock=clock,
            sleep=clock.sleep,
            **options,
        )
        made.timer = clock
        return made

    @staticmethod
    def scrub(value):
        """Drops lease tokens and owners, which are random per grant."""
        if isinstance(value, dict):
            return {
                k: Flows.scrub(v)
                for k, v in value.items()
                if not any(word in k for word in HIDDEN)
            }
        if isinstance(value, list):
            return [Flows.scrub(v) for v in value]
        return value

    @staticmethod
    def dump(store, prefix):
        found = {}
        for key in sorted(m.key for m in store.catalog(prefix)):
            if key.endswith("lock"):
                continue
            data, ignored = store.get(key)
            try:
                found[key] = Flows.scrub(json.loads(data))
            except ValueError:
                found[key] = "<binary>"
        return found


class TestDefinition:
    """Workflow definitions."""

    def test_scaffold(self, golden):
        flow = definition.scaffold()
        scheduled = definition.scaffold(
            schedule=definition.Schedule(
                3600.0, 0.0, definition.Backfill.LATEST_ONLY
            ),
            version="2",
            cost_budget=50.0,
        )
        golden.check(
            {
                "dict": flow.encode(),
                "digest": flow.digest(),
                "scheduled": scheduled.encode(),
                "scheduleddigest": scheduled.digest(),
                "order": flow.order(),
                "layers": flow.layers(),
                "ancestors": flow.ancestors("batch_predict"),
                "gated": {s.name: flow.gated(s.name) for s in flow.steps},
                "quota": [flow.quota("train"), flow.quota("none")],
                "step": flow.step("train").encode(),
                "missing": golden.attempt(flow.step, "nope"),
                "kinds": [k.value for k in definition.Kind],
                "backfill": [b.value for b in definition.Backfill],
                "vet": [
                    definition.vet("ok-name_1", "step"),
                    golden.attempt(definition.vet, "bad name", "step"),
                    golden.attempt(definition.vet, "x" * 65, "step"),
                ],
            }
        )

    def test_invalid(self, golden):
        kind = definition.Kind
        step = definition.Step
        cases = {
            "cycle": lambda: definition.Workflow(
                "w",
                "1",
                (step("a", kind.INGEST, ("b",)), step("b", kind.TRAIN, ("a",))),
            ),
            "unknown": lambda: definition.Workflow(
                "w", "1", (step("a", kind.INGEST, ("zzz",)),)
            ),
            "duplicate": lambda: definition.Workflow(
                "w", "1", (step("a", kind.INGEST), step("a", kind.TRAIN))
            ),
            "ungated": lambda: definition.Workflow(
                "w",
                "1",
                (
                    step("a", kind.TRAIN),
                    step(
                        "b",
                        kind.BATCH_PREDICT,
                        ("a",),
                        effect=definition.APPROVED,
                    ),
                ),
            ),
            "approvers": lambda: step("approve", kind.APPROVAL),
            "selfdependency": lambda: step("a", kind.TRAIN, ("a",)),
            "interval": lambda: definition.Schedule(0),
            "concurrency": lambda: definition.Workflow(
                "w", "1", (step("a", kind.TRAIN),), concurrency=0
            ),
            "empty": lambda: definition.Workflow("w", "1", ()),
        }
        golden.check({k: golden.attempt(v) for k, v in cases.items()})


class TestExecutor:
    """The local executor with durable state."""

    def test_approval(self, golden, tmp_path):
        store = objectstore.Disk(tmp_path / "state")
        clock = Clock()
        handlers = Handlers()
        flow = Flows.pipeline()
        executor = Flows.executor(store, flow, handlers, clock)
        record = executor.start("req-1", requested_by="alice")
        selfapproval = golden.attempt(
            executor.decide,
            record["run_id"],
            "approve",
            "alice",
            "approve",
            "k",
        )
        signed = executor.decide(
            record["run_id"], "approve", "ml-owner", "approve", KEYS["ml-owner"]
        )
        forged = dict(signed, signature="00" * 32)
        refused = golden.attempt(executor.ratify, forged)
        executor.ratify(signed)
        done = executor.resume(record["run_id"])
        again = executor.start("req-1", requested_by="alice")
        golden.check(
            {
                "waiting": Flows.scrub(record),
                "selfapproval": selfapproval,
                "signed": signed,
                "refused": refused,
                "done": Flows.scrub(done),
                "again": Flows.scrub(again),
                "calls": handlers.calls,
                "step": Flows.scrub(
                    executor.step(record["run_id"], "batch_predict")
                ),
                "identify": scmle.workflow.executor.identify(flow, "req-1"),
                "distill": scmle.workflow.executor.distill({"b": 1, "a": [2]}),
                "records": Flows.dump(store, "workflows/"),
                "sleeps": clock.sleeps,
            }
        )

    def test_failure(self, golden, tmp_path):
        store = objectstore.Disk(tmp_path / "state")
        clock = Clock()
        handlers = Handlers(failing=("train",))
        flow = Flows.pipeline()
        executor = Flows.executor(store, flow, handlers, clock)
        record = executor.start("req-2", requested_by="alice")
        handlers.failing.clear()
        resumed = executor.resume(record["run_id"])
        golden.check(
            {
                "failed": Flows.scrub(record),
                "resumed": Flows.scrub(resumed),
                "calls": handlers.calls,
                "sleeps": clock.sleeps,
                "nohandler": golden.attempt(
                    scmle.workflow.executor.Executor,
                    definition.scaffold(),
                    store,
                    {},
                ),
                "parse": golden.attempt(
                    scmle.workflow.executor.parse, "k", b"not json"
                ),
            }
        )


class TestScheduler:
    """Scheduled runs and backfill policies."""

    def test_policies(self, golden, tmp_path):
        store = objectstore.Disk(tmp_path / "state")
        out = {}
        for policy in definition.Backfill:
            flow = Flows.pipeline(
                definition.Schedule(3600.0, 0.0, policy),
                name=f"wf-{policy.value.replace('_', '-')}",
            )
            clock = Clock(5 * 3600.0 + 2000.0)
            executor = Flows.executor(store, flow, Handlers(), clock)
            scheduler = scmle.workflow.schedule.Scheduler(flow, store)
            scheduler.save(0.0, {})
            first = scheduler.tick(executor)
            second = scheduler.tick(executor)
            clock.now += 3600.0
            out[policy.value] = {
                "due": scheduler.due(clock.now),
                "first": first.encode(),
                "second": second.encode(),
                "third": scheduler.tick(executor).encode(),
                "load": scheduler.load(),
            }
        out["noschedule"] = golden.attempt(
            scmle.workflow.schedule.Scheduler, Flows.pipeline(), store
        )
        golden.check(out)
