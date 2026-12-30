"""Workflow definition, local executor, and scheduler."""

import dataclasses
import json
import pathlib
import threading

import pytest

from scmle.contracts import errors
from scmle.runners import base
from scmle.runners import local
from scmle.runtime import retry
from scmle.storage import objectstore
from scmle.workflow import definition
from scmle.workflow import handlers
import scmle.workflow.executor
import scmle.workflow.schedule
from tests import support_runners

KEYS = {"ml-owner": "owner-signing-key-0001", "second": "second-key-0002"}


class Clock:
    def __init__(self, now=1_000_000.0):
        self.now = now
        self.sleeps = []

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


@pytest.fixture
def store(tmp_path):
    return objectstore.Disk(tmp_path / "state")


def fast():
    return retry.Retries(
        attempts=3, base_delay_seconds=2.0, factor=2.0, max_delay_seconds=60.0
    )


def pipeline(**changes):
    values = {"approvers": ("ml-owner", "second")}
    values.update(changes)
    flow = definition.Workflow.scaffold(**values)
    steps = tuple(
        dataclasses.replace(
            step,
            retries=fast(),
            expiry=7200.0,
            timeout=600.0,
        )
        for step in flow.steps
    )
    return definition.Workflow(
        name=flow.name,
        version=flow.version,
        steps=steps,
        schedule=flow.schedule,
        budget=flow.budget,
    )


class Recorder:
    """Handlers that log calls and return small outputs."""

    def __init__(self, clock):
        self.clock = clock
        self.calls = []
        self.behaviour = {}
        self.lock = threading.Lock()

    def handler(self, name):
        def run(context):
            with self.lock:
                self.calls.append((name, context.attempt))
            action = self.behaviour.get(name)
            if action is not None:
                return action(context)
            return {"step": name, "key": context.key[:8]}

        return run

    def handlers(self, workflow):
        return {
            s.name: self.handler(s.name)
            for s in workflow.steps
            if s.kind is not definition.Kind.APPROVAL
        }

    def names(self):
        return [name for name, ignored in self.calls]


def executor_for(store, workflow, recorder, clock, timer=None, **options):
    executor = scmle.workflow.executor.Executor(
        workflow,
        store,
        recorder.handlers(workflow),
        approvers=KEYS,
        clock=clock,
        sleep=clock.sleep,
        **options,
    )
    executor.timer = timer or clock
    return executor


def approve(executor, record, who="ml-owner", decision="approve"):
    signed = executor.decide(
        record["run_id"], "approve", who, decision, KEYS[who]
    )
    executor.ratify(signed)
    return signed


# ---- definition -----------------------------------------------------------


def test_the_standard_pipeline_is_valid_and_ordered():
    flow = definition.Workflow.scaffold()
    assert flow.order() == (
        "ingest",
        "train",
        "evaluate",
        "approve",
        "monitor",
        "batch_predict",
    )
    assert flow.layers() == (
        ("ingest",),
        ("train",),
        ("evaluate",),
        ("approve", "monitor"),
        ("batch_predict",),
    )
    assert flow.gated("batch_predict")
    assert flow.digest() == definition.Workflow.scaffold().digest()
    assert flow.digest() != definition.Workflow.scaffold(version="2").digest()


def test_invalid_definitions_are_refused():
    # Enforces docs/ORCHESTRATION.md:14 and docs/ORCHESTRATION.md:17.
    # Enforces website/src/pages/docs/orchestration.astro:25.
    # Enforces website/src/pages/docs/orchestration.astro:26.
    s = definition.Kind
    with pytest.raises(errors.ConfigError, match="cycle"):
        definition.Workflow(
            name="w",
            version="1",
            steps=(
                definition.Step(name="a", kind=s.INGEST, needs=("b",)),
                definition.Step(name="b", kind=s.TRAIN, needs=("a",)),
            ),
        )
    with pytest.raises(errors.ConfigError, match="unknown"):
        definition.Workflow(
            name="w",
            version="1",
            steps=(definition.Step(name="a", kind=s.INGEST, needs=("zzz",)),),
        )
    with pytest.raises(errors.ConfigError, match="unique"):
        definition.Workflow(
            name="w",
            version="1",
            steps=(
                definition.Step(name="a", kind=s.INGEST),
                definition.Step(name="a", kind=s.TRAIN),
            ),
        )
    with pytest.raises(errors.ConfigError, match="approved action"):
        definition.Workflow(
            name="w",
            version="1",
            steps=(
                definition.Step(name="a", kind=s.TRAIN),
                definition.Step(
                    name="b",
                    kind=s.BATCH_PREDICT,
                    needs=("a",),
                    effect=definition.APPROVED,
                ),
            ),
        )
    with pytest.raises(errors.ConfigError, match="approvers"):
        definition.Step(name="approve", kind=s.APPROVAL)
    with pytest.raises(errors.ConfigError):
        definition.Step(name="bad name", kind=s.TRAIN)
    with pytest.raises(errors.ConfigError):
        definition.Step(name="a", kind=s.TRAIN, needs=("a",))
    with pytest.raises(errors.ConfigError):
        definition.Schedule(interval=0)
    with pytest.raises(errors.ConfigError):
        definition.Workflow(
            name="w",
            version="1",
            steps=(definition.Step(name="a", kind=s.TRAIN),),
            concurrency=0,
        )


# ---- executor -------------------------------------------------------------


def test_a_run_waits_for_approval_and_the_approved_step_follows_it(store):
    clock = Clock()
    recorder = Recorder(clock)
    flow = pipeline()
    executor = executor_for(store, flow, recorder, clock)
    record = executor.start("req-1", requester="alice")
    assert record["state"] == "waiting_approval"
    assert record["steps"]["monitor"] == "succeeded"
    assert record["steps"]["batch_predict"] == "pending"
    assert "batch_predict" not in recorder.names()
    approve(executor, record)
    done = executor.resume(record["run_id"])
    assert done["state"] == "succeeded"
    assert recorder.names().count("ingest") == 1
    assert recorder.names()[-1] == "batch_predict"
    saved = executor.step(record["run_id"], "batch_predict")
    assert saved["state"] == "succeeded" and saved["idempotency_key"]


def test_a_repeated_invocation_runs_nothing_and_has_the_same_run_id(store):
    clock = Clock()
    recorder = Recorder(clock)
    executor = executor_for(store, pipeline(), recorder, clock)
    first = executor.start("req-1", "alice")
    approve(executor, first)
    done = executor.resume(first["run_id"])
    calls = list(recorder.calls)
    again = executor.start("req-1", "alice")
    assert again["run_id"] == first["run_id"] == done["run_id"]
    assert again["state"] == "succeeded" and recorder.calls == calls
    other = executor.start("req-2", "alice")
    assert other["run_id"] != first["run_id"]


def test_a_second_executor_cannot_work_on_a_run_in_flight(store):
    clock = Clock()
    recorder = Recorder(clock)
    flow = pipeline()
    second = executor_for(store, flow, Recorder(clock), clock, owner="second")
    seen = []

    def during(context):
        run_id = flow.identify("req-1")
        try:
            second.start("req-1", "alice")
        except scmle.workflow.executor.BusyError as error:
            seen.append(str(error))
        return {"run": run_id}

    recorder.behaviour["train"] = during
    executor_for(store, flow, recorder, clock).start("req-1", "alice")
    assert seen and "held by executor" in seen[0]


def test_max_concurrent_runs_is_enforced(store):
    # Enforces website/src/pages/docs/orchestration.astro:34.
    clock = Clock()
    recorder = Recorder(clock)
    flow = pipeline()
    other = executor_for(store, flow, Recorder(clock), clock, owner="b")
    outcome = []

    def during(context):
        try:
            other.start("req-2", "alice")
        except scmle.workflow.executor.CapacityError as error:
            outcome.append(type(error).__name__)
        return {}

    recorder.behaviour["ingest"] = during
    executor_for(store, flow, recorder, clock).start("req-1", "alice")
    assert outcome == ["CapacityError"]


def test_partial_failure_skips_dependents_and_resume_runs_only_the_rest(store):
    clock = Clock()
    recorder = Recorder(clock)
    flow = pipeline()
    executor = executor_for(store, flow, recorder, clock)

    def broken(context):
        raise errors.DataError("bad metric")

    recorder.behaviour["evaluate"] = broken
    record = executor.start("req-1", "alice")
    assert record["state"] == "failed"
    assert record["steps"] == {
        "ingest": "succeeded",
        "train": "succeeded",
        "evaluate": "failed",
        "approve": "skipped",
        "monitor": "skipped",
        "batch_predict": "skipped",
    }
    failed = executor.step(record["run_id"], "evaluate")
    assert "bad metric" in failed["error"] and len(failed["attempts"]) == 1
    recorder.behaviour.pop("evaluate")
    before = list(recorder.calls)
    healed = executor.resume(record["run_id"])
    assert healed["state"] == "waiting_approval"
    new = recorder.calls[len(before) :]
    assert [n for n, ignored in new] == ["evaluate", "monitor"]


@pytest.mark.parametrize(
    ("kind", "kept"),
    [(errors.DataError, 1011), (errors.InputError, 300), (ValueError, 300)],
)
def test_a_failed_step_keeps_a_framework_error_whole(store, kind, kept):
    # ERR-20: an InputError was a bare ValueError and is cut like one.
    clock = Clock()
    recorder = Recorder(clock)
    executor = executor_for(store, pipeline(), recorder, clock)

    def broken(context):
        raise kind("x" * 1000)

    recorder.behaviour["evaluate"] = broken
    record = executor.start("req-1", "alice")
    failed = executor.step(record["run_id"], "evaluate")
    assert len(failed["error"]) == kept
    assert len(failed["attempts"][0]["failure"]["message"]) == 1000


def test_interrupted_steps_retry_with_backoff_and_the_same_key(store):
    clock = Clock()
    recorder = Recorder(clock)
    keys = []

    def flaky(context):
        keys.append(context.key)
        if context.attempt < 3:
            raise scmle.workflow.executor.PreemptedError("preempted")
        return {"ok": True}

    recorder.behaviour["train"] = flaky
    executor = executor_for(store, pipeline(), recorder, clock)
    record = executor.start("req-1", "alice")
    assert record["steps"]["train"] == "succeeded"
    assert len(set(keys)) == 1 and len(keys) == 3
    assert clock.sleeps == [2.0, 4.0]
    saved = executor.step(record["run_id"], "train")
    assert [a["state"] for a in saved["attempts"]] == [
        "retryable",
        "retryable",
        "succeeded",
    ]


def test_retries_are_bounded(store):
    clock = Clock()
    recorder = Recorder(clock)

    def always(context):
        raise scmle.workflow.executor.PreemptedError("preempted")

    recorder.behaviour["train"] = always
    record = executor_for(store, pipeline(), recorder, clock).start("r", "a")
    assert record["steps"]["train"] == "failed"
    assert recorder.names().count("train") == 3


def test_a_crashed_executor_is_taken_over_after_its_lease(store):
    clock = Clock()
    recorder = Recorder(clock)
    flow = pipeline()
    executor = executor_for(store, flow, recorder, clock, tenure=300.0)

    def dies(context):
        raise support_runners.Killed

    recorder.behaviour["train"] = dies
    with pytest.raises(support_runners.Killed):
        executor.start("req-1", "alice")
    run_id = flow.identify("req-1")
    # A killed process cannot release its lease.
    store.put(
        f"workflows/{flow.name}/runs/{run_id}/lock",
        json.dumps({"owner": "dead", "expires": clock.now + 300}).encode(),
    )
    successor = executor_for(store, flow, recorder, clock, owner="b")
    recorder.behaviour.pop("train")
    with pytest.raises(scmle.workflow.executor.BusyError):
        successor.resume(run_id)
    clock.now += 301
    record = successor.resume(run_id)
    assert record["state"] == "waiting_approval"
    assert recorder.names().count("ingest") == 1
    assert recorder.names().count("train") == 2


def test_an_executor_that_outlives_its_lease_cannot_write_over_the_successor(
    store,
):
    # CON-1: a slow executor whose lease expired kept writing after another
    # took the run over; renew and release never checked the owner, and the
    # take-over was delete-then-create with no fencing token.
    clock = Clock()
    slow, fresh = Recorder(clock), Recorder(clock)
    flow = pipeline()
    first = executor_for(store, flow, slow, clock, tenure=300.0)
    second = executor_for(store, flow, fresh, clock, owner="second")
    run_id = flow.identify("req-1")
    lock = f"workflows/{flow.name}/runs/{run_id}/lock"
    taken = []

    def outlives(context):
        clock.now += 301
        taken.append(second.resume(run_id)["state"])
        taken.append(
            json.loads(store.get(lock)[0]) if store.exists(lock) else None
        )
        return {"by": "first"}

    slow.behaviour["train"] = outlives
    with pytest.raises(scmle.workflow.executor.EvictionError):
        first.start("req-1", "alice")
    assert taken[0] == "waiting_approval"
    assert fresh.names().count("train") == 1
    saved = json.loads(
        store.get(f"workflows/{flow.name}/runs/{run_id}/steps/train.json")[0]
    )
    assert saved["outputs"] != {"by": "first"}
    record = json.loads(
        store.get(f"workflows/{flow.name}/runs/{run_id}/run.json")[0]
    )
    assert record["state"] == "waiting_approval"


def test_a_lease_is_renewed_and_released_only_by_its_holder(store):
    clock = Clock()
    flow = pipeline()
    first = executor_for(store, flow, Recorder(clock), clock)
    second = executor_for(store, flow, Recorder(clock), clock, owner="second")
    run_id = "run-a"
    lock = f"workflows/{flow.name}/runs/{run_id}/lock"
    first.acquire(run_id)
    assert json.loads(store.get(lock)[0])["fence"] == 1
    with pytest.raises(scmle.workflow.executor.BusyError):
        second.acquire(run_id)
    second.fences[run_id] = 1
    with pytest.raises(scmle.workflow.executor.EvictionError):
        second.renew(run_id)
    second.relinquish(run_id)
    assert store.exists(lock)
    clock.now += 301
    second.acquire(run_id)
    assert json.loads(store.get(lock)[0]) == {
        "owner": "second",
        "expires": clock.now + 300.0,
        "fence": 2,
        "token": second.tokens()[run_id],
    }
    with pytest.raises(scmle.workflow.executor.EvictionError):
        first.renew(run_id)
    first.relinquish(run_id)
    assert json.loads(store.get(lock)[0])["owner"] == "second"
    second.relinquish(run_id)
    # Released, not deleted: the fence is kept so the next grant is 3.
    assert json.loads(store.get(lock)[0])["fence"] == 2
    first.acquire(run_id)
    assert first.fences[run_id] == 3


def test_of_two_executors_racing_for_an_expired_lease_one_wins(store):
    clock = Clock()
    flow = pipeline()
    run_id = "run-b"
    lock = f"workflows/{flow.name}/runs/{run_id}/lock"
    store.put(lock, json.dumps({"owner": "dead", "expires": 0.0}).encode())
    racers = [
        executor_for(store, flow, Recorder(clock), clock, owner=f"e{n}")
        for n in range(8)
    ]
    outcomes = []
    start = threading.Barrier(len(racers))

    def race(executor):
        start.wait()
        try:
            executor.acquire(run_id)
            outcomes.append("won")
        except scmle.workflow.executor.BusyError:
            outcomes.append("lost")

    threads = [threading.Thread(target=race, args=(e,)) for e in racers]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert outcomes.count("won") == 1
    assert json.loads(store.get(lock)[0])["fence"] == 1


class Racing(objectstore.Disk):
    """A store that runs a hook once, right after a lease is read."""

    hook = None

    def get(self, key):
        found = super().get(key)
        if key.endswith("/lock") and self.hook is not None:
            hook, self.hook = self.hook, None
            hook()
        return found


def test_a_takeover_between_the_lease_check_and_the_write_is_fenced(
    tmp_path,
):
    # CON-1: `write` checked the lease, then wrote unconditionally; a
    # successor that took over and wrote in between was overwritten.
    store = Racing(tmp_path / "state")
    clock = Clock()
    flow = pipeline()
    first = executor_for(store, flow, Recorder(clock), clock)
    second = executor_for(store, flow, Recorder(clock), clock, owner="second")
    run_id = "run-c"
    key = f"workflows/{flow.name}/runs/{run_id}/steps/train.json"
    first.acquire(run_id)
    first.write(key, {"by": "first", "n": 1})

    def takeover():
        clock.now += 301
        second.acquire(run_id)
        second.write(key, {"by": "second"})

    store.hook = takeover
    with pytest.raises(scmle.workflow.executor.EvictionError):
        first.write(key, {"by": "first", "n": 2})
    assert json.loads(store.get(key)[0])["by"] == "second"


def test_a_stale_fence_never_overwrites_a_later_holders_record(store):
    clock = Clock()
    flow = pipeline()
    first = executor_for(store, flow, Recorder(clock), clock)
    run_id = "run-d"
    key = f"workflows/{flow.name}/runs/{run_id}/steps/train.json"
    first.acquire(run_id)
    store.put(key, json.dumps({"by": "later", "fence": 2}).encode())
    with pytest.raises(scmle.workflow.executor.EvictionError):
        first.write(key, {"by": "first"})
    assert json.loads(store.get(key)[0])["by"] == "later"


def test_a_step_timeout_is_measured_on_the_monotonic_timer(store):
    # CON-20: a wall-clock step forward (NTP) failed a step that had used
    # none of its timeout.
    clock, timer = Clock(), Clock(5.0)
    recorder = Recorder(clock)

    def jumps(context):
        clock.now += 10_000
        context.check()
        return {"done": True}

    recorder.behaviour["ingest"] = jumps
    executor = executor_for(store, pipeline(), recorder, clock, timer=timer)
    record = executor.start("j", "a")
    assert record["steps"]["ingest"] == "succeeded"


def test_a_renewal_never_moves_the_lease_expiry_back(store):
    # CON-20: a wall clock stepped back made a renewal shorten the lease, so
    # another executor could take a run whose holder was still working.
    clock = Clock()
    flow = pipeline()
    holder = executor_for(store, flow, Recorder(clock), clock)
    run_id = "run-e"
    lock = f"workflows/{flow.name}/runs/{run_id}/lock"
    holder.acquire(run_id)
    before = json.loads(store.get(lock)[0])["expires"]
    clock.now -= 1_000
    holder.renew(run_id)
    assert json.loads(store.get(lock)[0])["expires"] >= before


def test_timeouts_budgets_and_the_run_budget(store):
    # Enforces website/src/pages/docs/orchestration.astro:34.
    clock = Clock()
    recorder = Recorder(clock)

    def slow(context):
        clock.now += 10_000
        context.check()

    recorder.behaviour["ingest"] = slow
    record = executor_for(store, pipeline(), recorder, clock).start("t", "a")
    assert record["steps"]["ingest"] == "failed"
    assert record["state"] == "failed"

    clock2, recorder2 = Clock(), None
    recorder2 = Recorder(clock2)

    def spender(amount):
        def run(context):
            context.spend(amount)
            return {"spent": amount}

        return run

    recorder2.behaviour["ingest"] = spender(4.0)
    recorder2.behaviour["train"] = spender(7.0)
    flow = pipeline(budget=10.0)
    record = executor_for(store, flow, recorder2, clock2).start("b", "a")
    assert record["state"] == "budget_stopped"
    assert record["cost"] >= 4.0
    assert recorder2.names() == ["ingest", "train"]
    skipped = executor_for(store, flow, recorder2, clock2).step(
        record["run_id"], "evaluate"
    )
    assert skipped["state"] == "skipped"


def test_a_step_over_its_own_budget_fails(store):
    clock = Clock()
    recorder = Recorder(clock)
    steps = [
        definition.Step(
            name="ingest",
            kind=definition.Kind.INGEST,
            budget=1.0,
            retries=fast(),
        ),
    ]
    flow = definition.Workflow(name="solo", version="1", steps=tuple(steps))
    recorder.behaviour["ingest"] = lambda context: context.spend(2.0)
    record = executor_for(store, flow, recorder, clock).start("x", "a")
    assert record["state"] == "failed"
    saved = executor_for(store, flow, recorder, clock).step(
        record["run_id"], "ingest"
    )
    assert "BudgetError" in saved["error"]


def test_a_resume_keeps_the_cost_of_steps_that_failed(store):
    """STG-12: a resume used to re-read only succeeded steps' cost, so each
    resume restored the budget a failed attempt had spent."""
    clock = Clock()
    recorder = Recorder(clock)
    flow = definition.Workflow(
        name="spend",
        version="1",
        steps=(
            definition.Step(
                name="a", kind=definition.Kind.INGEST, retries=fast()
            ),
        ),
        budget=10.0,
    )
    broken = {"on": True}

    def costly(context):
        context.spend(6.0)
        if broken["on"]:
            raise errors.DataError("bad batch")
        return {}

    recorder.behaviour["a"] = costly
    executor = executor_for(store, flow, recorder, clock)
    record = executor.start("t", "alice")
    assert record["state"] == "failed"
    assert record["cost"] == 6.0
    broken["on"] = False
    again = executor.resume(record["run_id"])
    assert again["cost"] >= 12.0
    assert again["state"] == "budget_stopped"
    saved = executor.step(record["run_id"], "a")
    assert "BudgetError" in saved["error"]


def test_parallel_steps_reserve_their_declared_cost(store):
    """STG-12: steps started together each saw the run's spend as of submit
    time, so together they could pass the run's budget."""
    clock = Clock()
    recorder = Recorder(clock)
    kind = definition.Kind.INGEST
    flow = definition.Workflow(
        name="pair",
        version="1",
        steps=(
            definition.Step(name="a", kind=kind, budget=6.0, retries=fast()),
            definition.Step(name="b", kind=kind, budget=6.0, retries=fast()),
        ),
        budget=10.0,
        parallel=2,
    )
    barrier = threading.Barrier(2, timeout=10)

    def costly(context):
        barrier.wait()
        context.spend(6.0)
        return {}

    recorder.behaviour["a"] = costly
    recorder.behaviour["b"] = costly
    record = executor_for(store, flow, recorder, clock).start("t", "alice")
    assert sorted(record["steps"].values()) == ["failed", "succeeded"]
    assert record["cost"] == 12.0


def test_independent_steps_run_in_parallel_and_a_group_limit_holds(store):
    # Enforces website/src/pages/docs/orchestration.astro:34.
    clock = Clock()
    s = definition.Kind
    flow = definition.Workflow(
        name="par",
        version="1",
        steps=(
            definition.Step(name="a", kind=s.INGEST, retries=fast()),
            definition.Step(name="b", kind=s.INGEST, retries=fast()),
            definition.Step(
                name="c", kind=s.TRAIN, concurrency="gpu", retries=fast()
            ),
            definition.Step(
                name="d", kind=s.TRAIN, concurrency="gpu", retries=fast()
            ),
        ),
        parallel=4,
    )
    barrier = threading.Barrier(2, timeout=10)
    inside = []
    peak = [0]
    guard = threading.Lock()

    def meet(context):
        barrier.wait()
        return {}

    def grouped(context):
        with guard:
            inside.append(1)
            peak[0] = max(peak[0], len(inside))
        threading.Event().wait(0.05)
        with guard:
            inside.pop()
        return {}

    handlers_ = {"a": meet, "b": meet, "c": grouped, "d": grouped}
    record = scmle.workflow.executor.Executor(
        flow, store, handlers_, clock=clock, sleep=clock.sleep
    ).start("p", "a")
    assert record["state"] == "succeeded"
    assert peak[0] == 1


class Crashing(objectstore.Disk):
    """A store whose process dies before a settled run record is written."""

    def __init__(self, root):
        super().__init__(root)
        self.armed = False

    def put(self, key, data, **options):
        settled = json.loads(data).get("state") != "running"
        if self.armed and key.endswith("/run.json") and settled:
            raise SystemExit("killed before run.json")
        return super().put(key, data, **options)


def test_a_crash_before_the_run_record_keeps_every_attempt_spend(tmp_path):
    """STG-12: a re-run step used to overwrite its failed record, so a drive
    that died before writing run.json lost the earlier spend on resume."""
    store = Crashing(tmp_path / "state")
    clock = Clock()
    flow = definition.Workflow(
        name="crash",
        version="1",
        steps=(
            definition.Step(
                name="a",
                kind=definition.Kind.INGEST,
                retries=retry.Retries(attempts=1),
            ),
        ),
        budget=10.0,
    )

    def costly(context):
        context.spend(4.0)
        raise errors.DataError("bad batch")

    def executor():
        return scmle.workflow.executor.Executor(
            flow, store, {"a": costly}, clock=clock, sleep=clock.sleep
        )

    record = executor().start("t", "alice")
    assert record["cost"] == 4.0
    store.armed = True
    with pytest.raises(SystemExit):
        executor().resume(record["run_id"])
    store.armed = False
    saved = executor().step(record["run_id"], "a")
    assert saved["spend"] == [4.0, 4.0]
    assert saved["cost"] == 8.0
    assert executor().tally(record["run_id"]) == 8.0
    final = executor().resume(record["run_id"])
    assert final["cost"] == 12.0
    assert final["state"] == "budget_stopped"


def test_approval_rules_are_enforced(store):
    # Enforces docs/ORCHESTRATION.md:37.
    # Enforces website/src/pages/docs/orchestration.astro:15.
    clock = Clock()
    recorder = Recorder(clock)
    executor = executor_for(store, pipeline(), recorder, clock)
    record = executor.start("req-1", requester="ml-owner")
    good = executor.decide(
        record["run_id"], "approve", "second", "approve", KEYS["second"]
    )
    forged = {**good, "signature": "0" * 64}
    with pytest.raises(
        scmle.workflow.executor.ApprovalError, match="signature"
    ):
        executor.ratify(forged)
    tampered = {**good, "decision": "reject"}
    with pytest.raises(
        scmle.workflow.executor.ApprovalError, match="signature"
    ):
        executor.ratify(tampered)
    own = executor.decide(
        record["run_id"], "approve", "ml-owner", "approve", KEYS["ml-owner"]
    )
    with pytest.raises(
        scmle.workflow.executor.ApprovalError, match="requester"
    ):
        executor.ratify(own)
    stranger = executor.decide(
        record["run_id"], "approve", "mallory", "approve", "any-key-at-all"
    )
    with pytest.raises(
        scmle.workflow.executor.ApprovalError, match="not listed"
    ):
        executor.ratify(stranger)
    wrong_step = {**good, "step": "monitor"}
    with pytest.raises(scmle.workflow.executor.ApprovalError):
        executor.ratify(wrong_step)
    executor.ratify(good)
    with pytest.raises(scmle.workflow.executor.ApprovalError, match="already"):
        executor.ratify(good)
    assert executor.resume(record["run_id"])["state"] == "succeeded"


def test_a_rejection_or_an_expiry_never_reaches_the_approved_step(store):
    # Enforces docs/ORCHESTRATION.md:37.
    # Enforces website/src/pages/docs/orchestration.astro:15.
    clock = Clock()
    recorder = Recorder(clock)
    executor = executor_for(store, pipeline(), recorder, clock)
    record = executor.start("req-1", requester="alice")
    approve(executor, record, "second", "reject")
    done = executor.resume(record["run_id"])
    assert done["state"] == "rejected"
    assert "batch_predict" not in recorder.names()
    late = executor.start("req-2", requester="alice")
    assert late["state"] == "waiting_approval"
    clock.now += 7201
    expired = executor.resume(late["run_id"])
    assert expired["state"] == "expired"
    assert "batch_predict" not in recorder.names()


def test_a_changed_definition_cannot_continue_an_old_run(store):
    clock = Clock()
    recorder = Recorder(clock)
    first = executor_for(store, pipeline(), recorder, clock)
    record = first.start("req-1", "alice")
    changed = pipeline()
    changed = definition.Workflow(
        name=changed.name,
        version="2",
        steps=changed.steps,
        schedule=changed.schedule,
    )
    assert changed.identify("req-1") != record["run_id"]
    other = executor_for(store, changed, recorder, clock)
    with pytest.raises(errors.ConfigError, match="different workflow"):
        other.resume(record["run_id"])


def test_every_non_approval_step_needs_a_handler(store):
    with pytest.raises(errors.ConfigError, match="no handler"):
        scmle.workflow.executor.Executor(
            definition.Workflow.scaffold(), store, {}
        )


# ---- schedule -------------------------------------------------------------


def scheduled(policy, name=None, **options):
    schedule = definition.Schedule(
        interval=3600.0, start=0.0, backfill=policy, **options
    )
    flow = pipeline()
    return definition.Workflow(
        name=name or flow.name,
        version=flow.version,
        steps=flow.steps,
        schedule=schedule,
    )


def test_missed_slots_follow_the_declared_policy(store):
    for policy, expected_runs, expected_missed in (
        (definition.Backfill.RUN_ALL, 5, 0),
        (definition.Backfill.LATEST_ONLY, 1, 4),
        (definition.Backfill.SKIP, 0, 5),
    ):
        flow = scheduled(policy, f"wf-{policy.value}")
        clock = Clock(5 * 3600.0 + 2000.0)
        executor = executor_for(store, flow, Recorder(clock), clock)
        scheduler = scmle.workflow.schedule.Scheduler(flow, store)
        scheduler.save(0.0, {})
        report = scheduler.tick(executor)
        assert len(report.ran) == expected_runs, policy
        assert len(report.missed) == expected_missed, policy
        slots = [slot for slot, ignored in report.ran]
        assert slots == sorted(slots)
    current = scheduled(definition.Backfill.SKIP, "wf-current")
    clock = Clock(5 * 3600.0 + 10.0)
    executor = executor_for(store, current, Recorder(clock), clock)
    scheduler = scmle.workflow.schedule.Scheduler(current, store)
    scheduler.save(0.0, {})
    report = scheduler.tick(executor)
    assert [slot for slot, ignored in report.ran] == [5 * 3600.0]
    assert len(report.missed) == 4


def test_the_first_tick_does_not_backfill_and_a_second_tick_is_quiet(store):
    flow = scheduled(definition.Backfill.RUN_ALL)
    clock = Clock(10 * 3600.0 + 1.0)
    recorder = Recorder(clock)
    executor = executor_for(store, flow, recorder, clock)
    scheduler = scmle.workflow.schedule.Scheduler(flow, store)
    first = scheduler.tick(executor)
    assert [s for s, ignored in first.ran] == [10 * 3600.0]
    calls = list(recorder.calls)
    second = scheduler.tick(executor)
    assert second.ran == () and second.missed == () and recorder.calls == calls
    clock.now += 3600.0
    third = scheduler.tick(executor)
    assert [s for s, ignored in third.ran] == [11 * 3600.0]


def test_a_scheduler_that_lost_its_state_does_not_repeat_finished_slots(store):
    # Enforces docs/ORCHESTRATION.md:41.
    # Enforces website/src/pages/docs/orchestration.astro:31.
    flow = scheduled(definition.Backfill.LATEST_ONLY)
    clock = Clock(3600.0 + 1.0)
    recorder = Recorder(clock)
    executor = executor_for(store, flow, recorder, clock)
    scmle.workflow.schedule.Scheduler(flow, store).tick(executor)
    store.delete(f"workflows/{flow.name}/schedule/state.json")
    calls = list(recorder.calls)
    again = scmle.workflow.schedule.Scheduler(flow, store).tick(executor)
    assert len(again.ran) == 1 and recorder.calls == calls


def test_a_slot_that_cannot_start_is_deferred_and_stays_due(store):
    flow = scheduled(definition.Backfill.LATEST_ONLY)
    clock = Clock(3600.0 + 1.0)
    recorder = Recorder(clock)
    executor = executor_for(store, flow, recorder, clock)
    rival = executor_for(store, flow, Recorder(clock), clock, owner="rival")
    scheduler = scmle.workflow.schedule.Scheduler(flow, store)
    outcome = []

    def during(context):
        outcome.append(scheduler.tick(rival))
        return {}

    recorder.behaviour["ingest"] = during
    scheduler.tick(executor)
    assert outcome[0].deferred == (3600.0,) and outcome[0].ran == ()


def test_a_schedule_is_required():
    with pytest.raises(errors.ConfigError):
        scmle.workflow.schedule.Scheduler(
            pipeline(), objectstore.Disk("/tmp/x-sched")
        )


# ---- runner integration -----------------------------------------------------


def test_a_training_step_runs_through_a_runner_and_resumes_inside_it(tmp_path):
    clock = Clock()
    fake = support_runners.FakeClock()
    durable = objectstore.Disk(tmp_path / "jobs")
    runner = local.Runner(
        durable,
        support_runners.toy_workload(fake),
        identity="serve",
        clock=base.Clock(fake.now, fake.sleep),
        interval=1.0,
        interruptions=lambda attempt, step: attempt == 1 and step == 3,
    )

    def spec_for(context):
        return base.Job(
            identifier="job-" + context.key[:16],
            name="train",
            project={"data": "d", "target": "y"},
            identity="train",
            budget=base.Budget(ceiling=10.0, rate=base.Rate(per_cpu_hour=1.0)),
        )

    recorder = Recorder(clock)
    flow = pipeline()
    handlers_ = recorder.handlers(flow)
    handlers_["train"] = handlers.Delegate(runner=runner, build=spec_for)
    executor = scmle.workflow.executor.Executor(
        flow,
        objectstore.Disk(tmp_path / "state"),
        handlers_,
        approvers=KEYS,
        clock=clock,
        sleep=clock.sleep,
    )
    record = executor.start("req-1", "alice")
    assert record["steps"]["train"] == "succeeded"
    saved = executor.step(record["run_id"], "train")
    assert saved["outputs"]["attempts"] == 2
    assert record["cost"] > 0


def test_a_corrupt_record_names_its_key(store):
    # ERR-17: a corrupt lease, run or step file raised a raw JSONDecodeError.
    clock = Clock()
    flow = pipeline()
    executor = executor_for(store, flow, Recorder(clock), clock)
    key = f"workflows/{flow.name}/runs/run-c/run.json"
    store.put(key, b"{torn")
    with pytest.raises(
        errors.ArtifactError, match=r"run-c/run\.json is corrupt"
    ):
        executor.record("run-c")
    store.put(key, b"[1, 2]")
    with pytest.raises(errors.ArtifactError, match="not a JSON object"):
        executor.record("run-c")
    lock = f"workflows/{flow.name}/runs/run-c/lock"
    store.put(lock, b"{torn")
    with pytest.raises(errors.ArtifactError, match="corrupt"):
        executor.acquire("run-c")


# ---- characterization: the step-record transcript -------------------------


class Transcript(objectstore.Disk):
    """A store that logs every record write under a run, lease excluded.

    The lease (`lock`) is excluded because its heartbeat renewals depend on
    wall-clock timing; every other record write is part of the contract
    that a resumed or taken-over executor reads back.
    """

    def __init__(self, root):
        super().__init__(root)
        self.lines = []

    def put(self, key, data, **options):
        found = super().put(key, data, **options)
        if "/runs/" in key and not key.endswith("/lock"):
            record = json.loads(data)
            self.lines.append(
                [
                    key.split("/runs/", 1)[1].split("/", 1)[1],
                    record.get("state", record.get("decision")),
                    sorted(record),
                ]
            )
        return found


RUN = [
    "cost",
    "fence",
    "requested_by",
    "run_id",
    "started_at",
    "state",
    "trigger_key",
    "workflow",
    "workflow_digest",
    "workflow_version",
]
CLOSED = sorted([*RUN, "ended_at", "steps"])
# STG-12: every step record carries `spend`, the append-only list of what
# each attempt of the run spent, and `cost`, its sum, from the first write.
OPENED = [
    "attempts",
    "cost",
    "fence",
    "idempotency_key",
    "spend",
    "state",
    "step",
]
KEPT = sorted([*OPENED, "outputs"])
FAILED = sorted([*OPENED, "error"])
SKIPPED = ["fence", "reason", "state", "step"]
WAITING = ["fence", "state", "step", "waiting_since"]
DECIDED = ["cost", "fence", "idempotency_key", "outputs", "state", "step"]
DECISION = [
    "approver",
    "at",
    "decision",
    "run_id",
    "signature",
    "step",
    "workflow_digest",
]


def steps(*names):
    """The transcript of steps that start once and succeed."""
    lines = []
    for name in names:
        lines.append([f"steps/{name}.json", "running", OPENED])
        lines.append([f"steps/{name}.json", "succeeded", KEPT])
    return lines


TRANSCRIPTS = {
    # Pins the sequence and the keys of every step, run and approval
    # record of a run that waits for an approval and then succeeds: the
    # format a resumed or taken-over executor reads back (phase 4 step 1).
    "approved": [
        ["run.json", "running", RUN],
        *steps("ingest", "train", "evaluate"),
        ["steps/approve.json", "waiting", WAITING],
        *steps("monitor"),
        ["run.json", "waiting_approval", CLOSED],
        ["approvals/approve.json", "approve", DECISION],
        ["run.json", "running", CLOSED],
        ["steps/approve.json", "succeeded", DECIDED],
        *steps("batch_predict"),
        ["run.json", "succeeded", CLOSED],
    ],
    # A transient failure retried in place, a failure that skips the
    # dependents, and the resume that runs only what had not succeeded.
    "failed": [
        ["run.json", "running", RUN],
        *steps("ingest"),
        ["steps/train.json", "running", OPENED],
        ["steps/train.json", "running", OPENED],
        ["steps/train.json", "succeeded", KEPT],
        ["steps/evaluate.json", "running", OPENED],
        ["steps/evaluate.json", "failed", FAILED],
        ["steps/approve.json", "skipped", SKIPPED],
        ["steps/monitor.json", "skipped", SKIPPED],
        ["steps/batch_predict.json", "skipped", SKIPPED],
        ["run.json", "failed", CLOSED],
        ["run.json", "running", CLOSED],
        *steps("evaluate"),
        ["steps/approve.json", "waiting", WAITING],
        *steps("monitor"),
        ["run.json", "waiting_approval", CLOSED],
    ],
    # Train's spend takes the run over its budget, which fails it, and the
    # pending steps are skipped for the run budget in definition order.
    "budget": [
        ["run.json", "running", RUN],
        *steps("ingest"),
        ["steps/train.json", "running", OPENED],
        ["steps/train.json", "failed", FAILED],
        ["steps/evaluate.json", "skipped", SKIPPED],
        ["steps/monitor.json", "skipped", SKIPPED],
        ["steps/approve.json", "skipped", SKIPPED],
        ["steps/batch_predict.json", "skipped", SKIPPED],
        ["run.json", "budget_stopped", CLOSED],
    ],
}


def transcribe(tmp_path, scenario):
    """Runs one scenario and returns its record transcript."""
    store = Transcript(tmp_path / scenario)
    clock = Clock()
    recorder = Recorder(clock)
    flow = pipeline(budget=10.0) if scenario == "budget" else pipeline()
    executor = executor_for(store, flow, recorder, clock)
    if scenario == "approved":
        record = executor.start("req-1", "alice")
        signed = executor.decide(
            record["run_id"], "approve", "ml-owner", "approve", KEYS["ml-owner"]
        )
        executor.ratify(signed)
        executor.resume(record["run_id"])
    elif scenario == "failed":

        def flaky(context):
            if context.attempt < 2:
                raise scmle.workflow.executor.PreemptedError("preempted")
            return {"ok": True}

        def broken(context):
            raise errors.DataError("bad metric")

        recorder.behaviour["train"] = flaky
        recorder.behaviour["evaluate"] = broken
        record = executor.start("req-1", "alice")
        recorder.behaviour.pop("evaluate")
        executor.resume(record["run_id"])
    else:

        def spender(context):
            context.spend(6.0)
            return {"spent": 6.0}

        recorder.behaviour["ingest"] = spender
        recorder.behaviour["train"] = spender
        executor.start("req-1", "alice")
    return store.lines


@pytest.mark.parametrize("scenario", sorted(TRANSCRIPTS))
def test_the_step_record_transcript_is_unchanged(tmp_path, scenario):
    assert transcribe(tmp_path, scenario) == TRANSCRIPTS[scenario]


# ---- records written before the engine's Machine and Bucket ----------------

RECORDS = (
    pathlib.Path(__file__).parents[1] / "fixtures" / "workflow_records.json"
)


def test_records_written_before_the_engine_load_and_resume(tmp_path):
    # The fixture holds the run and step records the executor wrote before
    # phase 4 moved its run states onto `Machine` and its records behind
    # `Bucket`: one run failed at evaluate after train spent 3.0 and
    # evaluate 0.5, one waits at its approval. Both load and resume.
    stored = json.loads(RECORDS.read_text(encoding="utf-8"))["records"]
    store = objectstore.Disk(tmp_path / "state")
    for key, record in stored.items():
        store.put(key, json.dumps(record, indent=2, sort_keys=True).encode())
    clock = Clock()
    recorder = Recorder(clock)
    flow = pipeline()
    executor = executor_for(store, flow, recorder, clock)
    failed = flow.identify("failed")
    assert (
        executor.start("failed", "alice")
        == stored[f"workflows/{flow.name}/runs/{failed}/run.json"]
    )
    healed = executor.resume(failed)
    assert healed["state"] == "waiting_approval"
    assert recorder.names() == ["evaluate", "monitor"]
    assert healed["cost"] == 3.5
    assert executor.step(failed, "evaluate")["spend"] == [0.5, 0.0]
    waiting = flow.identify("waiting")
    approve(executor, {"run_id": waiting})
    done = executor.resume(waiting)
    assert done["state"] == "succeeded"
    assert recorder.names()[2:] == ["batch_predict"]
