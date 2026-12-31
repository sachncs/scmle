"""Golden tests: job specs, runners, checkpoints, roles and the entrypoint."""

import json

from scmle.runners import base
from scmle.runners import checkpoint
from scmle.runners import entrypoint
from scmle.runners import local
from scmle.runners import project
from scmle.runners import roles
from scmle.runners import spawn
from scmle.runners.base import job
from scmle.runners.base import runner
from scmle.runtime import retry
from scmle.storage import objectstore
from tests import support_runners


class Specs:
    """Job specs used by the tests."""

    @staticmethod
    def make(**fields):
        values = {
            "identifier": "run-1",
            "name": "train",
            "project": {"b": 1, "a": 2},
            "identity": "trainer",
            "retries": retry.Retries(
                attempts=3, base_delay_seconds=2.0, factor=2.0
            ),
        }
        values.update(fields)
        return job.Job(**values)

    @staticmethod
    def manifest(store, run_id):
        data, ignored = store.get(f"runs/{run_id}/manifest.json")
        return json.loads(data)


class Scripted(runner.Runner):
    """Plays back statuses; each poll takes the next one."""

    kind = "scripted"

    def __init__(self, store, statuses, result=True):
        self.fake = support_runners.FakeClock()
        super().__init__(
            store,
            identity="server",
            clock=job.Clock(self.fake.now, self.fake.sleep),
            interval=1.0,
        )
        self.statuses = list(statuses)
        self.submitted = []
        self.cancelled = []
        self.result = result

    def submit(self, spec, attempt):
        self.submitted.append(attempt)
        if self.result:
            self.store.put(self.key(spec.identifier, "result"), b"{}")
        return job.Ticket(identifier=f"job-{attempt}", attempt=attempt)

    def poll(self, handle):
        if len(self.statuses) > 1:
            return self.statuses.pop(0)
        return self.statuses[0]

    def cancel(self, handle, reason):
        self.cancelled.append([handle.identifier, reason])


class TestJob:
    """The job spec and its parts."""

    def test_spec(self, golden):
        made = Specs.make(
            budget=job.Budget(ceiling=5.0, rate=job.Rate(per_cpu_hour=1.0)),
            environment={"MODE": "fast"},
        )
        stored = made.encode()
        rate = job.Rate(per_cpu_hour=2.0, per_gb_hour=1.0, per_gpu_hour=10.0)
        resources = job.Resources(cpu=2, memory_mb=2048, gpu=1, gpu_reason="x")
        meter = job.Meter(
            Specs.make(
                budget=job.Budget(
                    ceiling=2.0, rate=job.Rate(per_cpu_hour=3600.0)
                ),
                timeout=10,
            ),
            spent=1.0,
        )
        golden.check(
            {
                "stored": stored,
                "read": job.Job.read(stored).encode(),
                "digest": made.digest(),
                "fingerprint": made.fingerprint,
                "resources": job.Resources(),
                "cost": [rate.cost(resources, 3600), rate.cost(resources, -5)],
                "meter": [
                    meter.estimate(0.5),
                    meter.exceeded(1.0),
                    meter.exceeded(1.01),
                    meter.verdict(1.01),
                    meter.close(0.5),
                    meter.spent,
                ],
                "outcomes": {
                    state.value: job.Status(state=state).outcome()
                    for state in job.State
                },
                "retryable": job.Status(
                    state=job.State.FAILED, retryable=True
                ).outcome(),
                "terminal": job.TERMINAL,
                "final": job.FINAL,
                "exits": {e.name: e.value for e in base.Exit},
                "invalid": {
                    "cpu": golden.attempt(job.Resources, cpu=0),
                    "gpu": golden.attempt(job.Resources, gpu=1, gpu_reason=" "),
                    "budget": golden.attempt(
                        job.Budget, ceiling=0, rate=job.Rate()
                    ),
                    "id": golden.attempt(Specs.make, identifier="a b"),
                    "long": golden.attempt(Specs.make, identifier="a" * 65),
                    "timeout": golden.attempt(Specs.make, timeout=0),
                    "secret": golden.attempt(
                        Specs.make, environment={"MY_TOKEN": "x"}
                    ),
                    "pem": golden.attempt(
                        Specs.make, environment={"PEM": "-----BEGIN RSA"}
                    ),
                },
            }
        )


class TestRunner:
    """The runner template, driven by scripted statuses."""

    def test_outcomes(self, golden, tmp_path):
        state = job.State
        status = job.Status
        scripts = {
            "success": (
                [status(state=state.RUNNING), status(state=state.SUCCEEDED)],
                True,
                {},
            ),
            "noresult": ([status(state=state.SUCCEEDED)], False, {}),
            "interrupted": (
                [status(state=state.INTERRUPTED, reason="preempted")],
                True,
                {},
            ),
            "timeout": (
                [status(state=state.RUNNING)] * 3
                + [status(state=state.CANCELLED, reason="stopped")],
                True,
                {"timeout": 1.5},
            ),
            "budget": (
                [status(state=state.RUNNING)] * 3
                + [status(state=state.CANCELLED)],
                True,
                {
                    "budget": job.Budget(
                        ceiling=1.0, rate=job.Rate(per_cpu_hour=3600.0)
                    )
                },
            ),
            "failed": ([status(state=state.FAILED, reason="bad")], True, {}),
        }
        out = {}
        for name, (statuses, result, fields) in scripts.items():
            store = objectstore.Disk(tmp_path / name)
            made = Scripted(store, statuses, result)
            spec = Specs.make(identifier=f"run-{name}", **fields)
            manifest = made.run(spec)
            out[name] = {
                "manifest": manifest.encode(),
                "stored": Specs.manifest(store, spec.identifier),
                "submitted": made.submitted,
                "cancelled": made.cancelled,
                "sleeps": made.fake.sleeps,
            }
        store = objectstore.Disk(tmp_path / "success")
        again = Scripted(store, [status(state=state.FAILED)])
        out["again"] = [
            again.run(Specs.make(identifier="run-success")).state,
            again.submitted,
        ]
        out["conflict"] = golden.attempt(
            again.register, Specs.make(identifier="run-success", name="x")
        )
        out["identity"] = golden.attempt(
            again.register, Specs.make(identity="server")
        )
        out["confirm"] = again.confirm(job.Ticket(identifier="j", attempt=1))
        out["keys"] = [
            again.key("r", "manifest"),
            again.key("r", "spec"),
            again.key("r", "result"),
        ]
        out["load"] = again.load("run-success").state
        golden.check(out)


class TestLocal:
    """The inline runner, the process runner and the container command."""

    def test_inline(self, golden, tmp_path):
        fake = support_runners.FakeClock()
        log = []
        store = objectstore.Disk(tmp_path / "jobs")
        made = local.Runner(
            store,
            support_runners.SupportRunners.toy_workload(fake, log=log),
            identity="serve",
            clock=base.Clock(fake.now, fake.sleep),
            interval=1.0,
            interruptions=lambda attempt, step: attempt == 1 and step == 3,
        )
        manifest = made.run(
            Specs.make(
                budget=job.Budget(ceiling=10.0, rate=job.Rate(per_cpu_hour=1.0))
            )
        )
        result, ignored = store.get("runs/run-1/result.json")
        keys = sorted(m.key for m in store.catalog("runs/"))
        golden.check(
            {
                "manifest": manifest.encode(),
                "result": json.loads(result),
                "log": log,
                "keys": keys,
                "sleeps": fake.sleeps,
                "anchor": spawn.Process.anchor(
                    {
                        "SCMLE_RUN_ID": "r",
                        "OTHER": "x",
                        "SCMLE_STORE_URI": "file:///x",
                    }
                ),
            }
        )

    def test_commands(self, golden, tmp_path):
        store = objectstore.Disk(tmp_path / "store")
        golden.place(tmp_path / "store", "<store>")
        process = spawn.Process(store, identity="serve")
        container = spawn.Container(
            store, identity="serve", image="scmle:test", user="1:1"
        )
        spec = Specs.make(resources=job.Resources(cpu=2, memory_mb=1024))
        command = process.command(spec, 2)
        golden.check(
            {
                "environment": process.environment(spec, 2),
                "command": [
                    command[0] == __import__("sys").executable,
                    *command[1:],
                ],
                "label": process.label(spec, 2),
                "uri": process.uri(),
                "containerenvironment": container.environment(spec, 1),
                "containercommand": container.command(spec, 1),
                "containeruri": container.uri(),
                "noimage": golden.attempt(
                    spawn.Container, store, identity="s", image=" "
                ),
                "badworkload": golden.attempt(
                    spawn.Process, store, identity="s", workload="nocolon"
                ),
                "badstore": golden.attempt(
                    spawn.Process, object(), identity="s"
                ),
            }
        )

    def test_process(self, golden, tmp_path):
        store = objectstore.Disk(tmp_path / "store")
        made = spawn.Process(
            store,
            identity="serve",
            workload="builtins:print",
            clock=base.Clock(),
            interval=0.05,
        )
        manifest = made.run(
            Specs.make(
                identifier="run-proc",
                retries=retry.Retries(attempts=1),
                timeout=120.0,
            )
        )
        record = manifest.encode()
        for attempt in record.get("attempts", []):
            attempt.pop("seconds", None)
            attempt.pop("cost", None)
        record.pop("cost", None)
        for entry in record.get("evidence", []):
            if "/logs/" in entry["key"]:
                entry["sha256"] = entry["size"] = "<log>"
        golden.check({"manifest": record})


class TestCheckpoint:
    """The checkpoint store."""

    def test_store(self, golden, tmp_path):
        disk = objectstore.Disk(tmp_path / "ckpt")
        store = checkpoint.Store(disk, "run-1")
        saved = [store.save(step, {"w": step / 4}) for step in (1, 2, 3)]
        key = store.key(3)
        data, ignored = disk.get(key)
        disk.put(key, data[:-5] + b"xxxxx")
        latest = store.latest()
        recorded = store.record(2, latest)
        damaged, ignored = disk.get(recorded)
        empty = checkpoint.Store(disk, "run-2")
        golden.check(
            {
                "saved": saved,
                "steps": store.steps(),
                "load1": store.load(1),
                "load3": store.load(3),
                "absent": store.load(9),
                "latest": latest,
                "recorded": recorded,
                "damaged": json.loads(damaged),
                "emptylatest": empty.latest(),
                "emptyrecord": empty.record(1, None),
                "checksum": checkpoint.Checkpoint.checksum(4, {"a": [1, 2]}),
                "damage": checkpoint.Reading.damage("k", "why"),
                "keyformat": store.key(12),
            }
        )


class TestRoles:
    """Role separation and the role-checked store."""

    def test_roles(self, golden, tmp_path):
        disk = objectstore.Disk(tmp_path / "store")
        disk.put("data/x.csv", b"a,b\n")
        disk.put("bundles/m.bin", b"m")
        training = roles.Store(disk, roles.TRAINING_ROLE)
        training.put("runs/r/a.json", b"{}")
        role = roles.Role
        golden.check(
            {
                "training": roles.TRAINING_ROLE,
                "serving": roles.SERVING_ROLE,
                "read": [
                    roles.TRAINING_ROLE.read("data/x"),
                    roles.TRAINING_ROLE.read("bundles/x"),
                ],
                "permits": [
                    roles.SERVING_ROLE.permits("audit/x"),
                    roles.SERVING_ROLE.permits("runs/x"),
                ],
                "get": training.get("data/x.csv")[0],
                "catalog": sorted(m.key for m in training.catalog("runs/")),
                "denyread": golden.attempt(training.get, "bundles/m.bin"),
                "denywrite": golden.attempt(training.put, "data/y.csv", b""),
                "denydelete": golden.attempt(training.delete, "data/x.csv"),
                "denyhead": golden.attempt(training.head, "bundles/m.bin"),
                "denycatalog": golden.attempt(training.catalog, "bundles/"),
                "separate": [
                    golden.attempt(
                        roles.TRAINING_ROLE.separate, roles.SERVING_ROLE
                    ),
                    golden.attempt(
                        role(name="a", reads=(), writes=("x/",)).separate,
                        role(name="a", reads=(), writes=("y/",)),
                    ),
                    golden.attempt(
                        role(name="a", reads=(), writes=("x/",)).separate,
                        role(name="b", reads=(), writes=("x/y",)),
                    ),
                    golden.attempt(
                        role(name="a", reads=(), writes=("bundles/",)).separate,
                        role(name="b", reads=(), writes=("y/",)),
                    ),
                    golden.attempt(
                        role(name="a", reads=(), writes=("x/",)).separate,
                        role(name="b", reads=(), writes=("runs/",)),
                    ),
                ],
                "check": [
                    golden.attempt(
                        roles.Identities(
                            training=training, serving=serving
                        ).check
                    )
                    for training, serving in (
                        ("train", "serve"),
                        ("same", "same"),
                        ("", "serve"),
                    )
                ],
            }
        )


class TestEntrypoint:
    """The in-container entrypoint, run in this process."""

    def test_main(self, golden, tmp_path):
        store = objectstore.Disk(tmp_path / "store")
        fake = support_runners.FakeClock()
        spec = Specs.make(identifier="run-entry")
        Scripted(store, []).register(spec)
        environ = {
            "SCMLE_RUN_ID": "run-entry",
            "SCMLE_ATTEMPT": "1",
            "SCMLE_STORE_URI": store.root.as_uri(),
            "SCMLE_SPEC_DIGEST": spec.digest(),
        }
        ok = support_runners.SupportRunners.run_container(
            store,
            environ,
            support_runners.SupportRunners.toy_workload(fake, steps=3),
        )
        result, ignored = store.get("runs/run-entry/result.json")

        def transient(context):
            raise retry.TransientError("again")

        def preempted(context):
            raise local.PreemptedError("stop")

        def broken(context):
            raise ValueError("bad")

        golden.place(tmp_path / "store", "<store>")
        golden.check(
            {
                "ok": ok,
                "result": json.loads(result),
                "checkpoints": checkpoint.Store(store, "run-entry").steps(),
                "transient": support_runners.SupportRunners.run_container(
                    store, environ, transient
                ),
                "preempted": support_runners.SupportRunners.run_container(
                    store, environ, preempted
                ),
                "broken": support_runners.SupportRunners.run_container(
                    store, environ, broken
                ),
                "wrongdigest": support_runners.SupportRunners.run_container(
                    store,
                    {**environ, "SCMLE_SPEC_DIGEST": "0" * 64},
                    support_runners.SupportRunners.toy_workload(fake),
                ),
                "respec": entrypoint.Entrypoint(environ).respec(store).encode(),
                "resolve": entrypoint.Entrypoint(
                    {"SCMLE_WORKLOAD": "json:dumps"}
                )
                .resolve()
                .__name__,
                "nocolon": golden.attempt(
                    entrypoint.Entrypoint({"SCMLE_WORKLOAD": "json"}).resolve
                ),
                "mount": type(
                    entrypoint.Entrypoint({}).mount(store.root.as_uri())
                ).__name__,
                "scheme": golden.attempt(
                    entrypoint.Entrypoint({}).mount, "s3://bucket"
                ),
                "verify": golden.attempt(spec.verify, "abc"),
            }
        )


class TestProject:
    """The project workload's pure helpers and the workdir mirror."""

    def test_helpers(self, golden, tmp_path):
        nested = tmp_path / "work" / "run-a"
        nested.mkdir(parents=True)
        (nested / "config.json").write_text("{}")
        (tmp_path / "work" / "other.json").write_text("{}")
        configured = project.Workload.configure(
            {
                "budget": 10,
                "search": {"leaders": 0},
                "derivation": {},
                "models": {"families": ["boosting"]},
            }
        )
        disk = objectstore.Disk(tmp_path / "store")
        mirror = project.Mirror(disk, "runs/r/workdir/", tmp_path / "work")
        pushed = mirror.push()
        repeat = mirror.push()
        (nested / "config.json").write_text('{"changed": true}')
        changed = mirror.push()
        target = tmp_path / "restored"
        target.mkdir()
        restored = project.Mirror(disk, "runs/r/workdir/", target).restore()
        golden.check(
            {
                "locate": project.Workload.locate(tmp_path / "work"),
                "locatenone": project.Workload.locate(tmp_path / "store"),
                "configured": {
                    k: type(v).__name__ for k, v in configured.items()
                },
                "values": configured,
                "pushes": [pushed, repeat, changed],
                "restored": restored,
                "files": sorted(
                    str(p.relative_to(target))
                    for p in target.rglob("*")
                    if p.is_file()
                ),
                "sections": sorted(project.SECTIONS),
            }
        )
