"""The process and container runners: a real child process per attempt."""

import argparse
import json
import pathlib
import signal
import sys
import threading
import time

import pytest

from scmle.contracts import errors
from scmle.runners import base
from scmle.runners import checkpoint
from scmle.runners import local
from scmle.runners import spawn
from scmle.runtime import retry
from scmle.storage import objectstore
from scmle.storage import retrier
from scmle.storage import tenancy
from tests import support_runners

ROOT = pathlib.Path(__file__).resolve().parents[2]
TRAIN = "arn:train"
SERVE = "arn:serve"


class TestRunnerProcess:
    """The runner process tests."""

    @pytest.fixture
    def store(self, tmp_path):
        return objectstore.Disk(tmp_path / "store")

    @staticmethod
    def job(run_id, workload_project=None, **changes):
        values = {
            "identifier": run_id,
            "name": "count",
            "project": workload_project or {},
            "identity": TRAIN,
            "retries": retry.Retries(
                attempts=3,
                base_delay_seconds=0.01,
                factor=1.0,
                max_delay_seconds=0.01,
            ),
            "timeout": 60.0,
        }
        values.update(changes)
        return base.Job(**values)

    @staticmethod
    def process(store, workload, **options):
        return spawn.Process(
            store,
            identity=SERVE,
            workload=f"tests.support_jobs:{workload}",
            directory=ROOT,
            interval=0.02,
            **options,
        )

    @staticmethod
    def states(manifest):
        return [attempt.state for attempt in manifest.attempts]

    def test_exit_statuses_map_to_attempt_states(self):
        assert base.Exit.status(0) == base.Status(state=base.State.SUCCEEDED)
        assert base.Exit.status(1, "boom") == base.Status(
            state=base.State.FAILED, reason="exit 1: boom"
        )
        assert base.Exit.status(75) == base.Status(
            state=base.State.FAILED, reason="exit 75", retryable=True
        )
        for code in (143, 137, -15, -9):
            assert base.Exit.status(code) == base.Status(
                state=base.State.INTERRUPTED, reason=f"signal (exit {code})"
            )
        assert base.Exit.status(125).outcome() is base.Progress.FAILED

    def test_a_job_spec_reads_back_from_its_stored_layout(self):
        spec = self.job(
            "read-1",
            {"steps": 2},
            budget=base.Budget(ceiling=5.0, rate=base.Rate(per_cpu_hour=1.0)),
        )
        assert base.Job.read(spec.encode()) == spec
        with pytest.raises(errors.ConfigError, match="malformed job spec"):
            base.Job.read({"name": "x"})

    def test_a_process_run_checkpoints_and_leaves_its_result(self, store):
        manifest = self.process(store, "count").run(
            self.job("count-1", {"steps": 3})
        )
        assert manifest.state == "succeeded"
        assert manifest.runner == "process"
        assert self.states(manifest) == ["succeeded"]
        assert manifest.attempts[0].job_id == "scmle-process-count-1-1"
        assert json.loads(store.get("runs/count-1/result.json")[0]) == {
            "steps": 3,
            "attempt": 1,
            "resumed": 0,
        }
        assert checkpoint.Store(store, "count-1").latest().step == 3
        assert store.get("runs/count-1/logs/1.txt")[0] == b""

    def test_a_transient_failure_is_retried_and_a_permanent_one_is_final(
        self, store
    ):
        flaky = self.process(store, "flaky").run(self.job("flaky-1"))
        assert flaky.state == "succeeded"
        assert self.states(flaky) == ["failed", "succeeded"]
        assert flaky.attempts[0].reason == (
            "exit 75: scmle.runtime.retry.TransientError: throttled"
        )
        broken = self.process(store, "broken").run(self.job("broken-1"))
        assert broken.state == "failed"
        assert self.states(broken) == ["failed"]
        assert broken.attempts[0].reason == (
            "exit 1: scmle.contracts.errors.InputError: bad column"
        )
        log = store.get("runs/broken-1/logs/1.txt")[0].decode()
        assert "Traceback" in log and "bad column" in log

    @pytest.mark.skipif(sys.platform == "win32", reason="SIGTERM is POSIX only")
    def test_a_preempted_process_resumes_from_its_checkpoint(self, store):
        runner = self.process(store, "count")
        spec = self.job("preempt-1", {"steps": 12, "pause": 0.05})
        done = []
        thread = threading.Thread(target=lambda: done.append(runner.run(spec)))
        thread.start()
        checkpoints = checkpoint.Store(store, "preempt-1")
        deadline = time.monotonic() + 30
        while checkpoints.latest() is None and time.monotonic() < deadline:
            time.sleep(0.01)
        runner.jobs["scmle-process-preempt-1-1"].process.send_signal(
            signal.SIGTERM
        )
        thread.join(60)
        (manifest,) = done
        assert manifest.state == "succeeded"
        assert self.states(manifest) == ["interrupted", "succeeded"]
        assert manifest.attempts[0].reason == "signal (exit 143)"
        result = json.loads(store.get("runs/preempt-1/result.json")[0])
        assert result["steps"] == 12 and result["attempt"] == 2
        assert 1 <= result["resumed"] < 12
        assert (
            "interrupted: signal"
            in store.get("runs/preempt-1/logs/1.txt")[0].decode()
        )

    @pytest.mark.parametrize("deaf", [False, True])
    def test_a_timeout_stops_the_process_and_is_final(self, store, deaf):
        if deaf and sys.platform == "win32":
            pytest.skip("SIGTERM is POSIX only")
        runner = self.process(store, "stubborn", grace=0.5)
        spec = self.job(f"stop-{int(deaf)}", {"deaf": deaf}, timeout=1.5)
        manifest = runner.run(spec)
        assert manifest.state == "timed_out"
        assert self.states(manifest) == ["cancelled"]
        assert manifest.attempts[0].reason == "timed_out"
        child = runner.jobs[f"scmle-process-stop-{int(deaf)}-1"]
        assert child.process.returncode is not None
        assert child.log.closed

    def test_the_process_runner_needs_a_store_the_job_can_open(self, tmp_path):
        memory = retrier.Retrier(
            objectstore.Disk(tmp_path / "s"), retry.Retries()
        )
        with pytest.raises(errors.ConfigError, match="needs a Disk"):
            spawn.Process(memory, identity=SERVE)
        with pytest.raises(errors.ConfigError, match="module:function"):
            spawn.Process(
                objectstore.Disk(tmp_path / "s"),
                identity=SERVE,
                workload="nocolon",
            )
        runner = spawn.Container(
            objectstore.Disk(tmp_path / "s"),
            identity=SERVE,
            image="scmle:1",
            client=str(tmp_path / "no-docker"),
        )
        with pytest.raises(errors.ConfigError, match="cannot start"):
            runner.submit(self.job("nodocker-1"), 1)

    def test_the_runner_refuses_a_negative_grace_and_an_empty_image(
        self, tmp_path
    ):
        with pytest.raises(errors.ConfigError, match="grace not negative"):
            spawn.Process(
                objectstore.Disk(tmp_path / "s"), identity=SERVE, grace=-1
            )
        with pytest.raises(errors.ConfigError, match="needs an image"):
            spawn.Container(
                objectstore.Disk(tmp_path / "s"), identity=SERVE, image="  "
            )

    def test_the_runner_kinds_and_their_command_line_options(self):
        assert spawn.Process.kinds() == {
            "process": spawn.Process,
            "container": spawn.Container,
        }
        assert spawn.Container.kinds() == {"container": spawn.Container}
        options = argparse.Namespace(image="scmle:1")
        assert spawn.Process.extras(options) == {}
        assert spawn.Container.extras(options) == {"image": "scmle:1"}

    def test_an_out_of_memory_kill_is_a_final_failure(self, tmp_path):
        client = tmp_path / "docker"
        client.write_text(
            "#!/bin/sh\n"
            'case "$1" in\n'
            '  run) echo "Killed"; exit 137;;\n'
            "  inspect) echo true;;\n"
            "esac\n"
        )
        client.chmod(0o755)
        store = objectstore.Disk(tmp_path / "s")
        runner = spawn.Container(
            store, identity=SERVE, image="scmle:1", client=str(client)
        )
        ticket = runner.submit(self.job("oom-1"), 1)
        deadline = time.monotonic() + 30
        status = runner.poll(ticket)
        while (
            status.state is base.State.RUNNING and time.monotonic() < deadline
        ):
            time.sleep(0.02)
            status = runner.poll(ticket)
        assert status.state is base.State.FAILED
        assert status.reason == "out of memory (exit 137)"
        assert store.get("runs/oom-1/logs/1.txt")[0] == b"Killed\n"

    def test_the_container_command_is_hardened_and_carries_no_values(
        self, tmp_path
    ):
        store = objectstore.Disk(tmp_path / "s")
        runner = spawn.Container(
            store,
            identity=SERVE,
            image="scmle@sha256:" + "a" * 64,
            user="1000:1000",
        )
        spec = self.job(
            "box-1",
            resources=base.Resources(
                cpu=2, memory_mb=1024, gpu=1, gpu_reason="cnn"
            ),
            environment={"MODE": "fast"},
        )
        assert runner.command(spec, 2) == [
            "docker",
            "run",
            "--name",
            "scmle-container-box-1-2",
            "--init",
            "--read-only",
            "--tmpfs",
            "/tmp",
            "--workdir",
            "/tmp",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges",
            "--user",
            "1000:1000",
            "--cpus",
            "2",
            "--memory",
            "1024m",
            "--gpus",
            "1",
            "--mount",
            f"type=bind,source={store.root},target=/store",
            "--env",
            "HOME=/tmp",
            "--env",
            "MODE",
            "--env",
            "SCMLE_ATTEMPT",
            "--env",
            "SCMLE_RUN_ID",
            "--env",
            "SCMLE_SPEC_DIGEST",
            "--env",
            "SCMLE_STORE_URI",
            "--env",
            "SCMLE_TENANT",
            "--env",
            "SCMLE_WORKLOAD",
            "scmle@sha256:" + "a" * 64,
            "python",
            "-m",
            "scmle.runners.entrypoint",
        ]
        assert runner.environment(spec, 2) == {
            "MODE": "fast",
            "SCMLE_TENANT": "",
            "SCMLE_RUN_ID": "box-1",
            "SCMLE_ATTEMPT": "2",
            "SCMLE_STORE_URI": "file:///store",
            "SCMLE_SPEC_DIGEST": spec.digest(),
            "SCMLE_WORKLOAD": "scmle.runners.project:project",
        }

    def test_the_entrypoint_exit_status_tells_transient_from_interrupted(
        self, store
    ):
        runner = self.process(store, "count")
        spec = self.job("codes-1")
        runner.register(spec)
        env = {"SCMLE_RUN_ID": "codes-1"}

        def preempted(context):
            raise local.PreemptedError("reclaimed")

        def throttled(context):
            raise retry.TransientError("later")

        assert (
            support_runners.SupportRunners.run_container(store, env, preempted)
            == 143
        )
        assert (
            support_runners.SupportRunners.run_container(store, env, throttled)
            == 75
        )
        assert (
            support_runners.SupportRunners.run_container(
                store, env, lambda c: None
            )
            == 0
        )
        assert signal.getsignal(signal.SIGTERM) is signal.SIG_DFL

    def test_the_command_line_runs_a_spec_in_a_process(
        self, tmp_path, capsys, monkeypatch
    ):
        monkeypatch.delenv(tenancy.VARIABLE, raising=False)
        spec = self.job("cli-1", {"steps": 2})
        path = tmp_path / "job.json"
        path.write_text(json.dumps(spec.encode()))
        data = tmp_path / "train.csv"
        data.write_bytes(b"a,y\n1,0\n")
        arguments = [
            "--store",
            str(tmp_path / "store"),
            "--spec",
            str(path),
            "--serving",
            SERVE,
            "--workload",
            "tests.support_jobs:count",
            "--poll",
            "0.02",
            "--put",
            f"data/train.csv={data}",
        ]
        assert local.Command(arguments).run() == 0
        assert capsys.readouterr().out == "cli-1: succeeded\n"
        store = objectstore.Disk(tmp_path / "store")
        assert store.get("data/train.csv")[0] == b"a,y\n1,0\n"
        assert local.Command([*arguments[:-2], "--put", "nokey"]).run() == 1
        assert "--put needs KEY=PATH" in capsys.readouterr().err
        assert local.Command([*arguments, "--serving", TRAIN]).run() == 1

    def test_a_tenant_runner_runs_its_job_in_the_tenant_namespace(
        self, tmp_path
    ):
        shared = objectstore.Disk(tmp_path / "store")
        confined = tenancy.Tenancy(shared, "acme")
        runner = self.process(confined, "count")
        assert runner.root == shared.root
        manifest = runner.run(self.job("tenant-1", {"steps": 2}))
        assert manifest.state == "succeeded"
        assert (
            json.loads(confined.get("runs/tenant-1/result.json")[0])["steps"]
            == 2
        )
        assert shared.head("tenants/acme/runs/tenant-1/result.json") is not None
        assert shared.catalog("runs/") == []

    def test_the_job_environment_names_the_runner_tenant_over_the_spec(
        self, store
    ):
        spec = self.job("names-1", environment={"SCMLE_TENANT": "other"})
        confined = self.process(tenancy.Tenancy(store, "acme"), "count")
        assert confined.environment(spec, 1)["SCMLE_TENANT"] == "acme"
        assert (
            self.process(store, "count").environment(spec, 1)["SCMLE_TENANT"]
            == ""
        )

    def test_a_tenancy_over_a_store_the_job_cannot_open_is_refused(
        self, tmp_path
    ):
        remote = retrier.Retrier(
            objectstore.Disk(tmp_path / "s"), retry.Retries()
        )
        with pytest.raises(errors.ConfigError, match="needs a Disk"):
            spawn.Process(tenancy.Tenancy(remote, "acme"), identity=SERVE)

    def test_the_command_line_confines_the_store_to_its_tenant(
        self, tmp_path, capsys, monkeypatch
    ):
        monkeypatch.setenv(tenancy.VARIABLE, "acme")
        spec = self.job("cli-tenant-1", {"steps": 1})
        path = tmp_path / "job.json"
        path.write_text(json.dumps(spec.encode()))
        data = tmp_path / "train.csv"
        data.write_bytes(b"a,y\n1,0\n")
        arguments = [
            "--store",
            str(tmp_path / "store"),
            "--spec",
            str(path),
            "--serving",
            SERVE,
            "--workload",
            "tests.support_jobs:count",
            "--poll",
            "0.02",
            "--put",
            f"data/train.csv={data}",
        ]
        assert local.Command(arguments).run() == 0
        assert capsys.readouterr().out == "cli-tenant-1: succeeded\n"
        shared = objectstore.Disk(tmp_path / "store")
        assert shared.get("tenants/acme/data/train.csv")[0] == b"a,y\n1,0\n"
        assert shared.head("tenants/acme/runs/cli-tenant-1/result.json")
        assert shared.catalog("data/") == []
