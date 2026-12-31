"""The job spec, the runner template, the project workload and Ray."""

import hashlib
import json
import sys
import types

import pytest

from scmle.contracts import errors
from scmle.contracts import tasks
from scmle.runners import project
from scmle.runners.base import job
from scmle.runners.base import runner
from scmle.runtime import ray_backend
from scmle.runtime import retry
from scmle.storage import objectstore


class Clock:
    def __init__(self):
        self.seconds = 0.0
        self.sleeps = []

    def now(self):
        return self.seconds

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.seconds += seconds


class Scripted(runner.Runner):
    """Plays back statuses; each poll takes the next one."""

    kind = "scripted"

    def __init__(self, store, statuses, result=True):
        self.clock_source = Clock()
        super().__init__(
            store,
            identity="server",
            clock=job.Clock(self.clock_source.now, self.clock_source.sleep),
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
        self.cancelled.append((handle.identifier, reason))


class RayError(Exception):
    pass


class FakeRay(types.ModuleType):
    def __init__(self, initialized=False):
        super().__init__("ray")
        self.initialized = initialized
        self.settings = None
        self.retries = None
        self.exceptions = types.SimpleNamespace(RayError=RayError)

    def is_initialized(self):
        return self.initialized

    def init(self, **settings):
        self.settings = settings

    def remote(self, max_retries):
        self.retries = max_retries

        def wrap(function):
            return types.SimpleNamespace(remote=lambda item: (function, item))

        return wrap

    def get(self, reference):
        function, item = reference
        return function(item)


class TestUnitRunnerparts:
    """The unit runnerparts tests."""

    @staticmethod
    def spec(**fields):
        return job.Job(
            **{
                "identifier": "run-1",
                "name": "train",
                "project": {"b": 1, "a": 2},
                "identity": "trainer",
                **fields,
            }
        )

    def test_resources_must_be_positive_and_a_gpu_needs_a_reason(self):
        assert job.Resources() == job.Resources(
            cpu=1.0, memory_mb=2048, gpu=0, gpu_reason=""
        )
        for bad in ({"cpu": 0}, {"memory_mb": 0}, {"gpu": -1}):
            with pytest.raises(errors.ConfigError, match="must be positive"):
                job.Resources(**bad)
        with pytest.raises(errors.ConfigError, match="gpu_reason"):
            job.Resources(gpu=1, gpu_reason="  ")
        assert job.Resources(gpu=1, gpu_reason="vision").gpu == 1

    def test_a_cost_rate_prices_cpu_memory_and_gpu_by_the_hour(self):
        rate = job.Rate(per_cpu_hour=2.0, per_gb_hour=1.0, per_gpu_hour=10.0)
        resources = job.Resources(cpu=2, memory_mb=2048, gpu=1, gpu_reason="x")
        assert rate.cost(resources, 3600) == 16.0
        assert rate.cost(resources, 1800) == 8.0
        assert rate.cost(resources, -5) == 0.0

    def test_a_cost_budget_must_be_positive(self):
        with pytest.raises(
            errors.ConfigError, match="max_cost must be positive"
        ):
            job.Budget(ceiling=0, rate=job.Rate())
        assert job.Budget(ceiling=0.01, rate=job.Rate()).ceiling == 0.01

    def test_the_run_id_must_be_short_and_safe(self):
        assert self.spec(identifier="a" * 64).identifier == "a" * 64
        for bad in ("", "a" * 65, "a/b", "a b", "ä"):
            with pytest.raises(errors.ConfigError, match="run_id must be 1-64"):
                self.spec(identifier=bad)

    def test_a_job_needs_a_timeout_and_an_identity(self):
        for bad in ({"timeout": 0}, {"identity": ""}):
            with pytest.raises(
                errors.ConfigError, match="timeout and an identity"
            ):
                self.spec(**bad)

    def test_the_environment_may_not_hold_secrets(self):
        for word in job.SECRET_WORDS:
            with pytest.raises(errors.ConfigError, match="looks like a secret"):
                self.spec(environment={f"my_{word.lower()}": "x"})
        with pytest.raises(
            errors.ConfigError, match="environment PEM holds a key"
        ):
            self.spec(environment={"PEM": "-----BEGIN RSA"})
        assert self.spec(environment={"MODE": "fast"}).environment == {
            "MODE": "fast"
        }

    def test_the_project_digest_is_of_the_canonical_json(self):
        text = json.dumps({"a": 2, "b": 1}, separators=(",", ":"))
        assert (
            self.spec().fingerprint == hashlib.sha256(text.encode()).hexdigest()
        )

    def test_the_stored_form_uses_the_current_keys(self):
        stored = self.spec().encode()
        assert stored["identifier"] == "run-1"
        assert stored["timeout"] == 3600.0
        assert stored["digests"]["project"] == self.spec().fingerprint
        assert "run_id" not in stored

    def test_a_status_says_how_it_ends_the_run(self):
        assert (
            job.Status(state=job.State.SUCCEEDED).outcome()
            is job.Progress.SUCCEEDED
        )
        assert job.Status(state=job.State.INTERRUPTED).outcome() is None
        assert (
            job.Status(state=job.State.FAILED, retryable=True).outcome() is None
        )
        assert (
            job.Status(state=job.State.FAILED).outcome() is job.Progress.FAILED
        )
        assert (
            job.Status(state=job.State.CANCELLED).outcome()
            is job.Progress.FAILED
        )

    def test_terminal_and_final_states(self):
        assert {
            job.State.SUCCEEDED,
            job.State.FAILED,
            job.State.INTERRUPTED,
            job.State.CANCELLED,
        } == job.TERMINAL
        assert job.Progress.STARTED not in job.FINAL
        assert len(job.FINAL) == len(job.Progress) - 1

    def test_the_meter_adds_attempt_costs_and_stops_at_the_ceiling(self):
        budget = job.Budget(ceiling=2.0, rate=job.Rate(per_cpu_hour=3600.0))
        meter = job.Meter(self.spec(budget=budget, timeout=10), spent=1.0)
        assert meter.estimate(0.5) == 1.5
        assert meter.exceeded(1.0) is False
        assert meter.exceeded(1.01) is True
        assert meter.verdict(1.01) is job.Progress.BUDGET_STOPPED
        assert meter.close(0.5) == 1.5
        assert meter.spent == 1.5

    def test_the_meter_without_a_budget_only_times_out(self):
        meter = job.Meter(self.spec(timeout=10), spent=3.0)
        assert meter.estimate(1e9) == 3.0
        assert meter.exceeded(1e9) is False
        assert meter.verdict(10) is None
        assert meter.verdict(10.5) is job.Progress.TIMED_OUT

    def test_stamp_is_utc_to_the_second(self):
        text = job.Clock.stamp()
        assert text.endswith("+00:00")
        assert len(text) == len("2026-01-01T00:00:00+00:00")

    @pytest.fixture
    def store(self, tmp_path):
        return objectstore.Disk(tmp_path / "store")

    @staticmethod
    def quick(**fields):
        return TestUnitRunnerparts.spec(
            retries=retry.Retries(
                attempts=3, base_delay_seconds=2.0, factor=2.0
            ),
            **fields,
        )

    def test_the_keys_of_a_run(self):
        made = Scripted(None, [])
        assert made.key("r", "manifest") == "runs/r/manifest.json"
        assert made.key("r", "spec") == "runs/r/spec.json"
        assert made.key("r", "result") == "runs/r/result.json"
        assert made.load is not None

    def test_a_successful_attempt_ends_the_run(self, store):
        made = Scripted(
            store,
            [
                job.Status(state=job.State.RUNNING),
                job.Status(state=job.State.SUCCEEDED),
            ],
        )
        manifest = made.run(self.quick())
        assert manifest.state == job.Progress.SUCCEEDED.value
        assert made.submitted == [1]
        assert len(manifest.attempts) == 1
        assert manifest.attempts[0].state == "succeeded"
        assert manifest.attempts[0].seconds == 1.0
        assert made.clock_source.sleeps == [1.0]
        assert made.load("run-1").state == "succeeded"

    def test_a_finished_run_starts_nothing_again(self, store):
        made = Scripted(store, [job.Status(state=job.State.SUCCEEDED)])
        made.run(self.quick())
        again = Scripted(store, [job.Status(state=job.State.FAILED)])
        assert again.run(self.quick()).state == "succeeded"
        assert again.submitted == []

    def test_interrupted_attempts_retry_with_backoff_until_exhausted(
        self, store
    ):
        made = Scripted(
            store, [job.Status(state=job.State.INTERRUPTED, reason="preempted")]
        )
        manifest = made.run(self.quick())
        assert manifest.state == job.Progress.RETRIES_EXHAUSTED.value
        assert made.submitted == [1, 2, 3]
        assert made.clock_source.sleeps == [2.0, 4.0]
        assert [a.reason for a in manifest.attempts] == ["preempted"] * 3

    def test_a_success_without_a_result_is_recorded_as_failed(self, store):
        made = Scripted(
            store, [job.Status(state=job.State.SUCCEEDED)], result=False
        )
        manifest = made.run(self.quick())
        assert manifest.state == job.Progress.FAILED.value
        assert manifest.attempts[-1].reason == "job ended without a result"

    def test_a_timeout_cancels_the_attempt_and_confirms_it(self, store):
        statuses = [job.Status(state=job.State.RUNNING)] * 3 + [
            job.Status(state=job.State.CANCELLED, reason="stopped")
        ]
        made = Scripted(store, statuses)
        manifest = made.run(self.quick(timeout=1.5))
        assert manifest.state == job.Progress.TIMED_OUT.value
        assert made.cancelled == [("job-1", "timed_out")]
        assert manifest.attempts[0].state == "cancelled"
        assert manifest.attempts[0].reason == "timed_out"

    def test_confirm_gives_up_after_six_polls(self, store):
        made = Scripted(store, [job.Status(state=job.State.RUNNING)])
        status = made.confirm(job.Ticket(identifier="j", attempt=1))
        assert status == job.Status(
            state=job.State.CANCELLED, reason="cancel requested"
        )
        assert made.clock_source.sleeps == [1.0] * 5

    def test_a_clashing_spec_or_the_serving_identity_is_refused(self, store):
        made = Scripted(store, [job.Status(state=job.State.SUCCEEDED)])
        made.run(self.quick())
        with pytest.raises(job.ConflictError, match="different spec"):
            made.register(self.quick(name="other"))
        with pytest.raises(errors.ConfigError, match="serving identity"):
            made.register(self.quick(identity="server"))

    def test_a_budget_stop_is_recorded_with_its_cost(self, store):
        budget = job.Budget(ceiling=1.0, rate=job.Rate(per_cpu_hour=3600.0))
        made = Scripted(
            store,
            [job.Status(state=job.State.RUNNING)] * 3
            + [job.Status(state=job.State.CANCELLED)],
        )
        manifest = made.run(self.quick(budget=budget))
        assert manifest.state == job.Progress.BUDGET_STOPPED.value
        assert made.cancelled == [("job-1", "budget_stopped")]
        assert manifest.cost == pytest.approx(manifest.attempts[0].cost)
        assert manifest.cost > 1.0

    def test_the_mirror_pushes_only_changed_files_and_restores(
        self, store, tmp_path
    ):
        local = tmp_path / "local"
        (local / "sub").mkdir(parents=True)
        (local / "a.txt").write_text("a")
        (local / "sub" / "b.txt").write_text("b")
        mirror = project.Mirror(store, "w/", local)
        assert mirror.push() == 2
        assert mirror.push() == 0
        (local / "a.txt").write_text("changed")
        assert mirror.push() == 1
        assert mirror.uploaded["sub/b.txt"] == hashlib.sha256(b"b").hexdigest()
        empty = tmp_path / "empty"
        back = project.Mirror(store, "w/", empty)
        assert back.restore() == 2
        assert (empty / "sub" / "b.txt").read_text() == "b"
        assert (empty / "a.txt").read_text() == "changed"
        assert back.push() == 0

    def test_close_stops_the_thread_and_pushes(self, store, tmp_path):
        local = tmp_path / "local"
        local.mkdir()
        mirror = project.Mirror(store, "w/", local)
        mirror.start(3600)
        (local / "late.txt").write_text("x")
        mirror.close()
        assert mirror.stop.is_set()
        assert not mirror.thread.is_alive()
        assert store.get("w/late.txt")[0] == b"x"
        assert project.SYNC_SECONDS == 30.0

    def test_locate_finds_the_first_run_configuration(self, tmp_path):
        assert project.Workload.locate(tmp_path) is None
        (tmp_path / "b").mkdir()
        (tmp_path / "a").mkdir()
        (tmp_path / "b" / "config.json").write_text("{}")
        (tmp_path / "a" / "spec.json").write_text("{}")
        (tmp_path / "a" / "other.json").write_text("{}")
        assert project.Workload.locate(tmp_path) == tmp_path / "a"
        assert project.CONFIG_NAMES == ("config.json", "spec.json")

    def test_configure_builds_the_sections_and_renames_derivation(self):
        built = project.Workload.configure(
            {
                "budget": 60,
                "search": {"configurations": 2},
                "derivation": {},
            }
        )
        assert built["budget"] == 60
        assert isinstance(built["search"], tasks.Search)
        assert built["search"].configurations == 2
        assert isinstance(built["graph"], tasks.Derivation)
        assert "derivation" not in built
        kept = project.Workload.configure({"models": tasks.Candidates()})
        assert isinstance(kept["models"], tasks.Candidates)

    def test_summarize_reports_the_run(self):
        result = types.SimpleNamespace(
            identifier="r",
            state="complete",
            model="ridge",
            evaluation={
                "metric": "rmse",
                "selected": {"score": 1.5},
                "metrics": {"rmse": 1.4},
            },
            trials=[
                types.SimpleNamespace(
                    model="ridge", status=types.SimpleNamespace(value="ok")
                ),
                types.SimpleNamespace(model="dummy", status="failed"),
            ],
            summary=lambda: "done",
        )
        assert project.Workload.summarize(result, True) == {
            "run_id": "r",
            "state": "complete",
            "resumed": True,
            "selected_model": "ridge",
            "metric": "rmse",
            "selected_cv_score": 1.5,
            "test_metrics": {"rmse": 1.4},
            "trials": [
                {"model": "ridge", "status": "ok"},
                {"model": "dummy", "status": "failed"},
            ],
            "summary": "done",
        }

    def test_a_project_without_data_or_target_is_refused(self):
        context = types.SimpleNamespace(
            spec=types.SimpleNamespace(project={"data": "x"})
        )
        with pytest.raises(errors.ConfigError, match="'data' and 'target'"):
            project.project(context)

    def test_remote_starts_a_local_runtime_with_the_workers(self, monkeypatch):
        fake = FakeRay()
        monkeypatch.setitem(sys.modules, "ray", fake)
        remote = ray_backend.Remote(0)
        assert remote.workers == 1
        assert remote.retries == ray_backend.DEFAULT_RETRIES == 1
        assert fake.settings["num_cpus"] == 1
        assert fake.settings["include_dashboard"] is False
        assert "address" not in fake.settings
        assert remote.name == "ray"

    def test_remote_joins_a_cluster_and_reuses_a_running_runtime(
        self, monkeypatch
    ):
        fake = FakeRay()
        monkeypatch.setitem(sys.modules, "ray", fake)
        ray_backend.Remote(4, address="auto")
        assert fake.settings["address"] == "auto"
        assert "num_cpus" not in fake.settings
        running = FakeRay(initialized=True)
        monkeypatch.setitem(sys.modules, "ray", running)
        ray_backend.Remote(4)
        assert running.settings is None

    def test_remote_maps_in_order_and_hands_failures_over(self, monkeypatch):
        fake = FakeRay()
        monkeypatch.setitem(sys.modules, "ray", fake)
        remote = ray_backend.Remote(2, retries=3)
        assert remote.map(lambda x: x * 2, []) == []
        assert remote.map(lambda x: x * 2, [1, 2, 3]) == [2, 4, 6]
        assert fake.retries == 3

        def fails(item):
            if item == 2:
                raise RayError("lost")
            return item

        assert remote.map(
            fails, [1, 2], lambda item, error: f"{item}:{error}"
        ) == [
            1,
            "2:lost",
        ]
        with pytest.raises(RayError):
            remote.map(fails, [2])

    def test_remote_without_ray_asks_for_the_extra(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "ray", None)
        with pytest.raises(errors.ConfigError, match="'distributed' extra"):
            ray_backend.Remote(1)
