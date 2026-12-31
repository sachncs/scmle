"""Resource limits in real runs."""

import dataclasses
import os
import subprocess
import sys
import time

import pytest
from sklearn import dummy
import support

from scmle.contracts import errors
from scmle.contracts import models
from scmle.contracts import tasks
import scmle.models.registry
from scmle.pipeline import orchestrator
from scmle.runtime import limits


class SleepyEstimator(dummy.DummyClassifier):
    def fit(self, features, target):
        time.sleep(120)
        return super().fit(features, target)


class SleepyAdapter(models.Model):
    name = "sleepy"
    family = "test"
    capabilities = models.Capabilities(
        tasks=frozenset({tasks.Task.BINARY}), cost=2
    )

    def build(self, task, seed, params=None):
        return SleepyEstimator()


class TestResourceLimits:
    """The resource limits tests."""

    @staticmethod
    def run_with(frame, tmp_path, **resources):
        spec = tasks.Config(
            data=tasks.Dataset(uri="<in-memory>", target="y"),
            resources=tasks.Resources(**resources),
            search=support.NO_TUNING,
            strategies=support.NO_STRATEGIES,
            ensemble=support.NO_ENSEMBLE,
        )
        return orchestrator.Orchestrator(spec, frame).run(tmp_path)

    def test_every_run_reports_how_limits_were_applied(
        self, binary_frame, tmp_path
    ):
        # Enforces README.md:157.
        report = self.run_with(binary_frame, tmp_path, budget=600).evaluation[
            "limits"
        ]
        assert report["time_budget"]["within_limit"] is True
        assert report["memory"]["observed_peak_gb"] > 0
        assert set(report) == {"time_budget", "cpu", "memory", "gpu"}

    def test_cpu_limit_caps_the_worker_pool(self, binary_frame, tmp_path):
        result = self.run_with(
            binary_frame, tmp_path, budget=600, workers=4, cpu=2
        )
        cpu = result.evaluation["limits"]["cpu"]
        assert cpu["workers"] == 2 and cpu["threads_per_worker"] == 1

    def test_memory_limit_stops_new_trials_but_keeps_the_first(
        self, binary_frame, tmp_path, monkeypatch
    ):
        monkeypatch.setattr(
            limits.Table, "watermark", staticmethod(lambda: 50.0)
        )
        result = self.run_with(binary_frame, tmp_path, budget=600, memory=1.0)
        assert result.trials[0].status == "ok"
        skipped = [t for t in result.trials[1:] if t.status == "skipped"]
        assert skipped and all("memory limit" in t.error for t in skipped)
        assert result.evaluation["limits"]["memory"]["within_limit"] is False

    def test_required_gpu_blocks_with_an_explanation(
        self, binary_frame, tmp_path
    ):
        # Enforces README.md:301.
        # Enforces website/src/pages/docs/architecture.astro:103.
        with pytest.raises(errors.BlockedError, match="gpu"):
            self.run_with(binary_frame, tmp_path, budget=600, gpu="required")

    def test_disabled_gpu_is_accepted(self, binary_frame, tmp_path):
        result = self.run_with(
            binary_frame, tmp_path, budget=600, gpu="disabled"
        )
        assert result.evaluation["limits"]["gpu"]["mode"] == "disabled"

    def test_hard_enforcement_supervises_trials_end_to_end(
        self, binary_frame, tmp_path
    ):
        # Enforces website/src/pages/docs/troubleshooting.astro:20.
        result = self.run_with(binary_frame, tmp_path, budget=600, workers=2)
        assert result.state == "COMPLETED"
        assert all(t.status == "ok" for t in result.trials)
        report = result.evaluation["limits"]
        assert "killed" in report["time_budget"]["enforcement"]

    def test_a_trial_past_the_hard_ceiling_is_killed_and_the_run_continues(
        self, binary_frame, tmp_path
    ):
        # Enforces README.md:157.
        # Enforces website/src/pages/docs/troubleshooting.astro:20.
        registry = scmle.models.registry.Catalog.stock()
        registry.register(SleepyAdapter())
        project = support.make_project(
            binary_frame,
            "y",
            budget=12,
            enforcement="hard",
            directory=tmp_path,
        )
        project.orchestrator.registry = registry
        plan = dataclasses.replace(
            project.plan(), candidates=("dummy", "sleepy")
        )
        started = time.monotonic()
        result = project.run(plan)
        # No grace past the budget: the sleeper is killed when the trial window
        # closes, and the post-training work fits the reserve.
        assert time.monotonic() - started <= 12 + limits.SLACK_SECONDS
        assert result.state == "COMPLETED"
        sleepy = [t for t in result.trials if t.model == "sleepy"]
        assert sleepy and sleepy[0].status == "failed"
        assert "hard time ceiling" in sleepy[0].error
        assert result.model != "sleepy"

    @staticmethod
    def spawn_memory_hungry_subprocess(marker):
        child = subprocess.Popen(
            [
                sys.executable,
                "-c",
                (
                    "import time; data = bytearray(700 * 1024**2); "
                    "data[::4096] = b'x' * len(data[::4096]); time.sleep(120)"
                ),
            ]
        )
        marker.write_text(str(child.pid))
        time.sleep(120)

    def test_memory_of_subprocesses_a_trial_starts_counts_and_is_cleaned_up(
        self,
        tmp_path,
    ):
        # Enforces README.md:157.
        marker = tmp_path / "child.pid"
        supervisor = limits.Supervisor(ceiling=60, memory=0.4)

        with pytest.raises(limits.TrialError, match="memory limit"):
            supervisor.run(self.spawn_memory_hungry_subprocess, marker)

        child = int(marker.read_text())
        deadline = time.monotonic() + 5
        while (
            child in limits.Table.current().rows()
            and time.monotonic() < deadline
        ):
            time.sleep(0.1)
        assert child not in limits.Table.current().rows()

    def test_process_tree_includes_descendants(self):
        child = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(30)"]
        )
        try:
            tree = limits.Table.current().footprint(os.getpid())
            assert child.pid in tree and os.getpid() in tree
        finally:
            child.kill()
            child.wait()
