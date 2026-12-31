"""Serving constraints in model selection."""

import json
import pathlib

import pytest
import support

from scmle.contracts import errors
from scmle.contracts import tasks


class TestConstraints:
    """The constraints tests."""

    @staticmethod
    def run(frame, tmp_path, selection=None, **kwargs):
        return support.make_project(
            frame,
            "y",
            budget=600,
            directory=tmp_path,
            selection=selection,
            **kwargs,
        ).run()

    def test_resources_are_always_measured_and_recorded(
        self, binary_frame, tmp_path
    ):
        result = self.run(binary_frame, tmp_path)
        usage = result.evaluation["resources"]
        assert usage["size"] > 0 and usage["latency"] > 0
        assert usage["timed"] == 30 and "python" in usage["machine"]

    def test_size_limit_forces_a_smaller_model(self, binary_frame, tmp_path):
        free = self.run(binary_frame, tmp_path / "free")
        limit = tasks.Selection(size=0.05)
        constrained = self.run(binary_frame, tmp_path / "limited", limit)
        assert constrained.evaluation["resources"]["size"] <= 0.05
        log = json.loads(
            (
                constrained.directory / "diagnostics" / "decision_log.json"
            ).read_text()
        )
        assert any(
            "within serving limits" in o["reason"] for o in log["outcomes"]
        )
        if free.evaluation["resources"]["size"] > 0.05:
            rejected = [o for o in log["outcomes"] if "MB >" in o["reason"]]
            assert rejected and constrained.model != free.model

    def test_latency_limit_is_enforced_and_reported(
        self, binary_frame, tmp_path
    ):
        limit = tasks.Selection(latency=1000.0)
        result = self.run(binary_frame, tmp_path, limit)
        assert result.evaluation["resources"]["latency"] <= 1000.0

    def test_impossible_constraints_block_the_run(self, binary_frame, tmp_path):
        # Enforces README.md:151.
        # Enforces website/src/pages/index.astro:326.
        limit = tasks.Selection(size=1e-6, depth=3)
        with pytest.raises(errors.BlockedError, match="satisfies") as caught:
            self.run(binary_frame, tmp_path, limit)
        events_path = (
            pathlib.Path(caught.value.details["run_dir"]) / "events.jsonl"
        )
        lines = events_path.read_text().splitlines()
        assert json.loads(lines[-1])["kind"] == "state.BLOCKED"

    def test_selection_is_unchanged_without_constraints(
        self, binary_frame, tmp_path
    ):
        first = self.run(binary_frame, tmp_path / "a")
        second = self.run(binary_frame, tmp_path / "b", tasks.Selection())
        assert first.model == second.model
