"""Shared-file fixes merged from the phase 6 lanes."""

import inspect
import logging
import pathlib
import warnings

import pytest

from benchmarks.evidence import custody
from benchmarks.evidence import refusal
from benchmarks.evidence.refusal import roster
from benchmarks.evidence.refusal import trial
from scmle.api import project
from scmle.contracts import errors

MESSAGES = (
    "scmle/evaluation/forecasting.py",
    "scmle/data/feature_graph/registry.py",
    "scmle/pipeline/recommendations.py",
    "scmle/pipeline/stages/impounding.py",
    "scmle/pipeline/stages/screening.py",
    "scmle/pipeline/kinds/graph.py",
)


class TestMergeShared:
    """The merge shared tests."""

    def test_a_refused_single_task_run_leaves_logging_and_warnings_alone(
        self,
        tmp_path,
    ):
        sealed = custody.sealed()
        name = min(
            n
            for n, t in roster.catalog().items()
            if custody.identify(t) in sealed
        )
        before = list(warnings.filters)
        with pytest.raises(errors.InputError, match="sealed"):
            refusal.main(["--task", name, "--out", str(tmp_path / "r.json")])
        assert logging.root.manager.disable == logging.NOTSET
        assert warnings.filters == before

    def test_a_single_task_run_restores_logging_and_warnings(
        self, tmp_path, monkeypatch
    ):
        sealed = custody.sealed()
        name = min(
            n
            for n, t in roster.catalog().items()
            if custody.identify(t) not in sealed
        )
        seen = []

        def attempt(task, budget):
            seen.append(logging.root.manager.disable)
            return {"name": name, "outcome": "model"}

        monkeypatch.setattr(trial, "attempt", attempt)
        before = list(warnings.filters)
        out = tmp_path / "r.json"
        assert refusal.main(["--task", name, "--out", str(out)]) == 0
        assert seen == [logging.WARNING]
        assert logging.root.manager.disable == logging.NOTSET
        assert warnings.filters == before

    @pytest.mark.parametrize("path", MESSAGES)
    def test_messages_name_the_stored_time_and_group_fields(self, path):
        # Phase 6 stores `data.time_column` and `data.group_column` as
        # `data.time` and `data.group`; a message must name what a user sets.
        root = pathlib.Path(__file__).resolve().parents[2]
        text = (root / path).read_text(encoding="utf-8")
        assert "data.time_column" not in text
        assert "data.group_column" not in text

    def test_the_project_signature_shows_its_parameters(self):
        shown = inspect.signature(project.Project).parameters
        assert list(shown) == list(
            inspect.signature(project.Definition).parameters
        )
