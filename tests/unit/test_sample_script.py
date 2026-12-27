"""`scripts/sample.py`, which rebuilds the committed sample trail.

A full rebuild trains a model and takes minutes, so it is a maintainer's
command, not a test; these tests check the pieces a rebuild rests on and
that the committed sample is the one the script describes.
"""

import importlib.util
import json
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "sample.py"


class TestSample:
    """The generator of `tests/fixtures/trail_sample`."""

    @pytest.fixture(scope="class")
    def module(self):
        """The script, loaded without running it."""
        spec = importlib.util.spec_from_file_location("sample", SCRIPT)
        loaded = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(loaded)
        return loaded

    def test_each_case_is_priced_by_its_cell(self, module):
        costs = {"c_00": 0.0, "c_01": 5.0, "c_10": 1.0, "c_11": 0.0}
        charged = module.Sample.charge(
            costs, 1 / 6, [0.9, 0.9, 0.1, 0.1], [1, 0, 1, 0]
        )
        assert charged == [0.0, 1.0, 5.0, 0.0]

    def test_the_committed_sample_uses_the_scripts_keys(self, module):
        stored = json.loads(
            (module.OUTPUT / "keys.json").read_text(encoding="utf-8")
        )
        assert stored == module.KEYS

    def test_the_committed_summary_is_the_scripts(self, module):
        summary = json.loads(
            (module.OUTPUT / "summary.json").read_text(encoding="utf-8")
        )
        assert summary["ran"] == module.RAN
        assert summary["not_run"] == module.NOT_RUN
        assert summary["notes"] == module.NOTES
        assert summary["model"] == module.MODEL
        assert summary["verify_output"].endswith("; verified")

    def test_the_builder_is_not_the_approver(self, module):
        inputs = json.loads(
            (module.OUTPUT / "trail" / "inputs.json").read_text(
                encoding="utf-8"
            )
        )
        assert inputs["builder"] == module.BUILDER
        assert module.BUILDER != module.REVIEWER
