"""A charter run blocks a column declared known only after the outcome."""

import json
import pathlib

import support

from scmle.assurance.charter import sealing
from tests.unit.test_charter_contracts import CharterContracts

KEY = "integration-key"


class TestCharterDeclarationRun:
    """The charter declaration run tests."""

    @staticmethod
    def completed(run_dir):
        text = (pathlib.Path(run_dir) / "events.jsonl").read_text("utf-8")
        rows = [json.loads(line) for line in text.splitlines()]
        return next(
            r["data"] for r in rows if r["kind"] == "admissibility.completed"
        )

    def test_a_declared_outcome_column_is_quarantined_in_a_charter_run(
        self, binary_frame, tmp_path
    ):
        path = tmp_path / "charter.json"
        sealing.File(path=path).inscribe(
            CharterContracts.make_charter(effect=0.5, quota=3), signing_key=KEY
        )
        result = support.make_project(
            binary_frame,
            "y",
            budget=300,
            directory=tmp_path / "out",
            charter=path,
            known={"b": "outcome"},
        ).run()

        done = self.completed(result.directory)
        assert "b" in done["suspects"]
        assert "b" in done["quarantined"]
        plan = json.loads(
            (
                pathlib.Path(result.directory) / "dataset_profile.json"
            ).read_text()
        )
        assert "b" in plan["plan"]["dropped"]
