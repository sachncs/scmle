"""A charter run writes the descriptive framing link report."""

import json
import pathlib

from tests.integration.test_charter_run import CharterRun


class TestFramingCharterRun:
    """The framing charter run tests."""

    def test_a_charter_run_writes_a_descriptive_framing_link(
        self, binary_frame, tmp_path
    ):
        # Enforces docs/ARTIFACTS.md:51.
        result = CharterRun.run(
            binary_frame, tmp_path, CharterRun.inscribe(tmp_path)
        )
        folder = pathlib.Path(result.directory)

        link = json.loads((folder / "framing_link.json").read_text())
        assert link["gating"] is False
        assert set(link["fields"]) == {"target", "prediction_moment", "unit"}
        for field in link["fields"].values():
            assert field["status"] in {"resolved", "unresolved"}
        done = CharterRun.event(result.directory, "framing.completed")["data"]
        assert set(done) == set(link["fields"])

    def test_a_run_without_a_charter_has_no_framing_link(
        self, binary_frame, tmp_path
    ):
        result = CharterRun.run(binary_frame, tmp_path)

        assert not (
            pathlib.Path(result.directory) / "framing_link.json"
        ).exists()
