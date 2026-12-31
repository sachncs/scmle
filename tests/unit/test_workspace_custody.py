"""A new run never takes the id of a run whose custody record remains."""

import pathlib

import pytest

from scmle.artifacts import store


class TestWorkspaceCustody:
    """The workspace custody tests."""

    @pytest.mark.parametrize("suffix", [".jsonl", ".head"])
    def test_create_skips_a_run_id_with_a_custody_record(
        self, tmp_path, suffix
    ):
        first = store.Workspace.create(tmp_path)
        custody = tmp_path / "custody"
        custody.mkdir()
        (custody / f"{first.run}{suffix}").write_text("", encoding="utf-8")
        # The run directory is deleted, but its custody record stays.
        first.directory.rmdir()
        second = store.Workspace.create(tmp_path)
        assert second.run != first.run
        assert pathlib.Path(second.directory).is_dir()
        assert not first.directory.exists()
