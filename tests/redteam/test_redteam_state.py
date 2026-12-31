"""Each C8 attempt keeps the scmle state directory in its own folder.

The confirmation register and the custody rollback counters live in the
per-user state directory. Shared between attempts, a charter one attempt
confirmed is already spent for the next, which is then stopped by
`confirm.single_use` before it reaches the control it attacks.
"""

import os
import pathlib

from benchmarks.evidence import bypass
from scmle.assurance.ledger import usage


class TestRedteamState:
    """The redteam state tests."""

    def test_an_attempt_runs_with_a_state_folder_of_its_own(self, monkeypatch):
        seen = []

        def classify(attempt, lab, sites):
            seen.append((pathlib.Path(os.environ[usage.STATE]), lab.folder))
            return {"name": attempt.name}

        monkeypatch.setenv(usage.STATE, "/the/caller/state")
        monkeypatch.setattr(bypass, "classify", classify)
        name = min(bypass.ATTEMPTS)
        bypass.execute(name, None)
        bypass.execute(name, None)
        (first, lab), (second, other) = seen
        assert first.is_relative_to(lab)
        assert second.is_relative_to(other)
        assert first != second
        assert os.environ[usage.STATE] == "/the/caller/state"

    def test_the_cli_passes_only_the_state_folder_on(
        self, monkeypatch, tmp_path
    ):
        monkeypatch.setenv(usage.STATE, str(tmp_path / "state"))
        monkeypatch.setenv("SCMLE_SIGNING_KEY", "a key the CLI must not see")
        found = {}

        def run(command, **options):
            found.update(options["env"])
            raise bypass.subprocess.TimeoutExpired(command, 0)

        monkeypatch.setattr(bypass.subprocess, "run", run)
        bypass.cli(["--help"])
        assert found[usage.STATE] == str(tmp_path / "state")
        assert "SCMLE_SIGNING_KEY" not in found
