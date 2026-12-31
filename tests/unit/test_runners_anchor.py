"""A job process imports the supervisor's `scmle`, whatever its path says.

The process runner starts `python -m scmle.runners.entrypoint` in the job's
working directory. An inherited `PYTHONPATH` naming another `scmle` (a
stale checkout, an installed copy) would otherwise win over the code that
supervises the job, and the two would disagree on the spec and the store.
"""

import os
import pathlib

import pytest

from scmle.runners import base
from scmle.runners import spawn
from scmle.runtime import retry
from scmle.storage import objectstore

ROOT = pathlib.Path(__file__).resolve().parents[2]
# Exit status of the decoy package on import: not one the entrypoint uses.
DECOY_EXIT = 97
# Seconds the count job may take: the other process-runner tests use a 60 s
# job timeout for the same workload, and the guard allows twice that.
GUARD_SECONDS = 120


class TestRunnersAnchor:
    """The runners anchor tests."""

    @pytest.fixture
    def decoy(self, tmp_path):
        folder = tmp_path / "decoy" / "scmle"
        folder.mkdir(parents=True)
        (folder / "__init__.py").write_text(f"raise SystemExit({DECOY_EXIT})\n")
        return folder.parent

    def test_anchor_puts_this_scmle_first_on_the_path(self):
        environ = {"PYTHONPATH": os.pathsep.join(["/elsewhere", "", "/more"])}
        anchored = spawn.Process.anchor(environ)
        assert anchored["PYTHONPATH"].split(os.pathsep) == [
            str(spawn.SOURCE),
            "/elsewhere",
            "/more",
        ]
        assert environ["PYTHONPATH"] == os.pathsep.join(
            ["/elsewhere", "", "/more"]
        )
        assert spawn.Process.anchor({})["PYTHONPATH"] == str(spawn.SOURCE)
        assert (spawn.SOURCE / "scmle" / "runners" / "spawn.py").is_file()

    @pytest.mark.timeout(GUARD_SECONDS)
    def test_a_job_imports_the_supervisors_scmle_over_a_decoy(
        self, decoy, tmp_path, monkeypatch
    ):
        monkeypatch.setenv(
            "PYTHONPATH", os.pathsep.join([str(decoy), str(ROOT)])
        )
        work = tmp_path / "work"
        work.mkdir()
        runner = spawn.Process(
            objectstore.Disk(tmp_path / "store"),
            identity="arn:serve",
            workload="tests.support_jobs:count",
            directory=work,
            interval=0.02,
        )
        spec = base.Job(
            identifier="anchor-1",
            name="count",
            project={"steps": 2},
            identity="arn:train",
            retries=retry.Retries(
                attempts=1,
                base_delay_seconds=0.01,
                factor=1.0,
                max_delay_seconds=0.01,
            ),
            timeout=60.0,
        )
        manifest = runner.run(spec)
        assert [a.state for a in manifest.attempts] == ["succeeded"], [
            a.reason for a in manifest.attempts
        ]
