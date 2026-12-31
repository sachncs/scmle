"""A demo service that never becomes ready fails fast with its own reason.

In the full suite on 68dbe98a two spawned services stayed alive, listening,
with `/readyz` at 503: the suite ran from a snapshot of the code while the
child `serve.py` imported the editable install's (different) `scmle`, so the
bundle the snapshot wrote did not load. A service whose load fails stays
alive and unready by design (`scmle.serving.runtime`). `stages.Live.serve`
then waited out the whole readiness timeout and `client.Child.unready` read
the live process's stderr to its end, which never comes: the test hung until
the servers were killed by hand. A corrupted bundle reproduces the same state
without the snapshot.
"""

import pathlib
import time

import pytest

from scmle.artifacts import bundle
from scmle.contracts import errors
from scmle.deploy import packaging
from scmle.deploy import parity
from scmle.rehearsal.demo import fixture
from scmle.rehearsal.demo import stages

ROOT = pathlib.Path(__file__).resolve().parents[2]
GOLDEN = ROOT / "deploy" / "local" / "golden"
# Launch to a 200 at `/readyz` of the golden service: 10 runs on a 12-core
# arm64 Mac shared with other agents, at 1-minute load average 64 to 72,
# took 1.24 s to 1.27 s (the maximum is used). It was not measured on an
# idle machine. The worst load average seen while these tests ran was 150,
# so the time is scaled once, by 150 / 64, as if every runnable thread
# shared the cores evenly. A failed load is reported at `/readyz` as soon
# as the load ends, and `client.Child.halt` waits at most 15 s for a
# terminated service. Twice their sum is the longest a never-ready service may hold
# `stages.Live.serve`.
STARTUP_SECONDS = 1.27
MEASURED_LOAD = 64.0
WORST_LOAD = 150.0
HALT_SECONDS = 15.0
FAILFAST_SECONDS = 2 * (
    STARTUP_SECONDS * WORST_LOAD / MEASURED_LOAD + HALT_SECONDS
)
# The hang guard: the readiness timeout the client may still wait out, plus
# the fail-fast bound, so a regression fails here instead of hanging.
GUARD_SECONDS = int(fixture.READY_TIMEOUT_SECONDS + FAILFAST_SECONDS)


class TestServingUnready:
    """The serving unready tests."""

    @pytest.fixture
    def corrupted(self, tmp_path):
        golden = parity.Model(spec=parity.Goldens.load(GOLDEN).spec).handwrite()
        folder = packaging.Service.scaffold(
            golden, tmp_path / "service", key=fixture.DEMO_SIGNING_KEY
        )
        with (folder / "model" / bundle.MODEL_FILE).open("ab") as handle:
            handle.write(b"tampered")
        return folder

    @pytest.mark.timeout(GUARD_SECONDS)
    def test_serve_fails_fast_with_the_reason_of_a_service_never_ready(
        self, corrupted
    ):
        live = stages.Live(workdir=corrupted.parent)
        log = live.transcript
        processes = live.children
        started = time.monotonic()
        try:
            with pytest.raises(errors.ArtifactError) as caught:
                live.serve(corrupted)
        finally:
            for item in processes:
                item.halt()
        elapsed = time.monotonic() - started
        assert elapsed < FAILFAST_SECONDS, (
            f"a never-ready service held serve for {elapsed:.1f} s"
        )
        assert "checksum mismatch" in str(caught.value)
        assert log.steps[0].ok is False
        assert all(item.process.poll() is not None for item in processes)
