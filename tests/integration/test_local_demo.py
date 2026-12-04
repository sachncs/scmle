"""The whole local demo runs natively, including the rollback drill."""

import json

import pytest

from scmle.rehearsal import demo
from scmle.rehearsal.demo import fixture

# The demo trains twice (the good model and the bad release), each held to
# the fixture's time budget; it serves twice under production rules, each
# allowed the client's readiness timeout and up to 30 s to halt; the two
# damaged copies get a 30 s readiness deadline and a halt each.
TRAININGS = 2
SERVED = 2
DAMAGED = 2
HALT_SECONDS = 30.0
TAMPER_SECONDS = 30.0
BOUNDED_SECONDS = (
    TRAININGS * fixture.FAST_OPTIONS["budget"]
    + SERVED * (fixture.READY_TIMEOUT_SECONDS + HALT_SECONDS)
    + DAMAGED * (TAMPER_SECONDS + HALT_SECONDS)
)
# A cooperative budget lets the step started inside it finish, and the
# requests, packaging and rollback drill come on top: half again as long
# covers them. Past it the demo is hung, and the test fails instead of
# holding the suite (the client once read a live, never-ready service's
# stderr to an end that never came).
DEMO_SECONDS = int(1.5 * BOUNDED_SECONDS)


@pytest.mark.timeout(DEMO_SECONDS)
def test_the_native_demo_passes_every_step(tmp_path, capsys):
    # Enforces docs/LOCAL.md:33.
    # Enforces website/src/pages/docs/local.astro:37.
    transcript = demo.run(tmp_path / "demo")
    capsys.readouterr()
    names = [step.name for step in transcript.steps]

    assert transcript.passed, json.dumps(transcript.to_dict(), default=str)
    assert names == [
        "train and evaluate",
        "register and package",
        "object store round trip",
        "serve under production rules",
        "predict (online and batch)",
        "golden-record parity",
        "corrupted and unsigned bundles never become ready",
        "monitor and rollback drill",
        "measure and ship metrics",
    ]
    drill = next(
        step for step in transcript.steps if step.name.startswith("monitor")
    )
    assert drill.detail["champion_before_rollback"] == 2
    assert drill.detail["champion_after_rollback"] == 1
    assert drill.detail["monitor_recommendation"] == "retrain"
