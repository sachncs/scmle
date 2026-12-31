"""The whole local demo runs natively, including the rollback drill."""

import json
import pathlib

import pytest
import yaml

from scmle.rehearsal import demo
from scmle.rehearsal.demo import fixture
from scmle.serving import runtime
from tests import budget

ROOT = pathlib.Path(__file__).resolve().parents[2]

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
# stderr to an end that never came). On a loaded machine every step after a
# budget runs slower, so the guard grows with the load (`tests.budget`): a
# load average of 75 on 12 cores once timed the demo out at 1532 s while it
# was still training, not hung. Under that load preparation alone can
# outlast the 300 s budget and the demo is refused with the smallest budget
# that fits; `tests.budget.attempt` then checks the refusal and runs the demo
# once more with room above it, inside the same guard.
DEMO_SECONDS = budget.Budget.stretch(1.5 * BOUNDED_SECONDS)


class TestLocalDemo:
    """The local demo tests."""

    @staticmethod
    def stopped(transcript):
        """The error that stopped the demo, read for a budget refusal, or None."""
        for step in transcript.steps:
            if step.name == "demo stopped":
                return str(step.detail.get("error", ""))
        return None

    @pytest.mark.timeout(DEMO_SECONDS)
    def test_the_native_demo_passes_every_step(
        self, tmp_path, capsys, monkeypatch
    ):
        # Enforces docs/LOCAL.md:33.
        # Enforces website/src/pages/docs/local.astro:37.
        def train(seconds):
            monkeypatch.setitem(fixture.FAST_OPTIONS, "budget", seconds)
            return demo.Run(workdir=tmp_path / f"demo-{seconds}").perform()

        transcript, ignored = budget.Budget.attempt(
            train, fixture.FAST_OPTIONS["budget"], self.stopped
        )
        capsys.readouterr()
        names = [step.name for step in transcript.steps]

        assert transcript.passed, json.dumps(transcript.encode(), default=str)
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


class TestCompose:
    """The Compose model services get the time they need to stop."""

    def test_the_model_services_wait_out_the_linger_and_the_drain(self):
        text = (ROOT / "compose.yaml").read_text(encoding="utf-8")
        services = yaml.safe_load(text)["services"]

        for name in ("api", "golden-api"):
            grace = services[name]["stop_grace_period"]
            assert grace.endswith("s"), grace
            assert float(grace.removesuffix("s")) >= runtime.GRACE
