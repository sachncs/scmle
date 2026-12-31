"""The controller against a seeded world whose loop certificate is stale.

Since C1 an L1 alarm retrains only when `loop_certificates.json` holds
current, passing gates H1 and H2 measured under the loop's settings. Here the
certificate folder holds a store whose gates record no method hash, as the
shipped store did when C1 landed. The alarm must still be raised and asked
about, and nothing may be trained or spent from the envelope.
"""

import json
import shutil

import pytest

import scmle.certificates
from scmle.governance import deployment_ledger
from scmle.governance.loop import warrant
import tests.simulation.world


class Trainer:
    """A retrain hook that counts its calls."""

    def __init__(self):
        self.calls = 0

    def __call__(self):
        self.calls += 1
        return "challenger-1"


class TestLoopStale:
    """The loop stale tests."""

    @pytest.fixture(name="stale")
    def fixture_stale(self, tmp_path, monkeypatch):
        """Shipped stores, with a loop store whose gates have no method hash."""
        folder = tmp_path / "stale"
        shutil.copytree(scmle.certificates.DIRECTORY, folder)
        monkeypatch.setattr(scmle.certificates, "DIRECTORY", folder)
        policy = tests.simulation.world.World.make_policy()
        document = {
            "version": 1,
            "charter_inputs": {
                stored: getattr(policy, field)
                for stored, field in warrant.SETTINGS.items()
            },
            "gates": {
                key: {"code_hash": "c" * 64, "passed": True}
                for key in warrant.GATES
            },
        }
        (folder / warrant.STORE).write_text(
            json.dumps(document), encoding="utf-8"
        )
        return folder

    @pytest.mark.usefixtures("stale")
    def test_a_stale_certificate_alarms_and_asks_but_trains_nothing(
        self, tmp_path
    ):
        stream = tests.simulation.world.World.make_stream(
            kind="abrupt", batches=80, change=30, delta=0.25, seed=4
        )
        world = tests.simulation.world.World(tmp_path, stream)
        trainer = Trainer()
        controller = world.controller(retrain=trainer)
        controller.envelopes.grant(
            tests.simulation.world.World.envelope(limit=1)
        )
        for index in range(80):
            world.deliver(index)
            controller.tick(world.inbox)
        ledger = deployment_ledger.Ledger.load(
            world.deploy / deployment_ledger.FILE_NAME
        )
        alarms = [
            row
            for row in tests.simulation.world.World.kinds(
                ledger, deployment_ledger.ALARM
            )
            if row["body"]["rule"] == "L1"
        ]
        assert alarms
        assert trainer.calls == 0
        assert not tests.simulation.world.World.kinds(
            ledger, deployment_ledger.RETRAIN
        )
        assert not tests.simulation.world.World.kinds(
            ledger, deployment_ledger.ENVELOPE_USED
        )
        assert controller.envelopes.remaining("e1") == {"train_challenger": 1}
        questions = [
            entry.question
            for entry in controller.loop.survey()
            if entry.question["action"] == "l1_alarm_investigate"
        ]
        assert questions
        assert "stale" in str(questions[0])
        assert world.controller().loop.recheck()
