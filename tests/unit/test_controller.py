"""The controller applies each inbox file once and keeps its limits."""

import json

import pytest

from scmle import cli
from scmle.governance import deployment_ledger
import scmle.operations.controller
import tests.simulation.world


class TestController:
    """The controller tests."""

    @pytest.fixture
    def world(self, tmp_path):
        return tests.simulation.world.World(
            tmp_path,
            tests.simulation.world.World.make_stream(batches=20, size=20),
        )

    def test_a_file_is_applied_once_whatever_it_is_called(self, world):
        world.deliver(0)
        controller = world.controller()
        first = controller.tick(world.inbox)
        assert (first.observed, first.matured) == (1, 20)
        again = world.controller().tick(world.inbox)
        assert (again.observed, again.matured) == (0, 0)
        copy = world.inbox / "batches" / "renamed.csv"
        copy.write_bytes((world.inbox / "batches" / "b0000.csv").read_bytes())
        assert world.controller().tick(world.inbox).observed == 0
        assert world.controller().loop.batch == 1

    def test_applying_is_journalled_as_intent_then_applied(self, world):
        world.deliver(0)
        controller = world.controller()
        controller.tick(world.inbox)
        phases = [
            (row["body"]["phase"], row["body"].get("what"))
            for row in controller.loop.ledger.rows
            if row["kind"] == deployment_ledger.CONTROLLER
        ]
        assert phases == [
            ("intent", "batch"),
            ("applied", "batch"),
            ("intent", "labels"),
            ("applied", "labels"),
            ("tick", None),
        ]

    def test_a_malformed_file_is_rejected_once_and_escalated(self, world):
        # Enforces docs/AUTONOMY.md:35.
        world.deliver(0, corrupt=True)
        world.deliver(1)
        controller = world.controller()
        result = controller.tick(world.inbox)
        assert result.rejected == ("b0000.csv",)
        assert result.observed == 1
        assert not controller.loop.halted
        questions = [e.question["action"] for e in controller.loop.survey()]
        assert questions.count("controller_input_rejected") == 1
        again = world.controller().tick(world.inbox)
        assert again.rejected == () and again.observed == 0
        assert len(world.controller().loop.ledger.rejected) == 1

    def test_an_unreadable_labels_file_is_rejected(self, world):
        world.deliver(0)
        (world.inbox / "labels" / "l0000.csv").write_text("no,header\n")
        (world.inbox / "labels" / "l0001.csv").write_text("")
        result = world.controller().tick(world.inbox)
        assert sorted(result.rejected) == ["l0000.csv", "l0001.csv"]
        assert result.observed == 1

    def test_no_new_data_opens_one_escalation(self, world):
        policy = scmle.operations.controller.Limits(idle=2)
        controller = world.controller(policy=policy)
        controller.tick(world.inbox)
        assert not controller.loop.survey()
        controller.tick(world.inbox)
        controller.tick(world.inbox)
        actions = [e.question["action"] for e in controller.loop.survey()]
        assert actions == ["controller_no_new_data"]

    def test_labels_that_never_arrive_open_one_escalation(self, world):
        policy = scmle.operations.controller.Limits(unlabelled=2)
        controller = world.controller(policy=policy)
        for index in range(4):
            world.deliver(index, labels=False)
            controller.tick(world.inbox)
        actions = [e.question["action"] for e in controller.loop.survey()]
        assert actions == ["controller_labels_not_arriving"]

    def test_a_halted_loop_is_left_alone(self, world):
        world.deliver(0)
        controller = world.controller()
        controller.loop.suspend("operator_halt", {"reason": "test"})
        controller.loop.save()
        result = world.controller().tick(world.inbox)
        assert result.status == scmle.operations.controller.HALTED
        assert result.observed == 0
        assert world.controller().loop.batch == 0

    def test_a_state_that_trails_the_ledger_halts_instead_of_guessing(
        self, world
    ):
        world.deliver(0)
        controller = world.controller()
        controller.tick(world.inbox)
        controller.loop.ledger.commit(
            deployment_ledger.CONTROLLER, {"phase": deployment_ledger.TICK}
        )
        world.deliver(1)
        result = world.controller().tick(world.inbox)
        assert result.status == scmle.operations.controller.HALTED
        assert result.observed == 0
        assert len(world.controller().loop.ledger.consumed) == 2

    def test_the_policy_needs_positive_limits(self):
        with pytest.raises(ValueError):
            scmle.operations.controller.Limits(idle=0)
        with pytest.raises(ValueError):
            scmle.operations.controller.Limits(unlabelled=0)

    def test_the_tick_report_is_json_ready(self, world):
        world.deliver(0)
        report = world.controller().tick(world.inbox).encode()
        assert json.loads(json.dumps(report)) == report
        assert report["status"] in {"ok", "insufficient_labels"}

    # -------------------------------------------------------------------- CLI

    @staticmethod
    def run(*arguments):
        return cli.Registry.main([str(a) for a in arguments])

    def test_the_operate_command_ticks_grants_revokes_and_halts(
        self, world, tmp_path, capsys
    ):
        world.deliver(0)
        keys = tmp_path / "keys.json"
        keys.write_text(json.dumps(tests.simulation.world.KEYS))
        assert (
            self.run(
                "operate",
                "tick",
                world.deploy,
                "--inbox",
                world.inbox,
                "--keys-file",
                keys,
            )
            == 0
        )
        tick = json.loads(capsys.readouterr().out)
        assert tick["observed"] == 1

        envelope = tmp_path / "envelope.json"
        envelope.write_text(
            json.dumps(tests.simulation.world.World.envelope(limit=2).encode())
        )
        key = tmp_path / "person.key"
        key.write_text(tests.simulation.world.PERSON_KEY)
        assert (
            self.run(
                "operate",
                "grant",
                world.deploy,
                "--envelope",
                envelope,
                "--key-file",
                key,
            )
            == 0
        )
        assert json.loads(capsys.readouterr().out) == {
            "e1": {"train_challenger": 2}
        }
        stranger = tmp_path / "stranger.key"
        stranger.write_text("stranger")
        assert (
            self.run(
                "operate",
                "grant",
                world.deploy,
                "--envelope",
                envelope,
                "--key-file",
                stranger,
            )
            != 0
        )

        assert self.run("operate", "status", world.deploy) == 0
        status = json.loads(capsys.readouterr().out)
        assert status["applied"] == 2 and status["halted"] is False
        assert status["envelopes"] == {"e1": {"train_challenger": 2}}

        assert (
            self.run(
                "operate", "revoke", world.deploy, "e1", "--reason", "done"
            )
            == 0
        )
        assert json.loads(capsys.readouterr().out) == {"e1": {}}
        assert (
            self.run(
                "operate", "revoke", world.deploy, "e1", "--reason", "again"
            )
            != 0
        )

        assert (
            self.run("operate", "halt", world.deploy, "--reason", "drill") == 0
        )
        assert json.loads(capsys.readouterr().out)["halted"] is True

    def test_a_missing_deployment_is_a_clean_error(self, tmp_path):
        assert self.run("operate", "status", tmp_path / "nothing") != 0

    def test_a_missing_key_file_is_a_config_error_not_a_defect(
        self, world, tmp_path
    ):
        envelope = tmp_path / "envelope.json"
        envelope.write_text(
            json.dumps(tests.simulation.world.World.envelope().encode())
        )
        missing = tmp_path / "person.key"
        code = self.run(
            "operate",
            "grant",
            world.deploy,
            "--envelope",
            envelope,
            "--key-file",
            missing,
        )
        assert code == cli.EXIT_FAILED
