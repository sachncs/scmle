import json

import numpy
import pandas
import pytest

from scmle import cli
from scmle.governance import deployment_ledger
from scmle.governance.loop import cycle
from scmle.governance.loop import terms

KEY = "person-key"


class TestLoopCli:
    """The loop cli tests."""

    @staticmethod
    def run(*arguments):
        return cli.Registry.main([str(a) for a in arguments])

    @staticmethod
    def policy_file(tmp_path):
        policy = terms.Preregistration(
            reference=0.1,
            tolerance=0.05,
            target=0.6,
            tau=0.5,
            matured=5,
            maturity=0,
            scope="m:s",
        )
        path = tmp_path / "policy.json"
        path.write_text(json.dumps(policy.encode()))
        return path

    def test_the_cli_runs_a_batch_through_step_and_a_reply(
        self, tmp_path, capsys
    ):
        deploy = tmp_path / "deploy"
        assert (
            self.run(
                "loop",
                "init",
                deploy,
                "--policy",
                self.policy_file(tmp_path),
                "--charter-hash",
                "a" * 64,
            )
            == 0
        )
        batch = pandas.DataFrame(
            {
                "case_id": [f"c{i}" for i in range(20)],
                "prediction": numpy.zeros(20),
                "decision": ["approve"] * 20,
            }
        )
        batch.to_csv(tmp_path / "batch.csv", index=False)
        capsys.readouterr()
        assert (
            self.run(
                "loop", "observe", deploy, "--batch", tmp_path / "batch.csv"
            )
            == 0
        )
        assert json.loads(capsys.readouterr().out)["routing"] == {
            "answered": 20
        }
        pandas.DataFrame(
            {"case_id": batch["case_id"], "loss": numpy.zeros(20)}
        ).to_csv(tmp_path / "labels.csv", index=False)
        assert (
            self.run(
                "loop", "mature", deploy, "--labels", tmp_path / "labels.csv"
            )
            == 0
        )
        assert json.loads(capsys.readouterr().out)["matched"] == 20
        assert self.run("loop", "step", deploy) == 0
        assert json.loads(capsys.readouterr().out)["status"] == "ok"
        assert self.run("loop", "verify", deploy) == 0
        assert json.loads(capsys.readouterr().out)["ok"] is True

        resumed = cycle.Loop.resume(deploy)
        resumed.escalate("needs_a_person", {"why": "test"})
        capsys.readouterr()
        assert self.run("loop", "pending", deploy) == 0
        pending = json.loads(capsys.readouterr().out)
        assert [p["question"]["action"] for p in pending] == ["needs_a_person"]
        answer = deployment_ledger.Attestation.create(
            KEY,
            escalation=pending[0]["id"],
            digests={"question": pending[0]["question_hash"]},
            decision="approve",
            statement="ok",
            evidence="ticket",
            role="owner",
            attestor="P",
            date="2020-01-01",
            scope="m:s",
            expires="2099-01-01",
        )
        (tmp_path / "answer.json").write_text(json.dumps(answer.encode()))
        (tmp_path / "key.txt").write_text(KEY)
        assert (
            self.run(
                "loop",
                "reply",
                deploy,
                pending[0]["id"],
                "--attestation",
                tmp_path / "answer.json",
                "--key-file",
                tmp_path / "key.txt",
            )
            == 0
        )
        assert json.loads(capsys.readouterr().out)["tier"] == "attested"
        assert self.run("loop", "pending", deploy) == 0
        assert json.loads(capsys.readouterr().out) == []

    def test_a_refused_reply_and_a_broken_ledger_fail(self, tmp_path, capsys):
        deploy = tmp_path / "deploy"
        self.run(
            "loop",
            "init",
            deploy,
            "--policy",
            self.policy_file(tmp_path),
            "--charter-hash",
            "a" * 64,
        )
        cycle.Loop.resume(deploy).escalate("needs_a_person", {})
        answer = deployment_ledger.Attestation.create(
            KEY,
            escalation="esc-1",
            digests={"question": "0" * 64},
            decision="approve",
            statement="ok",
            evidence="t",
            role="r",
            attestor="n",
            date="2020-01-01",
            scope="m:s",
            expires="2099-01-01",
        )
        (tmp_path / "a.json").write_text(json.dumps(answer.encode()))
        (tmp_path / "k.txt").write_text(KEY)
        code = self.run(
            "loop",
            "reply",
            deploy,
            "esc-1",
            "--attestation",
            tmp_path / "a.json",
            "--key-file",
            tmp_path / "k.txt",
        )
        assert code == 1
        path = deploy / deployment_ledger.FILE_NAME
        lines = path.read_text().splitlines()
        path.write_text("\n".join([lines[0], lines[0], *lines[1:]]) + "\n")
        assert self.run("loop", "verify", deploy) == 1

    def test_a_policy_file_needs_only_the_reference_risk(self):
        policy = terms.Preregistration.decode({"reference": 0.1})
        assert policy.critical == ()
        assert policy.reference == 0.1
        with pytest.raises(TypeError, match="reference_risk"):
            terms.Preregistration.decode({"reference_risk": 0.1})
