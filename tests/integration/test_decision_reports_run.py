"""A charter run with a decision block writes the decision report files."""

from fractions import Fraction
import json
import pathlib

import numpy
import pandas
import support

from scmle.assurance.charter import sealing
import scmle.assurance.charter.decision
from scmle.assurance.framing import costs
from scmle.decision import rollout
from tests.unit.test_charter_contracts import CharterContracts

KEY = "decision-reports-key"


class DecisionReportsRun:
    """Fixtures and helpers the decision reports run tests share."""

    @staticmethod
    def frame():
        rng = numpy.random.default_rng(0)
        rows = 600
        x = rng.normal(size=rows)
        table = pandas.DataFrame(
            {
                "x": x,
                "z": rng.normal(size=rows),
                "grp": rng.choice(["a", "b"], rows),
                "treat": (rng.random(rows) < 0.5).astype(float),
                "prop": numpy.full(rows, 0.5),
            }
        )
        table["y"] = (x + rng.normal(scale=0.7, size=rows) > 0).astype(int)
        return table

    @staticmethod
    def charter_file(tmp_path, plan=True, uncertainty=None):
        human = (costs.Basis.HUMAN,) * 4
        model = costs.Tariff(
            c_00=0.0,
            c_01=2.0,
            c_10=1.0,
            c_11=0.0,
            low=0.05,
            high=0.9,
            sources=human,
            basis=costs.Basis.HUMAN,
        )
        rollout_plan = scmle.assurance.charter.decision.Experiment(
            unit="user",
            primary="conv",
            assignment=0.5,
            delta=0.05,
            tolerance=0.02,
            limit=400,
            promotion=Fraction(1, 20),
            rollback=Fraction(1, 20),
        )
        layer = scmle.assurance.charter.decision.Layer(
            model=scmle.assurance.charter.decision.Policy(unit="EUR per case"),
            fairness=(
                scmle.assurance.charter.decision.Constraint(
                    attribute="grp",
                    criterion="demographic_parity",
                    gap=0.4,
                    mechanism="reweighing",
                    minimum=20,
                ),
            ),
            rollout=rollout_plan if plan else None,
        )
        path = tmp_path / "charter.json"
        sealing.File(path=path).inscribe(
            CharterContracts.make_charter(
                effect=0.5,
                quota=3,
                costs=model,
                decision=layer,
                uncertainty=uncertainty,
            ),
            signing_key=KEY,
        )
        return path

    @staticmethod
    def run(tmp_path, **kwargs):
        return support.make_project(
            DecisionReportsRun.frame(),
            "y",
            budget=300,
            directory=tmp_path / "out",
            charter=DecisionReportsRun.charter_file(
                tmp_path,
                kwargs.pop("plan", True),
                kwargs.pop("uncertainty", None),
            ),
            **kwargs,
        ).run()


class TestDecisionReportsRun:
    """The decision reports run tests."""

    @staticmethod
    def read(result, name):
        return json.loads((pathlib.Path(result.directory) / name).read_text())

    def test_the_decision_files_are_written_with_a_randomized_log(
        self, tmp_path
    ):
        # Enforces docs/API_STABILITY.md:138.
        # Enforces docs/ARTIFACTS.md:79.
        # Enforces docs/ARTIFACTS.md:82.
        # Enforces website/src/pages/docs/api-stability.astro:46.
        # Enforces website/src/pages/docs/artifacts.astro:35.
        # Enforces website/src/pages/docs/cli.astro:35.
        result = DecisionReportsRun.run(
            tmp_path, action="treat", propensity="prop"
        )
        folder = pathlib.Path(result.directory)

        value = self.read(result, "policy_value.json")
        assert value["status"] == "issued" and value["rows"] > 0
        report = self.read(result, "decision_report.json")
        assert report["fairness"][0]["attribute"] == "grp"
        assert report["policy_value"]["file"] == "policy_value.json"
        assert report["rollout"]["ran"] is False
        design = self.read(result, "rollout_design.json")
        assert design["plan_hash"] == report["rollout"]["plan_hash"]
        log = rollout.Journal.read(folder / "rollout_decisions.jsonl")
        assert log.verify() and len(log.rows) == 1
        profile = self.read(result, "dataset_profile.json")["plan"]
        assert "prop" not in profile["numeric"] + profile["categorical"]

    def test_without_a_log_the_value_is_not_assessable_and_no_plan_no_design(
        self,
        tmp_path,
    ):
        # Enforces docs/ARTIFACTS.md:79 and docs/ARTIFACTS.md:82.
        # Enforces website/src/pages/docs/artifacts.astro:35.
        result = DecisionReportsRun.run(tmp_path, plan=False)
        folder = pathlib.Path(result.directory)

        assert (
            self.read(result, "policy_value.json")["status"] == "not_assessable"
        )
        assert not (folder / "rollout_design.json").exists()
        assert not (folder / "rollout_decisions.jsonl").exists()
        assert self.read(result, "decision_report.json")["rollout"] is None

    def test_the_four_decision_files_are_registered_and_verified(
        self, tmp_path
    ):
        # Enforces docs/ARTIFACTS.md:80.
        # Enforces website/src/pages/docs/artifacts.astro:34.
        from scmle.artifacts import claims_audit

        result = DecisionReportsRun.run(
            tmp_path, action="treat", propensity="prop"
        )
        folder = pathlib.Path(result.directory)

        assert (
            self.read(result, "decision_threshold.json")["threshold"]
            is not None
        )
        assert self.read(result, "net_benefit.json")["rule_hash"]
        found = {
            f.name: f
            for f in claims_audit.Audit(folder).verify().findings
            if f.name.startswith("decision files")
        }
        assert (
            found["decision files: hashes match the custody log"].status
            == "pass"
        )
        (folder / "policy_value.json").write_text("{}", encoding="utf-8")
        after = claims_audit.Audit(folder).verify()
        assert not after.ok
        assert any(
            "policy_value.json" in f.detail
            for f in after.findings
            if f.status == "fail"
        )
