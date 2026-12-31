"""A charter with a decision layer chooses the threshold from its cost model."""

import json
import pathlib

import support

from scmle.assurance.charter import sealing
import scmle.assurance.charter.decision
from scmle.assurance.framing import costs
from tests.unit.test_charter_contracts import CharterContracts

KEY = "decision-key"


class TestCharterDecisionRun:
    """The charter decision run tests."""

    @staticmethod
    def charter_with_costs(tmp_path, c_fp=1.0, c_fn=2.0):
        human = (costs.Basis.HUMAN,) * 4
        model = costs.Tariff(
            c_00=0.0,
            c_01=c_fn,
            c_10=c_fp,
            c_11=0.0,
            low=0.05,
            high=0.9,
            sources=human,
            basis=costs.Basis.HUMAN,
        )
        layer = scmle.assurance.charter.decision.Layer(
            model=scmle.assurance.charter.decision.Policy(unit="EUR per case")
        )
        path = tmp_path / "charter.json"
        sealing.File(path=path).inscribe(
            CharterContracts.make_charter(
                effect=0.5, quota=3, costs=model, decision=layer
            ),
            signing_key=KEY,
        )
        return path, model

    @staticmethod
    def evaluation(result):
        folder = pathlib.Path(result.directory)
        for name in ("evaluation.json", "diagnostics/evaluation.json"):
            if (folder / name).exists():
                return json.loads((folder / name).read_text())
        for candidate in folder.rglob("*.json"):
            data = json.loads(candidate.read_text())
            if isinstance(data, dict) and "decision" in data and "rows" in data:
                return data
        raise AssertionError("no evaluation artifact found")

    def test_the_charter_cost_model_sets_the_threshold(
        self, binary_frame, tmp_path
    ):
        # Enforces docs/API_STABILITY.md:190.
        # Enforces docs/API_STABILITY.md:190.
        # Enforces docs/ARTIFACTS.md:50.
        # Enforces website/src/pages/docs/api-stability.astro:74.
        # Enforces website/src/pages/docs/artifacts.astro:33.
        # Enforces website/src/pages/docs/causal-decision.astro:69.
        path, model = self.charter_with_costs(tmp_path)
        result = support.make_project(
            binary_frame,
            "y",
            budget=300,
            directory=tmp_path / "out",
            charter=path,
        ).run()
        document = self.evaluation(result)
        decision = document["decision"]
        assert decision["objective"] == "chartered_cost"
        assert decision["cost_model_hash"] == model.digest
        detail = decision["f11"]
        assert detail["path"] in ("bayes", "recalibrated", "grid")
        assert detail["rule_hash"]
        if detail["path"] == "bayes":
            assert abs(decision["threshold"] - model.threshold) < 1e-12
        benefit = document["benefit"]
        assert benefit["claim"] in ("useful", "not_useful_in_range")
        assert benefit["rule_hash"] == detail["rule_hash"]
        assert benefit["tier"] in ("attested", "unverified")
        assert benefit["replicates"] >= 500
        assert benefit["thresholds"][0] == model.low

    def test_a_run_without_a_decision_layer_has_no_net_benefit(
        self, binary_frame, tmp_path
    ):
        # Enforces docs/API_STABILITY.md:187 and docs/API_STABILITY.md:190.
        result = support.make_project(
            binary_frame, "y", budget=300, directory=tmp_path / "out"
        ).run()
        assert self.evaluation(result)["benefit"] is None
