"""What an identification run copies into its claim file and report."""

import pandas
import pytest

from scmle.assurance.charter import causal
from scmle.assurance.ledger import budget
from scmle.causal.identification.run import adjustment
from scmle.causal.identification.run import analysis
from scmle.causal.identification.run import estimator

BUDGET = budget.Alpha.create(0.05, 0.1)


class Fixed(estimator.Estimator):
    """A fixed estimate on any rows; it stands in for backdoor_aipw."""

    name = "backdoor_aipw"
    gates = adjustment.Backdoor.gates

    def prepare(self):
        self.design = {"fixed": True}
        self.refusal = None

    def estimate(self, c, level):
        return estimator.Est(
            estimate=1.0, se=0.1, low=0.8, high=1.2, n=len(c), detail={"k": 1}
        )

    def controls(self, c, level):
        return []


class TestMutationAnalysis:
    """The mutation analysis tests."""

    @staticmethod
    def block(**changes):
        values = {
            "treatment": "t",
            "outcome": "y",
            "estimand": "ATE",
            "assumptions": (
                "unconfoundedness_given:a,b",
                "positivity",
                "no_interference",
            ),
            "strategies": ("backdoor_aipw",),
        }
        values.update(changes)
        return causal.Question(**values)

    @pytest.fixture(autouse=True)
    def fixed(self, monkeypatch):
        monkeypatch.setitem(
            estimator.Estimator.strategies, "backdoor_aipw", Fixed
        )

    def test_a_design_only_claim_is_identified(self):
        out = analysis.Identification(
            spec=self.block(), x="X", budget=BUDGET
        ).diagnose()

        assert out.documents["causal_claims.json"]["status"] == "identified"
        assert out.decision.status == "identified"

    def test_an_identification_reports_its_primary_alpha(self):
        c = pandas.DataFrame({"a": range(8)})

        out = analysis.Identification(
            spec=self.block(), x="X", budget=BUDGET
        ).identify(c, certified=())

        report = out.documents["identification_report.json"]
        assert report["alpha_primary"] == pytest.approx(0.04)

    def test_declared_subgroups_reach_the_claim_file(self):
        spec = self.block(
            subgroups=(causal.Subgroup(column="a", values=("0", "1")),)
        )
        c = pandas.DataFrame({"a": [0, 1] * 6})

        out = analysis.Identification(spec=spec, x="X", budget=BUDGET).identify(
            c, certified=()
        )

        claims = out.documents["causal_claims.json"]
        report = out.documents["identification_report.json"]
        assert (
            claims["subgroups"]["family_size"]
            == report["subgroups"]["family_size"]
        )
        assert claims["subgroups"]["rule"] == report["subgroups"]["rule"]
