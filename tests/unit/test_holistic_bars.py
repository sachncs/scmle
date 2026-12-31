"""Tests for the rules a release gate holds verdicts to (`bars`)."""

import pytest

from scmle.contracts import tasks
from scmle.evaluation.holistic import bars
from scmle.evaluation.holistic import gates
from scmle.evaluation.holistic import matrix
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict

# The G1 AUC bar and the TPR bar the membership probe states it with.
LEAK = verdict.Ceiling(name="leak", value=0.60)


class Kit:
    """Builds verdicts and the matrices the gates read."""

    def make(self, code: str, **changes: object) -> verdict.Verdict:
        fields = {
            "status": verdict.Status.PASS,
            "ids": (code,),
            "axis": verdict.Axis.PRIVACY,
            "cost": verdict.Cost.CHEAP,
            "statistic": 0.05,
            "low": 0.01,
            "high": 0.09,
        }
        fields.update(changes)
        return verdict.Verdict(**fields)

    def table(
        self, monkeypatch, recorded: dict[str, verdict.Verdict]
    ) -> matrix.Matrix:
        monkeypatch.setattr(probe.Probe, "registry", {})
        need = matrix.Requirement(task=tasks.Task.BINARY, needs={})
        return matrix.Matrix.build(
            recorded, task=tasks.Task.BINARY, requirement=need
        )

    def point(self, low: float, high: float) -> dict[str, object]:
        return {
            "tpr": {
                "fpr": probe.FPR,
                "achieved": probe.FPR,
                "estimate": (low + high) / 2.0,
                "low": low,
                "high": high,
            }
        }


class TestBound(Kit):
    @pytest.mark.parametrize("statistic", [0.12, 0.05])
    def test_a_truncated_point_estimate_is_unread(self, statistic):
        rule = bars.Bound(
            code="C1", threshold=verdict.Ceiling(name="parity", value=0.10)
        )
        partial = self.make(
            "C1",
            status=verdict.Status.TRUNCATED,
            statistic=statistic,
            low=None,
            high=None,
        )
        assert rule.breached(partial) is None

    def test_a_truncated_interval_is_still_read(self):
        rule = bars.Bound(
            code="C1", threshold=verdict.Ceiling(name="parity", value=0.10)
        )
        partial = self.make(
            "C1", status=verdict.Status.TRUNCATED, low=0.15, high=0.25
        )
        assert rule.breached(partial) is True

    def test_an_exact_check_reads_its_statistic(self):
        rule = bars.Bound(
            code="H1", threshold=verdict.Ceiling(name="tolerance", value=0.01)
        )
        exact = self.make("H1", statistic=0.5, low=None, high=None)
        assert rule.breached(exact) is True

    def test_fairness_gate_does_not_decide_on_a_truncated_estimate(
        self, monkeypatch
    ):
        partial = self.make(
            "C1",
            axis=verdict.Axis.FAIRNESS,
            status=verdict.Status.TRUNCATED,
            statistic=0.12,
            low=None,
            high=None,
        )
        found = gates.Fairness().examine(
            self.table(monkeypatch, {"parity": partial})
        )
        assert found.status is verdict.Status.UNASSESSABLE
        assert not found.blocking


class TestPrivacy(Kit):
    def test_a_g1_failure_on_its_tpr_breaches_the_gate(self, monkeypatch):
        # membership.Attack.conclude: the AUC passes [0.52, 0.58], the TPR
        # at 1% FPR [0.15, 0.25] is above 10 x 0.01, so G1 states the TPR.
        failed = self.make(
            "G1",
            status=verdict.Status.FAIL,
            statistic=0.2,
            low=0.15,
            high=0.25,
            threshold=verdict.Ceiling(name="tpr", value=0.1),
            detail={**self.point(0.15, 0.25), "auc": 0.55},
        )
        recorded = {
            "membership": failed,
            "quantile": self.make("G6", low=0.0, high=0.02),
        }
        found = gates.Privacy().examine(self.table(monkeypatch, recorded))
        assert found.status is verdict.Status.FAIL and found.blocking
        assert "G1" in found.reason

    def test_a_g1_pass_holds_both_its_auc_and_its_tpr(self, monkeypatch):
        passed = self.make(
            "G1",
            statistic=0.55,
            low=0.52,
            high=0.58,
            threshold=LEAK,
            detail=self.point(0.0, 0.05),
        )
        recorded = {
            "membership": passed,
            "quantile": self.make("G6", low=0.0, high=0.02),
        }
        gate = gates.Privacy()
        found = gate.examine(self.table(monkeypatch, recorded))
        assert found.status is verdict.Status.PASS
        assert len(found.thresholds) == len(set(found.thresholds))

    def test_an_unresolved_g1_tpr_leaves_the_auc_rule(self, monkeypatch):
        passed = self.make(
            "G1",
            statistic=0.55,
            low=0.52,
            high=0.58,
            threshold=LEAK,
            detail={"tpr": "unassessable: 40 non-members"},
        )
        recorded = {
            "membership": passed,
            "quantile": self.make("G6", low=0.0, high=0.02),
        }
        found = gates.Privacy().examine(self.table(monkeypatch, recorded))
        assert found.status is verdict.Status.PASS
