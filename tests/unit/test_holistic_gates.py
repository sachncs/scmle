"""Tests for the default release gate set and the rules it applies."""

import json

import pytest

from scmle.contracts import errors
from scmle.contracts import tasks
from scmle.evaluation.holistic import bars
from scmle.evaluation.holistic import gates
from scmle.evaluation.holistic import matrix
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict

# The sides A1 states for a maximised and a minimised metric.
UPWARD = verdict.Floor(name="floor", value=0.0)
DOWNWARD = verdict.Ceiling(name="floor", value=0.0)
# (gate, id, fields of a verdict the gate must fail, of one it must pass).
CASES = [
    (
        gates.Performance(floor=0.8),
        "A1",
        {"statistic": 0.7, "low": 0.6, "high": 0.75, "threshold": UPWARD},
        {"statistic": 0.82, "low": 0.78, "high": 0.9, "threshold": UPWARD},
    ),
    (
        gates.Performance(floor=3.0),
        "A1",
        {"statistic": 4.0, "low": 3.5, "high": 4.5, "threshold": DOWNWARD},
        {"statistic": 2.0, "low": 1.5, "high": 2.5, "threshold": DOWNWARD},
    ),
    (
        gates.Baseline(),
        "A2",
        {"statistic": 0.02, "low": -0.01, "high": 0.05},
        {"statistic": 0.05, "low": 0.02, "high": 0.08},
    ),
    (gates.Leakage(), "K5", {"status": verdict.Status.FAIL}, {}),
    (
        gates.Calibration(served=True),
        "J1",
        {"low": 0.05, "high": 0.09, "detail": {"pvalue": 0.001}},
        {"low": 0.05, "high": 0.09, "detail": {"pvalue": 0.3}},
    ),
    (
        gates.Intervals(),
        "J9",
        {"statistic": 0.88, "low": 0.85, "high": 0.9},
        {"statistic": 0.95, "low": 0.92, "high": 0.97},
    ),
    (
        gates.Intervals(),
        "J10",
        {"statistic": 0.8, "low": 0.75, "high": 0.85},
        {"statistic": 0.9, "low": 0.86, "high": 0.93},
    ),
    (
        gates.Corruption(),
        "I6",
        {"low": 0.01, "high": 0.04, "detail": {"silent": 3}},
        {"low": 0.01, "high": 0.04, "detail": {"silent": 0}},
    ),
    (
        gates.Corruption(),
        "I6",
        {"low": 0.2, "high": 0.3, "detail": {"silent": 0}},
        {"low": 0.01, "high": 0.04, "detail": {"silent": 0}},
    ),
    (gates.Fairness(), "C1", {"low": 0.2, "high": 0.4}, {"low": 0.0}),
    (gates.Fairness(), "C2", {"low": 0.5, "high": 0.7}, {"low": 0.9}),
    (gates.Fairness(), "C2", {"low": 1.4, "high": 1.6}, {"low": 0.9}),
    (gates.Fairness(), "C3", {"low": 0.15, "high": 0.3}, {"low": 0.0}),
    (gates.Fairness(), "C4", {"low": 0.15, "high": 0.3}, {"low": 0.0}),
    (gates.Fairness(), "C10", {"low": 0.3, "high": 0.5}, {"low": 0.1}),
    (gates.Privacy(), "G1", {"low": 0.7, "high": 0.8}, {"low": 0.5}),
    (gates.Privacy(), "G6", {"low": 0.2, "high": 0.3}, {"low": 0.0}),
    (gates.Identifiers(), "G20", {"low": 0.05, "high": 0.1}, {"low": 0.0}),
    (
        gates.Differential(claimed=1.0),
        "G13",
        {"statistic": 2.0, "low": None, "high": None},
        {"statistic": 0.5, "low": None, "high": None},
    ),
    (
        gates.Explanations(published=True),
        "H1",
        {"statistic": 1e-3, "low": None, "high": None},
        {"statistic": 1e-9, "low": None, "high": None},
    ),
    (
        gates.Explanations(published=True),
        "H7",
        {"status": verdict.Status.FAIL},
        {},
    ),
    (gates.Card(), "N2", {"status": verdict.Status.FAIL}, {}),
]


class Kit:
    """Builds verdicts and the matrices the gates read."""

    def make(self, code: str, **changes: object) -> verdict.Verdict:
        fields = {
            "status": verdict.Status.PASS,
            "ids": (code,),
            "axis": verdict.Axis.CORRECTNESS,
            "cost": verdict.Cost.CHEAP,
            "statistic": 0.05,
            "low": 0.01,
            "high": 0.99,
        }
        fields.update(changes)
        return verdict.Verdict(**fields)

    def table(
        self,
        monkeypatch,
        recorded: dict[str, verdict.Verdict],
        needs: dict[str, verdict.Axis] | None = None,
    ) -> matrix.Matrix:
        monkeypatch.setattr(probe.Probe, "registry", {})
        need = matrix.Requirement(task=tasks.Task.BINARY, needs=needs or {})
        return matrix.Matrix.build(
            recorded, task=tasks.Task.BINARY, requirement=need
        )


class TestBars(Kit):
    @pytest.mark.parametrize(("gate", "code", "bad", "good"), CASES)
    def test_planted_defect_fails_and_clean_twin_passes(
        self, monkeypatch, gate, code, bad, good
    ):
        failed = gate.examine(
            self.table(monkeypatch, {"probe": self.make(code, **bad)})
        )
        assert failed.status is verdict.Status.FAIL and failed.blocking
        assert code in failed.reason
        clean = {
            other: self.make(other, statistic=0.0, low=0.0, high=1.0)
            for other in gate.ids
            if other != code
        }
        clean["probe"] = self.make(code, **good)
        passed = gate.examine(self.table(monkeypatch, clean))
        assert passed.status is verdict.Status.PASS and not passed.blocking

    @pytest.mark.parametrize(
        "gate", sorted({type(c[0]) for c in CASES}, key=str)
    )
    def test_nothing_measured_is_unassessable(self, monkeypatch, gate):
        found = gate().examine(self.table(monkeypatch, {}))
        assert found.status is verdict.Status.UNASSESSABLE
        assert found.blocking is (gate is gates.Card)

    def test_privacy_gate_and_g6_probe_read_one_bar(self, monkeypatch):
        # Ties put the achieved FPR at 0.02: the probe's bar is then
        # 10 x 0.02 = 0.2, and a TPR lower bound of 0.15 passes both.
        tpr = {"fpr": probe.FPR, "achieved": 0.02}
        recorded = {
            "quantile": self.make(
                "G6", low=0.15, high=0.3, detail={"tpr": tpr}
            ),
            "membership": self.make("G1", low=0.4, high=0.5),
        }
        gate = gates.Privacy()
        assert gate.ratio == probe.MULTIPLE
        assert gate.fpr == probe.FPR
        assert gate.examine(self.table(monkeypatch, recorded)).status is (
            verdict.Status.PASS
        )
        recorded["quantile"] = self.make(
            "G6", low=0.25, high=0.3, detail={"tpr": tpr}
        )
        assert gate.examine(self.table(monkeypatch, recorded)).status is (
            verdict.Status.FAIL
        )

    def test_calibration_without_a_pvalue_is_unassessable(self, monkeypatch):
        recorded = {"ece": self.make("J1", low=0.2, high=0.3)}
        found = gates.Calibration(served=True).examine(
            self.table(monkeypatch, recorded)
        )
        assert found.status is verdict.Status.UNASSESSABLE

    def test_strict_fairness_blocks_on_unpowered_groups(self, monkeypatch):
        recorded = {
            "power": self.make(
                "C19",
                status=verdict.Status.UNASSESSABLE,
                reason="group below the power rule",
            )
        }
        table = self.table(monkeypatch, recorded)
        assert not gates.Fairness().examine(table).blocking
        assert gates.Fairness(strict=True).examine(table).blocking

    def test_truncated_reading_is_held_to_the_bar(self, monkeypatch):
        partial = self.make(
            "C1", status=verdict.Status.TRUNCATED, low=0.3, high=0.5
        )
        found = gates.Fairness().examine(
            self.table(monkeypatch, {"parity": partial})
        )
        assert found.status is verdict.Status.FAIL

    def test_truncated_without_bounds_is_unassessable(self, monkeypatch):
        partial = self.make(
            "C1",
            status=verdict.Status.TRUNCATED,
            statistic=None,
            low=None,
            high=None,
        )
        found = gates.Fairness().examine(
            self.table(monkeypatch, {"parity": partial})
        )
        assert found.status is verdict.Status.UNASSESSABLE

    def test_performance_without_a_stated_side_is_unassessable(
        self, monkeypatch
    ):
        recorded = {"heldout": self.make("A1", low=0.1, high=0.2)}
        found = gates.Performance(floor=0.8).examine(
            self.table(monkeypatch, recorded)
        )
        assert found.status is verdict.Status.UNASSESSABLE

    def test_truncated_decision_is_not_read_as_a_pass(self, monkeypatch):
        recorded = {
            "screen": self.make("K5", status=verdict.Status.TRUNCATED),
            **{
                code: self.make(code)
                for code in gates.Leakage.ids
                if code != "K5"
            },
        }
        found = gates.Leakage().examine(self.table(monkeypatch, recorded))
        assert found.status is verdict.Status.UNASSESSABLE
        assert "K5" in found.reason

    def test_an_unassessable_schema_gate_does_not_hold_leakage(
        self, monkeypatch
    ):
        recorded = {
            "schema": self.make("K1", status=verdict.Status.UNASSESSABLE),
            **{code: self.make(code) for code in ("K5", "K6", "K7")},
        }
        found = gates.Leakage().examine(self.table(monkeypatch, recorded))
        assert "K1" not in gates.Leakage.ids
        assert found.status is verdict.Status.PASS

    def test_margin_fails_at_the_bar_itself(self):
        bar = bars.Margin(name="margin", value=0.0)
        assert bar.breached(0.0, 0.1)
        assert not bar.breached(0.001, 0.1)
        assert verdict.Threshold.decode(bar.encode()) == bar


class TestCoverage(Kit):
    def test_skipped_required_cell_blocks(self, monkeypatch):
        table = self.table(monkeypatch, {}, {"J1": verdict.Axis.CALIBRATION})
        found = gates.Coverage().examine(table)
        assert found.status is verdict.Status.FAIL and found.blocking
        assert "J1:skipped" in found.reason

    @pytest.mark.parametrize(
        "status",
        [
            verdict.Status.PASS,
            verdict.Status.UNASSESSABLE,
            verdict.Status.TRUNCATED,
        ],
    )
    def test_measured_or_unassessable_cells_do_not_block(
        self, monkeypatch, status
    ):
        recorded = {"probe": self.make("C1", status=status)}
        table = self.table(monkeypatch, recorded, {"C1": verdict.Axis.FAIRNESS})
        assert gates.Coverage().examine(table).status is verdict.Status.PASS

    def test_optout_unblocks_a_skipped_cell(self, monkeypatch):
        monkeypatch.setattr(probe.Probe, "registry", {})
        need = matrix.Requirement(
            task=tasks.Task.BINARY, needs={"J1": verdict.Axis.CALIBRATION}
        )
        table = matrix.Matrix.build(
            {},
            task=tasks.Task.BINARY,
            requirement=need,
            optouts={"J1": "not served"},
        )
        assert gates.Coverage().examine(table).status is verdict.Status.PASS


class TestGates(Kit):
    def test_default_set_has_every_gate_of_section_three_two(self):
        names = {gate.name for gate in gates.Gates.default().gates}
        assert names == {
            "coverage",
            "performance",
            "baseline",
            "leakage",
            "calibration",
            "intervals",
            "corruption",
            "fairness",
            "privacy",
            "identifiers",
            "differential",
            "explanations",
            "card",
        }

    def test_undeclared_gates_are_exempt_not_silent(self, monkeypatch):
        decision = gates.Gates.default().rule(self.table(monkeypatch, {}))
        assert set(decision.exempt) == {
            "performance",
            "calibration",
            "differential",
            "explanations",
        }
        assert decision.blocked  # no card reconciliation recorded

    def test_failure_blocks_and_comes_first(self, monkeypatch):
        recorded = {
            "parity": self.make("C1", low=0.3, high=0.5),
            "reconciliation": self.make("N2"),
        }
        decision = gates.Gates.default().rule(self.table(monkeypatch, recorded))
        assert decision.blocked
        assert decision.rulings[0].gate == "fairness"
        assert decision.rulings[0].status is verdict.Status.FAIL

    def test_optout_records_the_measured_failure_without_blocking(
        self, monkeypatch
    ):
        recorded = {
            "parity": self.make("C1", low=0.3, high=0.5),
            "reconciliation": self.make("N2"),
        }
        decision = gates.Gates.default(
            optouts={"fairness": "no protected attribute in scope"}
        ).rule(self.table(monkeypatch, recorded))
        (ruling,) = [r for r in decision.rulings if r.gate == "fairness"]
        assert ruling.status is verdict.Status.OPTOUT
        assert ruling.measured is verdict.Status.FAIL
        assert "declared: no protected attribute" in ruling.reason
        assert not decision.blocked

    def test_override_replaces_the_default_instance(self, monkeypatch):
        recorded = {
            "parity": self.make("C1", low=0.2, high=0.25),
            "reconciliation": self.make("N2"),
        }
        table = self.table(monkeypatch, recorded)
        assert gates.Gates.default().rule(table).blocked
        relaxed = gates.Gates.default([gates.Fairness(parity=0.3)])
        assert not relaxed.rule(table).blocked

    def test_unknown_optout_is_refused(self):
        with pytest.raises(errors.InputError, match="unknown gates"):
            gates.Gates.default(optouts={"vibes": "none"})

    def test_decision_round_trips_through_json(self, monkeypatch):
        recorded = {
            "delta": self.make("A2", low=-0.1, high=0.1),
            "reconciliation": self.make("N2"),
        }
        decision = gates.Gates.default(optouts={"privacy": "public data"}).rule(
            self.table(monkeypatch, recorded)
        )
        back = gates.Decision.decode(json.loads(json.dumps(decision.encode())))
        assert back == decision
        assert back.blocked
