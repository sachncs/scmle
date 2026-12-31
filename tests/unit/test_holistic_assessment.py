"""Tests for the holistic assessment: the lineup, the run and its record.

Each test defines its probes after emptying `Probe.registry`
(`monkeypatch`) and hands that registry to the lineup, so no real probe
runs; the last test loads the real packages and checks the default lineup.
"""

import dataclasses
import json

import pytest

from scmle.contracts import errors
from scmle.contracts import tasks
from scmle.evaluation import diagnostics
from scmle.evaluation.holistic import assessment
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import reconcile
from scmle.evaluation.holistic import verdict
from tests import planted


class Clock:
    """A clock that moves only when told to."""

    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


class Kit:
    """Registers demonstration probes and runs assessments on them."""

    def define(
        self,
        label: str,
        codes: tuple[str, ...],
        facet: verdict.Axis = verdict.Axis.CORRECTNESS,
        *,
        price: verdict.Cost = verdict.Cost.CHEAP,
        outcome: verdict.Status = verdict.Status.PASS,
        covered: frozenset[tasks.Task] = diagnostics.EVERYTHING,
        spend: float = 0.0,
        clock: Clock | None = None,
        broken: bool = False,
    ) -> type[probe.Probe]:
        class Made(probe.Probe):
            __qualname__ = f"Made{label}"
            name = label
            ids = codes
            axis = facet
            cost = price
            tasks = covered
            citations = ("[1]",)
            ran: list[str] = []

            def assess(self, inputs):
                Made.ran.append(label)
                if broken:
                    raise RuntimeError("a cell value 42")
                if clock is not None:
                    clock.now += spend
                return self.issue(outcome, statistic=0.1, low=0.05, high=0.15)

        return Made

    def inputs(self, **changes: object) -> diagnostics.Input:
        return dataclasses.replace(planted.Planted.binary().inputs(), **changes)

    def conduct(self, **changes: object) -> assessment.Assessment:
        extended = changes.pop("extended", None)
        lineup = assessment.Lineup.choose(
            extended, registry=probe.Probe.registry
        )
        return assessment.Assessment.conduct(
            changes.pop("inputs", None) or self.inputs(),
            allowance=changes.pop("allowance", 60.0),
            lineup=lineup,
            **changes,
        )


class TestLineup(Kit):
    def test_every_probe_gets_a_verdict_with_its_reason(self, monkeypatch):
        monkeypatch.setattr(probe.Probe, "registry", {})
        self.define("heldout", ("A1",))
        self.define("zoo", ("D5",), verdict.Axis.EVASION)
        self.define("differential", ("A7",))
        self.define("orphan", ("Z9",))
        self.define("parity", ("C1",), verdict.Axis.FAIRNESS)
        found = self.conduct(inputs=self.inputs(sensitive=()))
        assert set(found.verdicts) == {
            "heldout",
            "zoo",
            "differential",
            "orphan",
            "parity",
        }
        status = {k: v.status for k, v in found.verdicts.items()}
        assert status["heldout"] is verdict.Status.PASS
        assert status["zoo"] is verdict.Status.SKIPPED
        assert "assurance.extended.evasion" in found.verdicts["zoo"].reason
        assert "package test" in found.verdicts["differential"].reason
        assert "no row" in found.verdicts["orphan"].reason
        assert status["parity"] is verdict.Status.UNASSESSABLE
        assert found.verdicts["parity"].reason == "sensitive not declared"

    def test_a_declared_group_runs_on_its_own_budget(self, monkeypatch):
        monkeypatch.setattr(probe.Probe, "registry", {})
        made = self.define("zoo", ("D5",), verdict.Axis.EVASION)
        found = self.conduct(extended={"evasion": 30.0, "labels": None})
        assert found.verdicts["zoo"].status is verdict.Status.PASS
        assert made.ran == ["zoo"]

    @pytest.mark.parametrize(
        ("extended", "match"),
        [({"stealth": 10.0}, "unknown opt-in"), ({"evasion": 0.0}, "positive")],
    )
    def test_bad_groups_are_refused(self, extended, match):
        with pytest.raises(errors.InputError, match=match):
            assessment.Lineup.choose(extended)

    def test_two_probes_sharing_a_name_are_refused(self, monkeypatch):
        monkeypatch.setattr(probe.Probe, "registry", {})
        self.define("calibration", ("J1",))
        self.define("calibration", ("J2",))
        lineup = assessment.Lineup.choose(registry=probe.Probe.registry)
        with pytest.raises(errors.ConfigError, match="share the name"):
            lineup.slots()

    def test_requirement_holds_cheap_defaults_covering_the_task(
        self, monkeypatch
    ):
        monkeypatch.setattr(probe.Probe, "registry", {})
        self.define("heldout", ("A1",))
        self.define("excess", ("D3", "D8", "D17"), price=verdict.Cost.MID)
        self.define("residual", ("L1",), covered=diagnostics.REGRESSION_ONLY)
        self.define("zoo", ("D5",))
        lineup = assessment.Lineup.choose(registry=probe.Probe.registry)
        needs = lineup.requirement(tasks.Task.BINARY).needs
        assert set(needs) == {"A1"}
        placed = {slot.name: slot.group for slot in lineup.slots()}
        assert placed["excess"] is None
        assert placed["zoo"] is assessment.Group.EVASION

    def test_the_real_default_lineup_holds_decision_l6(self):
        assessment.Lineup.load()
        slots = assessment.Lineup.choose().slots()
        defaults = {slot.name for slot in slots if slot.group is None}
        assert {
            "evasion_noise",
            "evasion_excess",
            "evasion_tree",
            "membership",
            "quantile_membership",
        } <= defaults
        assert all(slot.reason for slot in slots if slot.group is not None)


class TestConduct(Kit):
    def test_the_spent_allowance_skips_later_probes_by_budget(
        self, monkeypatch
    ):
        clock = Clock()
        monkeypatch.setattr(diagnostics.Input, "clock", clock)
        monkeypatch.setattr(probe.Probe, "registry", {})
        self.define("first", ("A1",), spend=20.0, clock=clock)
        late = self.define("second", ("A2",), price=verdict.Cost.MID)
        found = self.conduct(allowance=10.0)
        second = found.verdicts["second"]
        assert second.status is verdict.Status.SKIPPED
        assert second.reason.startswith("budget:")
        assert late.ran == []

    def test_an_opt_out_does_not_run_and_reads_optout(self, monkeypatch):
        monkeypatch.setattr(probe.Probe, "registry", {})
        made = self.define("heldout", ("A1",))
        found = self.conduct(optouts={"A1": "no floor applies"})
        held = found.verdicts["heldout"]
        assert held.status is verdict.Status.OPTOUT
        assert held.reason == "declared: no floor applies"
        assert made.ran == []
        (cell,) = found.table.find("A1")
        assert cell.optout == "no floor applies" and not cell.refused

    def test_a_raising_probe_is_skipped_without_its_message(self, monkeypatch):
        monkeypatch.setattr(probe.Probe, "registry", {})
        self.define("heldout", ("A1",), broken=True)
        held = self.conduct().verdicts["heldout"]
        assert held.status is verdict.Status.SKIPPED
        assert held.reason == "error: RuntimeError"
        assert "42" not in json.dumps(held.encode())

    def test_a_required_probe_that_raises_blocks_release(self, monkeypatch):
        monkeypatch.setattr(probe.Probe, "registry", {})
        self.define("heldout", ("A1",))
        self.define("leakage", ("K5",), verdict.Axis.DATA, broken=True)
        found = self.conduct()
        (cell,) = found.table.find("K5")
        assert cell.required and cell.refused
        assert found.decision.blocked
        (coverage,) = (
            ruling
            for ruling in found.decision.rulings
            if ruling.gate == "coverage"
        )
        assert coverage.blocking and "K5:" in coverage.reason

    def test_absent_defaults_are_listed_not_left_out(self, monkeypatch):
        monkeypatch.setattr(probe.Probe, "registry", {})
        self.define("heldout", ("A1",))
        found = self.conduct()
        (cell,) = found.table.find("K1")
        assert cell.status is verdict.Status.UNASSESSABLE
        assert cell.axis is verdict.Axis.DATA
        assert not cell.required
        assert "K1" not in found.layouts()

    def test_gate_variables_and_waivers_reach_the_rulings(self, monkeypatch):
        monkeypatch.setattr(probe.Probe, "registry", {})
        self.define(
            "membership",
            ("G1",),
            verdict.Axis.PRIVACY,
            outcome=verdict.Status.FAIL,
        )
        found = self.conduct(
            variables={"leak": 0.01, "alpha": 0.1},
            waivers={"privacy": "synthetic data only"},
        )
        rulings = {r.gate: r for r in found.decision.rulings}
        assert rulings["privacy"].status is verdict.Status.OPTOUT
        assert rulings["privacy"].measured is verdict.Status.FAIL
        assert not rulings["privacy"].blocking
        assert found.review.alpha == 0.1
        (cell,) = found.table.find("G1")
        assert cell.optout == "gate privacy: synthetic data only"

    def test_unknown_gate_variables_are_refused(self, monkeypatch):
        monkeypatch.setattr(probe.Probe, "registry", {})
        with pytest.raises(errors.InputError, match="no release gate"):
            self.conduct(variables={"stealth": 1.0})

    def test_a_non_positive_allowance_is_refused(self):
        with pytest.raises(errors.InputError, match="allowance"):
            assessment.Assessment.conduct(self.inputs(), allowance=0.0)

    def test_layouts_and_round_trip(self, monkeypatch):
        monkeypatch.setattr(probe.Probe, "registry", {})
        self.define("heldout", ("A1",))
        self.define("excess", ("D3", "D8", "D17"), verdict.Axis.EVASION)
        found = self.conduct()
        layouts = found.layouts()
        assert set(layouts) == {"heldout", "excess"}
        assert layouts["excess"]["ids"] == ["D3", "D8", "D17"]
        assert {"status", "available", "statistic", "reason"} <= set(
            layouts["heldout"]
        )
        back = assessment.Assessment.decode(
            json.loads(json.dumps(found.encode()))
        )
        assert back == found

    def test_reconciliation_feeds_the_card_gate(self, monkeypatch):
        monkeypatch.setattr(probe.Probe, "registry", {})
        self.define("heldout", ("A1",))
        found = self.conduct()
        rulings = {r.gate: r for r in found.decision.rulings}
        assert rulings["card"].blocking  # no card yet: strict
        source = reconcile.Source(
            name="heldout", found=found.verdicts["heldout"]
        )
        card = [
            reconcile.Statement.cite(
                section="performance",
                key="metric",
                source=source,
                field="statistic",
            )
        ]
        settled = found.reconcile(card, reconcile.SECTIONS)
        assert settled.reconciliation is not None
        assert settled.reconciliation.outcome.status is verdict.Status.PASS
        (cell,) = settled.table.find("N2")
        assert cell.name == assessment.RECONCILIATION
        rulings = {r.gate: r for r in settled.decision.rulings}
        assert rulings["card"].status is verdict.Status.PASS
        back = assessment.Assessment.decode(
            json.loads(json.dumps(settled.encode()))
        )
        assert back == settled
