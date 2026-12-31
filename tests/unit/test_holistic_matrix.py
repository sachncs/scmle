"""Tests for the holistic coverage matrix (N1)."""

import collections
import importlib
import json
import pkgutil

import pytest

from scmle.contracts import errors
from scmle.contracts import tasks
from scmle.evaluation import diagnostics
from scmle.evaluation.holistic import matrix
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict


class Kit:
    """Builds registered test probes and the verdicts they record."""

    def register(
        self,
        label: str,
        code: str,
        facet: verdict.Axis,
        price: verdict.Cost = verdict.Cost.CHEAP,
        covered: frozenset[tasks.Task] = diagnostics.EVERYTHING,
    ) -> type[probe.Probe]:
        class Made(probe.Probe):
            __qualname__ = f"Made{label}"
            name = label
            ids = (code,)
            tasks = covered
            citations = ("[36]",)
            axis = facet
            cost = price

            def assess(self, inputs):
                return self.refuse("not run")

        return Made

    def make(
        self,
        status: verdict.Status,
        code: str,
        axis: verdict.Axis,
        **changes: object,
    ) -> verdict.Verdict:
        fields = {
            "status": status,
            "ids": (code,),
            "axis": axis,
            "cost": verdict.Cost.CHEAP,
            "statistic": 0.05,
            "low": 0.01,
            "high": 0.09,
            "threshold": verdict.Ceiling(name="parity", value=0.1),
        }
        fields.update(changes)
        return verdict.Verdict(**fields)

    def suite(self, monkeypatch) -> None:
        monkeypatch.setattr(probe.Probe, "registry", {})
        self.register("accuracy", "A1", verdict.Axis.CORRECTNESS)
        self.register("parity", "C1", verdict.Axis.FAIRNESS)
        self.register("calibration", "J1", verdict.Axis.CALIBRATION)
        self.register(
            "regressionfair",
            "C27",
            verdict.Axis.FAIRNESS,
            covered=diagnostics.REGRESSION_ONLY,
        )
        self.register("attack", "D1", verdict.Axis.EVASION, verdict.Cost.OPTIN)


class TestMatrix(Kit):
    def test_silently_skipped_cells_are_listed_and_refuse_the_claim(
        self, monkeypatch
    ):
        self.suite(monkeypatch)
        recorded = {
            "accuracy": self.make(
                verdict.Status.PASS, "A1", verdict.Axis.CORRECTNESS
            )
        }
        table = matrix.Matrix.build(recorded, task=tasks.Task.BINARY)
        refused = {cell.code: cell for cell in table.refused()}
        assert set(refused) == {"C1", "J1"}
        assert all(cell.reason == matrix.MISSING for cell in refused.values())
        assert all(
            cell.status is verdict.Status.SKIPPED for cell in refused.values()
        )
        outcome = table.outcome()
        assert outcome.status is verdict.Status.FAIL
        assert outcome.ids == ("N1",)
        assert outcome.statistic == 2.0
        assert sorted(outcome.detail["defects"]) == ["C1:skipped", "J1:skipped"]

    def test_clean_twin_passes(self, monkeypatch):
        self.suite(monkeypatch)
        recorded = {
            "accuracy": self.make(
                verdict.Status.PASS, "A1", verdict.Axis.CORRECTNESS
            ),
            "parity": self.make(
                verdict.Status.PASS, "C1", verdict.Axis.FAIRNESS
            ),
            "calibration": self.make(
                verdict.Status.PASS, "J1", verdict.Axis.CALIBRATION
            ),
        }
        table = matrix.Matrix.build(recorded, task=tasks.Task.BINARY)
        assert table.refused() == ()
        assert table.outcome().status is verdict.Status.PASS

    def test_shared_id_is_required_only_of_the_covering_probe(
        self, monkeypatch
    ):
        monkeypatch.setattr(probe.Probe, "registry", {})
        self.register(
            "baselineclass",
            "A2",
            verdict.Axis.CORRECTNESS,
            covered=diagnostics.CLASSIFICATION,
        )
        self.register(
            "baselineregress",
            "A2",
            verdict.Axis.CORRECTNESS,
            covered=diagnostics.REGRESSION_ONLY,
        )
        recorded = {
            "baselineclass": self.make(
                verdict.Status.PASS, "A2", verdict.Axis.CORRECTNESS
            )
        }
        table = matrix.Matrix.build(recorded, task=tasks.Task.BINARY)
        cells = {cell.name: cell for cell in table.find("A2")}
        assert cells["baselineclass"].required
        assert not cells["baselineregress"].required
        assert cells["baselineregress"].status is verdict.Status.UNASSESSABLE
        assert table.refused() == ()
        assert table.outcome().status is verdict.Status.PASS

    def test_uncovered_task_is_unassessable_and_not_required(self, monkeypatch):
        self.suite(monkeypatch)
        (cell,) = matrix.Matrix.build({}, task=tasks.Task.BINARY).find("C27")
        assert cell.status is verdict.Status.UNASSESSABLE
        assert "binary_classification" in cell.reason
        assert not cell.required and not cell.refused

    def test_optin_cells_are_listed_but_not_required(self, monkeypatch):
        self.suite(monkeypatch)
        (cell,) = matrix.Matrix.build({}, task=tasks.Task.BINARY).find("D1")
        assert cell.status is verdict.Status.SKIPPED
        assert not cell.required

    def test_truncated_cell_is_second_and_refuses_the_claim(self, monkeypatch):
        self.suite(monkeypatch)
        recorded = {
            "accuracy": self.make(
                verdict.Status.FAIL, "A1", verdict.Axis.CORRECTNESS
            ),
            "parity": self.make(
                verdict.Status.TRUNCATED,
                "C1",
                verdict.Axis.FAIRNESS,
                reason="deadline reached after 12 of 400 units",
            ),
            "calibration": self.make(
                verdict.Status.PASS, "J1", verdict.Axis.CALIBRATION
            ),
        }
        table = matrix.Matrix.build(recorded, task=tasks.Task.BINARY)
        statuses = [cell.status for cell in table.cells]
        assert statuses[:2] == [verdict.Status.FAIL, verdict.Status.TRUNCATED]
        assert statuses[-1] is verdict.Status.PASS
        assert [c.code for c in table.refused()] == ["A1", "C1"]
        assert table.find("C1")[0].reason.startswith("deadline")

    def test_optout_without_verdict_reads_optout(self, monkeypatch):
        self.suite(monkeypatch)
        table = matrix.Matrix.build(
            {}, task=tasks.Task.BINARY, optouts={"C1": "no protected attribute"}
        )
        (cell,) = table.find("C1")
        assert cell.status is verdict.Status.OPTOUT
        assert cell.reason == "declared: no protected attribute"
        assert not cell.refused

    def test_optout_keeps_a_measured_failure_visible(self, monkeypatch):
        self.suite(monkeypatch)
        recorded = {
            "parity": self.make(
                verdict.Status.FAIL, "C1", verdict.Axis.FAIRNESS
            )
        }
        table = matrix.Matrix.build(
            recorded, task=tasks.Task.BINARY, optouts={"C1": "accepted"}
        )
        (cell,) = table.find("C1")
        assert cell.status is verdict.Status.FAIL
        assert cell.optout == "accepted"
        assert not cell.refused
        assert table.cells[0] is cell

    def test_unregistered_verdicts_and_required_codes_are_listed(
        self, monkeypatch
    ):
        monkeypatch.setattr(probe.Probe, "registry", {})
        recorded = {
            "reconciliation": self.make(
                verdict.Status.PASS, "N2", verdict.Axis.REPORTING
            )
        }
        need = matrix.Requirement(
            task=tasks.Task.BINARY,
            needs={"N2": verdict.Axis.REPORTING, "K8": verdict.Axis.DATA},
        )
        table = matrix.Matrix.build(
            recorded, task=tasks.Task.BINARY, requirement=need
        )
        assert table.find("N2")[0].name == "reconciliation"
        (gap,) = table.find("K8")
        assert gap.status is verdict.Status.SKIPPED and gap.required
        assert table.outcome().status is verdict.Status.FAIL

    def test_default_requirement_is_cheap_probes_covering_the_task(
        self, monkeypatch
    ):
        self.suite(monkeypatch)
        need = matrix.Requirement.default(tasks.Task.BINARY)
        assert set(need.needs) == {"A1", "C1", "J1"}
        assert need.needs["C1"] is verdict.Axis.FAIRNESS

    def test_unassessable_fairness_blocks_only_a_fairness_claim(
        self, monkeypatch
    ):
        self.suite(monkeypatch)
        recorded = {
            "parity": self.make(
                verdict.Status.UNASSESSABLE,
                "C1",
                verdict.Axis.FAIRNESS,
                reason="sensitive not declared",
            ),
            "accuracy": self.make(
                verdict.Status.PASS, "A1", verdict.Axis.CORRECTNESS
            ),
        }
        table = matrix.Matrix.build(recorded, task=tasks.Task.BINARY)
        assert not table.supports(verdict.Axis.FAIRNESS)
        assert table.supports(verdict.Axis.CORRECTNESS)
        assert not table.supports(verdict.Axis.PRIVACY)

    def test_a_claim_reads_only_required_or_measured_cells(self, monkeypatch):
        self.suite(monkeypatch)
        self.register("audit", "C0", verdict.Axis.FAIRNESS)
        recorded = {
            name: self.make(verdict.Status.PASS, code, axis)
            for name, code, axis in (
                ("accuracy", "A1", verdict.Axis.CORRECTNESS),
                ("parity", "C1", verdict.Axis.FAIRNESS),
                ("calibration", "J1", verdict.Axis.CALIBRATION),
            )
        }
        recorded["audit"] = self.make(
            verdict.Status.SKIPPED,
            "C0",
            verdict.Axis.FAIRNESS,
            reason="package test (ml_testing.md section 3.1): run in CI",
        )
        recorded["attack"] = self.make(
            verdict.Status.SKIPPED,
            "D1",
            verdict.Axis.EVASION,
            reason="opt-in: assurance.extended.evasion not declared",
        )
        # The lineup requires the cheap defaults only (`Lineup.requirement`).
        need = matrix.Requirement(
            task=tasks.Task.BINARY,
            needs={
                "A1": verdict.Axis.CORRECTNESS,
                "C1": verdict.Axis.FAIRNESS,
                "J1": verdict.Axis.CALIBRATION,
            },
        )
        table = matrix.Matrix.build(
            recorded, task=tasks.Task.BINARY, requirement=need
        )
        (other,) = table.find("C27")
        assert other.status is verdict.Status.UNASSESSABLE
        assert table.supports(verdict.Axis.FAIRNESS)
        assert table.supports(verdict.Axis.CORRECTNESS)
        assert table.supports(verdict.Axis.CALIBRATION)
        assert not table.supports(verdict.Axis.EVASION)
        recorded["attack"] = self.make(
            verdict.Status.FAIL, "D1", verdict.Axis.EVASION
        )
        table = matrix.Matrix.build(
            recorded, task=tasks.Task.BINARY, requirement=need
        )
        assert not table.supports(verdict.Axis.EVASION)

    def test_an_opted_out_failure_does_not_support_its_claim(self, monkeypatch):
        self.suite(monkeypatch)
        recorded = {
            "parity": self.make(
                verdict.Status.FAIL,
                "C1",
                verdict.Axis.FAIRNESS,
                low=0.15,
                high=0.25,
            )
        }
        table = matrix.Matrix.build(
            recorded,
            task=tasks.Task.BINARY,
            optouts={"C1": "accepted risk", "C27": "regression only"},
        )
        (cell,) = table.find("C1")
        assert cell.status is verdict.Status.FAIL and not cell.refused
        assert not table.supports(verdict.Axis.FAIRNESS)

    def test_empty_matrix_is_unassessable(self, monkeypatch):
        monkeypatch.setattr(probe.Probe, "registry", {})
        outcome = matrix.Matrix.build({}, task=tasks.Task.BINARY).outcome()
        assert outcome.status is verdict.Status.UNASSESSABLE

    def test_counts_follow_the_reporting_order(self, monkeypatch):
        self.suite(monkeypatch)
        counts = matrix.Matrix.build({}, task=tasks.Task.BINARY).counts()
        assert list(counts) == ["skipped", "unassessable"]
        assert counts == {"skipped": 4, "unassessable": 1}


class TestRecords(Kit):
    def test_round_trip_through_json(self, monkeypatch):
        self.suite(monkeypatch)
        recorded = {
            "parity": self.make(
                verdict.Status.FAIL, "C1", verdict.Axis.FAIRNESS
            )
        }
        table = matrix.Matrix.build(
            recorded, task=tasks.Task.BINARY, optouts={"J1": "not served"}
        )
        back = matrix.Matrix.decode(json.loads(json.dumps(table.encode())))
        assert back == table

    def test_decode_refuses_unknown_values(self):
        with pytest.raises(errors.InputError, match="status"):
            matrix.Cell.decode(
                {"code": "C1", "axis": "fairness", "status": "maybe"}
            )
        with pytest.raises(errors.InputError, match="no"):
            matrix.Cell.decode({"code": "C1"})
        with pytest.raises(errors.InputError, match="task"):
            matrix.Matrix.decode({"cells": []})


class TestRegistry:
    """Every registered probe reports under a name no other probe uses."""

    packages = (
        "scmle.evaluation",
        "scmle.explainability",
    )

    def load(self) -> None:
        """Imports every module of the packages holding holistic probes."""
        for package in self.packages:
            root = importlib.import_module(package)
            for found in pkgutil.walk_packages(root.__path__, f"{package}."):
                importlib.import_module(found.name)

    def test_probe_names_are_unique(self):
        # The matrix and the suite key each verdict by its probe's name,
        # so two probes sharing one would overwrite each other's report.
        self.load()
        owners = collections.defaultdict(set)
        for members in probe.Probe.registry.values():
            for member in members:
                owners[member.name].add(
                    f"{member.__module__}.{member.__qualname__}"
                )
        shared = {
            name: found for name, found in owners.items() if len(found) > 1
        }
        assert not shared
