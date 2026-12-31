"""Tests for the default release gate set applied to the release verdict."""

import types

import pytest

from scmle.contracts import errors
from scmle.contracts import evaluation
from scmle.contracts import tasks
from scmle.evaluation import policies
from scmle.evaluation.holistic import assessment
from scmle.evaluation.holistic import gates
from scmle.evaluation.holistic import matrix
from scmle.evaluation.holistic import multiplicity
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict
from scmle.evaluation.release import finding
from scmle.evaluation.release import gating
from scmle.evaluation.release import guard
import scmle.evaluation.release.assessment
from scmle.evaluation.release.finding import Kind
from scmle.evaluation.release.verdict import Verdict
from scmle.pipeline.stages import packaging
from scmle.pipeline.stages import releasing


class Kit:
    """Builds verdicts, matrices and the gating over them."""

    def make(self, code: str, **changes: object) -> verdict.Verdict:
        fields = {
            "status": verdict.Status.PASS,
            "ids": (code,),
            "axis": verdict.Axis.FAIRNESS,
            "cost": verdict.Cost.CHEAP,
            "statistic": 0.3,
            "low": 0.2,
            "high": 0.4,
        }
        fields.update(changes)
        return verdict.Verdict(**fields)

    def table(self, monkeypatch, recorded, needs=None) -> matrix.Matrix:
        monkeypatch.setattr(probe.Probe, "registry", {})
        need = matrix.Requirement(task=tasks.Task.BINARY, needs=needs or {})
        return matrix.Matrix.build(
            recorded, task=tasks.Task.BINARY, requirement=need
        )

    def recorded(self, **verdicts: verdict.Verdict) -> dict:
        # The card reconciliation passes, so the strict card gate does not
        # block the cases that test another gate.
        reconciled = self.make("N2", axis=verdict.Axis.REPORTING)
        return {"reconciliation": reconciled, **verdicts}

    def gate(self, table, variables=None, optouts=None, required=False):
        return gating.Gating.configure(
            table,
            variables=variables or {},
            optouts=optouts or {},
            required=required,
        )

    def named(self, findings, name):
        return next(item for item in findings if item.name == name)


class TestFindings(Kit):
    def test_a_breach_names_gate_variable_value_and_interval(self, monkeypatch):
        table = self.table(monkeypatch, self.recorded(spd=self.make("C1")))
        found = self.gate(table).findings()
        breach = self.named(found, "fairness.C1")
        assert breach.kind is Kind.GATE
        assert not breach.passed and breach.blocking
        assert breach.interval == (0.2, 0.4)
        assert "parity=0.1" in breach.expected
        assert "gate 'fairness' failed on C1" in breach.reason
        assert "observed [0.2, 0.4]" in breach.reason
        assert breach.encode()["interval"] == [0.2, 0.4]

    def test_the_variables_come_from_the_release(self, monkeypatch):
        table = self.table(monkeypatch, self.recorded(spd=self.make("C1")))
        found = self.gate(table, {"parity": 0.5}).findings()
        assert not any(item.name == "fairness.C1" for item in found)
        fairness = self.named(found, "fairness")
        # C2-C4, C10 and C19 hold no verdict, so the gate is unassessable.
        assert not fairness.blocking
        assert "parity=0.5" in fairness.expected

    def test_an_unknown_variable_is_refused(self, monkeypatch):
        table = self.table(monkeypatch, self.recorded())
        with pytest.raises(errors.InputError, match="no release gate reads"):
            self.gate(table, {"stealth": 1.0})

    def test_an_optout_is_recorded_and_does_not_block(self, monkeypatch):
        table = self.table(monkeypatch, self.recorded(spd=self.make("C1")))
        gated = self.gate(table, optouts={"fairness": "audited offline"})
        breach = self.named(gated.findings(), "fairness.C1")
        assert not breach.passed and not breach.blocking
        assert "declared: audited offline" in breach.reason
        record = gated.assurance()
        assert record.optouts == {"fairness": "audited offline"}
        assert not record.blocked
        assert record.encode()["optouts"] == {"fairness": "audited offline"}

    def test_unassessable_fairness_blocks_the_claim_not_release(
        self, monkeypatch
    ):
        unpowered = self.make(
            "C19",
            status=verdict.Status.UNASSESSABLE,
            reason="group below the power rule",
            statistic=None,
            low=None,
            high=None,
        )
        table = self.table(monkeypatch, self.recorded(power=unpowered))
        relaxed = self.gate(table)
        fairness = self.named(relaxed.findings(), "fairness")
        assert not fairness.passed and not fairness.blocking
        assert relaxed.assurance().claims["fairness"] is False
        assert not relaxed.assurance().blocked
        required = self.gate(table, required=True)
        assert self.named(required.findings(), "fairness").blocking
        assert required.assurance().blocked

    def test_a_required_failed_cell_fails_coverage(self, monkeypatch):
        failed = self.make(
            "A1",
            status=verdict.Status.FAIL,
            axis=verdict.Axis.CORRECTNESS,
            threshold=verdict.Floor(name="floor", value=0.9),
        )
        table = self.table(
            monkeypatch,
            self.recorded(heldout=failed),
            needs={"A1": verdict.Axis.CORRECTNESS},
        )
        breach = self.named(self.gate(table).findings(), "coverage.A1")
        assert breach.blocking and not breach.passed
        assert "blocked=0" in breach.expected

    def test_the_card_gate_blocks_without_a_reconciliation(self, monkeypatch):
        table = self.table(monkeypatch, {})
        card = self.named(self.gate(table).findings(), "card")
        assert not card.passed and card.blocking

    def test_exempt_gates_are_recorded_not_found(self, monkeypatch):
        table = self.table(monkeypatch, self.recorded())
        gated = self.gate(table)
        exempt = gated.assurance().decision.exempt
        assert exempt["performance"] == "no metric floor declared"
        assert not any(item.name == "performance" for item in gated.findings())


class TestVerdict(Kit):
    def policy(self) -> evaluation.Criteria:
        return policies.Policy(
            task=tasks.Task.BINARY,
            metric="roc_auc",
            greater=True,
            criteria={"roc_auc": 0.5},
        ).derive()

    def test_a_gate_failure_blocks_and_survives_a_guard(self, monkeypatch):
        table = self.table(monkeypatch, self.recorded(spd=self.make("C1")))
        outcome = Verdict.assess(
            self.policy(), {}, {}, None, gating=self.gate(table)
        )
        assert outcome.blocked
        assert any("fairness" in reason for reason in outcome.reasons)
        assert outcome.encode()["assurance"]["blocked"] is True
        guarded = guard.Faults(plan=None).check(outcome)
        assert guarded.assurance == outcome.assurance

    def test_a_clean_matrix_passes(self, monkeypatch):
        table = self.table(monkeypatch, self.recorded())
        outcome = Verdict.assess(
            self.policy(), {}, {}, None, gating=self.gate(table)
        )
        assert outcome.tally().kinds["gate"].failures == 0
        assert not any(
            item.kind is Kind.GATE and item.blocking and not item.passed
            for item in outcome.findings
        )

    def test_without_gating_no_assurance_is_recorded(self):
        outcome = Verdict.assess(self.policy(), {}, {}, None)
        assert outcome.assurance is None
        assert "assurance" not in outcome.encode()

    def test_a_missing_assessment_blocks(self):
        outcome = Verdict.assess(self.policy(), {}, {}, None)
        blocked = guard.Holistic(assessed=False).check(outcome)
        assert blocked.blocked
        missing = self.named(blocked.findings, "assessment")
        assert missing.kind is Kind.INPUT and missing.blocking
        assert guard.Holistic(assessed=True).check(outcome) == outcome


class TestStage(Kit):
    def stored(self, table, variables=None, waivers=None) -> dict:
        found = assessment.Assessment(
            verdicts={},
            table=table,
            review=multiplicity.Multiplicity().review({}),
            decision=gates.Gates.default().rule(table),
            variables=variables or {},
            waivers=waivers or {},
        )
        return found.encode()

    def test_no_assessment_gives_no_gating(self):
        assert packaging.Packaging().gate({}) is None

    def test_the_gates_read_the_assessments_variables(self, monkeypatch):
        table = self.table(monkeypatch, self.recorded(spd=self.make("C1")))
        variables = {
            **tasks.Gates(floor=0.7).model_dump(),
            "parity": 0.3,
            "served": True,
            "published": True,
            "claimed": None,
        }
        evaluation_record = {
            releasing.ASSESSMENT: self.stored(
                table, variables, {"privacy": "no member data"}
            ),
            "explanation_evidence": {"shap": {}},
        }
        gated = packaging.Packaging().gate(evaluation_record)
        found = {gate.name: gate for gate in gated.rules.gates}
        assert found["fairness"].parity == 0.3
        assert found["performance"].floor == 0.7
        assert found["calibration"].served is True
        assert found["explanations"].published is True
        assert found["differential"].claimed is None
        assert found["fairness"].strict is releasing.REQUIRED
        assert gated.rules.optouts == {"privacy": "no member data"}
        # parity 0.3 holds the C1 interval [0.2, 0.4]: not breached.
        assert not any(item.name == "fairness.C1" for item in gated.findings())

    def test_the_release_facts_are_the_ones_the_card_was_ruled_with(
        self, monkeypatch
    ):
        # The audit ruled the card's gates with explanations published and
        # no probabilities served (a classifier without predict_proba). An
        # empty explanation record or a classifying task must not make the
        # release rule on other facts than the card states.
        table = self.table(monkeypatch, self.recorded(spd=self.make("C1")))
        variables = {"served": False, "published": True, "claimed": None}
        evaluation_record = {
            releasing.ASSESSMENT: self.stored(table, variables),
            "explanation_evidence": {},
        }
        gated = packaging.Packaging().gate(evaluation_record)
        found = {gate.name: gate for gate in gated.rules.gates}
        assert found["calibration"].served is False
        assert found["explanations"].published is True


class TestCatalogue(Kit):
    """The diagnostics a release gate may name, derived from what runs."""

    def test_the_retired_diagnostics_are_not_produced(self):
        names = releasing.Catalogue(task=tasks.Task.BINARY).names()
        # The report suite's and the holistic probes' diagnostics: the
        # probes replaced the robustness, adversarial validation and
        # fairness reports (I6, I1, C1-C4), which no longer run.
        assert {
            "metric_uncertainty",
            "slice_performance",
            "permutation_importance",
            "corruption_severity",
            "drift_domain",
            "fairness_parity",
        } <= names
        assert not {"robustness", "adversarial_validation", "fairness"} & names

    def test_the_names_follow_the_task(self):
        binary = releasing.Catalogue(task=tasks.Task.BINARY).names()
        regression = releasing.Catalogue(task=tasks.Task.REGRESSION).names()
        assert "classification_report" in binary
        assert "classification_report" not in regression
        assert "residuals" in regression
        assert "residuals" not in binary

    def test_an_opt_in_probe_runs_only_when_its_group_is_declared(self):
        task = tasks.Task.BINARY
        assert "triggers" not in releasing.Catalogue(task=task).names()
        declared = releasing.Catalogue(task=task, extended={"poisoning": 5.0})
        assert "triggers" in declared.names()

    def test_a_gate_on_a_probe_reads_its_verdict(self, monkeypatch):
        failed = self.make("I1", status=verdict.Status.FAIL)
        table = self.table(monkeypatch, self.recorded(drift_domain=failed))
        stored = assessment.Assessment(
            verdicts={"drift_domain": failed},
            table=table,
            review=multiplicity.Multiplicity().review({}),
            decision=gates.Gates.default().rule(table),
        ).encode()
        reports = releasing.Catalogue.verdicts({releasing.ASSESSMENT: stored})
        assert reports == {"drift_domain": failed.encode()}
        assert releasing.Catalogue.verdicts({}) == {}
        gate = evaluation.Requirement(
            name="drift_domain",
            action=evaluation.Remedy.BLOCK,
            evidence=("diagnostics/drift_domain.json",),
        )
        found = scmle.evaluation.release.assessment.Diagnostics(
            reports=reports
        ).adjudge(gate)
        assert not found.passed
        assert found.blocking
        assert found.reason == "diagnostic 'drift_domain' reported failure"

    def test_the_release_writes_the_reconciled_assessment(self, monkeypatch):
        written: dict[str, object] = {}
        store = types.SimpleNamespace(write=written.__setitem__)
        verdict_record = releasing.Verdict(policy=None, outcome={}, evidence={})
        monkeypatch.setattr(
            packaging.Packaging,
            "judge",
            lambda self, board, store, evaluation: verdict_record,
        )
        reconciled = {"verdicts": {}, "reconciliation": {"passed": True}}
        evaluation_record = {releasing.ASSESSMENT: reconciled}
        packaging.Packaging().release(object(), store, evaluation_record)
        assert written == {"diagnostics/assessment.json": reconciled}
        assert evaluation_record[releasing.ASSESSMENT] is reconciled
        written.clear()
        packaging.Packaging().release(object(), store, {})
        assert written == {}


class TestInterval:
    @pytest.mark.parametrize(
        "bad", [(0.4, 0.2), (0.1,), (0.1, float("nan")), (True, 1.0), "ab"]
    )
    def test_a_malformed_interval_is_refused(self, bad):
        with pytest.raises(errors.InputError, match="interval"):
            finding.Finding.bound(bad)

    def test_an_ordered_pair_is_kept_as_floats(self):
        assert finding.Finding.bound([0, 1]) == (0.0, 1.0)
        assert finding.Finding.bound(None) is None
        made = finding.Finding(
            kind=Kind.GATE,
            name="g",
            passed=True,
            blocking=True,
            reason="r",
            interval=(0.1, 0.2),
        )
        assert made.encode()["interval"] == [0.1, 0.2]
