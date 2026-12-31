"""Tests for evidence-backed release evaluation."""

import dataclasses
import json

import pytest

from scmle.contracts import evaluation
from scmle.contracts import evidence
from scmle.contracts import tasks
from scmle.evaluation.release import assessment
from scmle.evaluation.release import guard
from scmle.evaluation.release.finding import Kind
from scmle.evaluation.release.finding import Readiness
from scmle.evaluation.release.finding import Tally
from scmle.evaluation.release.verdict import Scorecard
from scmle.evaluation.release.verdict import Verdict


class ReleaseEvaluation:
    """Fixtures and helpers the release evaluation tests share."""

    @staticmethod
    def make_record(
        criterion: str,
        result: evidence.Outcome = evidence.Outcome.PASS,
        decision: evidence.Disposition = evidence.Disposition.ACCEPTED,
    ) -> evidence.Record:
        """Build a complete evidence record for the release fixtures."""
        return evidence.Record(
            criterion=criterion,
            claim=f"evidence for {criterion}",
            scope={"release": "beta"},
            inputs={"run": "sha256:run"},
            command="uv run pytest tests/unit/test_release_evaluation.py",
            artifact={"path": f"{criterion}.json", "digest": "sha256:item"},
            result=result,
            reviewer="release-reviewer",
            observed="2026-10-20T12:00:00+00:00",
            limitations=("Fixture evidence is local and synthetic.",),
            decision=decision,
        )

    @staticmethod
    def make_policy(
        *,
        fairness: bool = False,
        diagnostic_action: evaluation.Remedy = evaluation.Remedy.BLOCK,
    ) -> evaluation.Criteria:
        """Build a binary policy with representative release gates."""
        fairness_policy = (
            evaluation.Fairness(
                method=evaluation.Technique.GROUP_REPORT,
                sensitive=("group",),
                metrics=("demographic_parity_difference",),
            )
            if fairness
            else evaluation.Fairness(method=evaluation.Technique.NONE)
        )
        fairness_gates = (
            (
                evaluation.Equity(
                    metric="demographic_parity_difference",
                    maximum=0.10,
                    evidence=("fairness.report",),
                ),
            )
            if fairness
            else ()
        )
        diagnostic_gates: tuple[evaluation.Requirement, ...] = (
            evaluation.Requirement(
                name="metric_uncertainty",
                action=diagnostic_action,
                evidence=("diagnostic.metric",),
            ),
        )
        if diagnostic_action is evaluation.Remedy.WARN:
            diagnostic_gates += (
                evaluation.Requirement(
                    name="robustness",
                    action=evaluation.Remedy.BLOCK,
                    evidence=("diagnostic.robustness",),
                ),
            )
        return evaluation.Criteria(
            task=tasks.Task.BINARY,
            metric="roc_auc",
            metrics=(
                evaluation.Declaration(
                    name="roc_auc", direction=evaluation.Orientation.MAXIMIZE
                ),
            ),
            uncertainty=evaluation.Uncertainty(method=evaluation.Method.NONE),
            calibration=evaluation.Calibration(
                method=evaluation.Procedure.NONE
            ),
            fairness=fairness_policy,
            small=evaluation.Subgroups(warning=30, blocking=10),
            explanations=evaluation.Explanations(
                availability=evaluation.Explicability.NONE
            ),
            release=evaluation.Gates(
                metrics=(
                    evaluation.Hurdle(
                        metric="roc_auc",
                        direction=evaluation.Orientation.MAXIMIZE,
                        threshold=0.75,
                    ),
                ),
                diagnostics=diagnostic_gates,
                evidence=("release.manifest",),
                fairness=fairness_gates,
            ),
        )

    @staticmethod
    def make_index(
        policy: evaluation.Criteria,
        *,
        result: evidence.Outcome = evidence.Outcome.PASS,
        decision: evidence.Disposition = evidence.Disposition.ACCEPTED,
    ) -> evidence.Index:
        """Build an index for every policy reference."""
        return evidence.Index(
            [
                ReleaseEvaluation.make_record(reference, result, decision)
                for reference in assessment.Assessment(
                    policy=policy
                ).citations()
            ]
        )


class TestReleaseEvaluation:
    """The release evaluation tests."""

    def test_release_evaluation_passes_and_serializes_deterministically(self):
        """A complete set of accepted evidence produces a stable pass."""
        policy = ReleaseEvaluation.make_policy()
        first = Verdict.assess(
            policy,
            {"roc_auc": 0.81},
            {"metric_uncertainty": {"estimate": 0.81}},
            ReleaseEvaluation.make_index(policy),
        )
        second = Verdict.assess(
            policy,
            {"roc_auc": 0.81},
            {"metric_uncertainty": {"estimate": 0.81}},
            ReleaseEvaluation.make_index(policy),
        )

        assert first.passed
        assert not first.blocked
        assert first.reasons == ()
        assert first == second
        assert json.loads(first.canonize())["passed"] is True

    def test_release_evidence_gate_requires_a_verified_signature(self):
        """A passing policy cannot bypass an unsigned evidence index.

        Also enforces website/src/pages/docs/evidence.astro:77.
        Also enforces website/src/pages/docs/operating-loop.astro:18.
        """
        policy = ReleaseEvaluation.make_policy()
        outcome = Verdict.assess(
            policy,
            {"roc_auc": 0.81},
            {"metric_uncertainty": {"estimate": 0.81}},
            ReleaseEvaluation.make_index(policy),
        )
        unsigned = ReleaseEvaluation.make_index(policy)
        blocked = guard.Countersignature(index=unsigned, verified=False).check(
            outcome
        )
        assert not blocked.passed
        assert any(
            finding.name == "release_evidence" for finding in blocked.findings
        )

        signed = ReleaseEvaluation.make_index(policy)
        signed.sign("evidence-key")
        accepted = guard.Countersignature(index=signed, verified=True).check(
            outcome
        )
        assert accepted == outcome

    def test_metric_failure_and_missing_evidence_block_release(self):
        """A failed metric and an absent required record are blocking findings.

        Also enforces website/src/pages/docs/evidence.astro:70.
        """
        policy = ReleaseEvaluation.make_policy()
        result = Verdict.assess(
            policy,
            {"roc_auc": 0.70},
            {"metric_uncertainty": {"estimate": 0.70}},
            evidence.Index(),
        )

        assert not result.passed
        assert any("roc_auc" in reason for reason in result.reasons)
        assert any("release.manifest" in reason for reason in result.reasons)
        assert any("diagnostic.metric" in reason for reason in result.reasons)

    def test_warning_diagnostic_failure_is_visible_but_not_blocking(self):
        """A declared warning remains a failed finding without blocking release.

        Also enforces website/src/pages/docs/evidence.astro:78.
        """
        policy = ReleaseEvaluation.make_policy(
            diagnostic_action=evaluation.Remedy.WARN
        )
        result = Verdict.assess(
            policy,
            {"roc_auc": 0.81},
            {
                "metric_uncertainty": {"error": "bootstrap failed"},
                "robustness": {"scenarios": {}},
            },
            ReleaseEvaluation.make_index(policy),
        )

        diagnostic = next(
            item for item in result.findings if item.kind is Kind.DIAGNOSTIC
        )
        assert not diagnostic.passed
        assert not diagnostic.blocking
        assert result.passed

    def test_a_declared_release_fairness_gate_is_refused(self):
        """The default fairness gate decides fairness; a declared one is refused."""
        policy = ReleaseEvaluation.make_policy(fairness=True)
        result = Verdict.assess(
            policy,
            {"roc_auc": 0.81},
            {"metric_uncertainty": {"estimate": 0.81}},
            ReleaseEvaluation.make_index(policy),
        )

        fairness = next(
            item for item in result.findings if item.kind is Kind.FAIRNESS
        )
        assert not fairness.passed and fairness.blocking
        assert "is refused" in fairness.reason
        assert "fairness.parity" in fairness.reason
        assert fairness.observed is None
        assert not result.passed
        assert (
            "fairness.report"
            not in assessment.Assessment(policy=policy).citations()
        )

    def test_unsupported_reports_and_unaccepted_evidence_block(self):
        """Unsupported report shapes and pending evidence cannot pass silently."""
        policy = ReleaseEvaluation.make_policy()
        result = Verdict.assess(
            policy,
            {"roc_auc": 0.81},
            {"metric_uncertainty": []},
            ReleaseEvaluation.make_index(
                policy,
                result=evidence.Outcome.PASS,
                decision=evidence.Disposition.REQUIRED,
            ),
        )

        assert not result.passed
        assert any("unsupported report" in reason for reason in result.reasons)
        assert any("not accepted" in reason for reason in result.reasons)

    def test_explanation_quality_threshold_is_a_blocking_release_gate(self):
        """A declared quality threshold must be present and pass."""
        policy = evaluation.Criteria.model_validate(
            {
                **dict(ReleaseEvaluation.make_policy()),
                "explanations": evaluation.Explanations(
                    availability=evaluation.Explicability.GLOBAL,
                    methods=("permutation_importance",),
                    evidence=("explanation.json",),
                    require_stability=True,
                    stability_threshold=0.8,
                ),
            }
        )
        reports = {
            "metric_uncertainty": {"estimate": 0.81},
            "permutation_importance": {"quality": {"stability_score": 0.75}},
        }

        result = Verdict.assess(
            policy,
            {"roc_auc": 0.81},
            reports,
            ReleaseEvaluation.make_index(policy),
        )

        finding = next(
            item for item in result.findings if item.kind is Kind.EXPLANATION
        )
        assert finding.name == "permutation_importance.stability"
        assert finding.observed == 0.75
        assert not finding.passed
        assert not result.passed

    def test_explanation_quality_release_gate_passes_with_valid_evidence(self):
        """A quality report above its declared threshold permits this gate."""
        policy = evaluation.Criteria.model_validate(
            {
                **dict(ReleaseEvaluation.make_policy()),
                "explanations": evaluation.Explanations(
                    availability=evaluation.Explicability.GLOBAL,
                    methods=("permutation_importance",),
                    evidence=("explanation.json",),
                    require_stability=True,
                    require_fidelity=True,
                    stability_threshold=0.8,
                    fidelity_threshold=0.9,
                ),
            }
        )
        reports = {
            "metric_uncertainty": {"estimate": 0.81},
            "permutation_importance": {
                "quality": {"stability_score": 0.95, "fidelity_score": 0.92}
            },
        }

        result = Verdict.assess(
            policy,
            {"roc_auc": 0.81},
            reports,
            ReleaseEvaluation.make_index(policy),
        )

        assert result.passed

    def test_release_is_blocked_when_fault_plan_is_unexecuted(self):
        """Statistical success does not override an unverified fault plan.

        Also enforces website/src/pages/docs/evidence.astro:82.
        Also enforces website/src/pages/docs/operations.astro:60.
        """
        outcome = Verdict.assess(
            ReleaseEvaluation.make_policy(),
            {"roc_auc": 0.81},
            {"metric_uncertainty": {"estimate": 0.81}},
            ReleaseEvaluation.make_index(ReleaseEvaluation.make_policy()),
        )

        blocked = guard.Faults(
            plan={
                "execution_status": "planned",
                "release_blocked": True,
            },
        ).check(outcome)

        finding = next(
            item for item in blocked.findings if item.kind is Kind.RELIABILITY
        )
        assert not blocked.passed
        assert finding.observed == "planned"

    def test_release_reliability_gate_requires_explicit_completed_plan(self):
        """Only an explicit completed, unblocked plan can pass this gate."""
        outcome = Verdict.assess(
            ReleaseEvaluation.make_policy(),
            {"roc_auc": 0.81},
            {"metric_uncertainty": {"estimate": 0.81}},
            ReleaseEvaluation.make_index(ReleaseEvaluation.make_policy()),
        )

        assert (
            guard.Faults(
                plan={"execution_status": "passed", "release_blocked": False},
            ).check(outcome)
            == outcome
        )

    def test_results_are_immutable_and_findings_are_sorted(self):
        """The public result cannot be mutated and serializes in stable order."""
        policy = ReleaseEvaluation.make_policy()
        result = Verdict.assess(
            policy,
            {"roc_auc": 0.81, "unexpected": 1.0},
            {"metric_uncertainty": {"estimate": 0.81}},
            ReleaseEvaluation.make_index(policy),
        )

        with pytest.raises(dataclasses.FrozenInstanceError):
            result.passed = True  # type: ignore[misc]
        assert list(result.findings) == sorted(
            result.findings,
            key=lambda item: (item.kind.value, item.name, item.reason),
        )

    def test_readiness_summary_counts_findings_and_serializes_deterministically(
        self,
    ):
        """A readiness summary exposes stable aggregate and per-kind counts."""
        policy = ReleaseEvaluation.make_policy(
            diagnostic_action=evaluation.Remedy.WARN
        )
        result = Verdict.assess(
            policy,
            {"roc_auc": 0.81},
            {
                "metric_uncertainty": {"error": "bootstrap failed"},
                "robustness": {"scenarios": {}},
            },
            ReleaseEvaluation.make_index(policy),
        )

        summary = result.tally()

        assert summary.status is Readiness.READY
        assert summary.total_findings == 6
        assert summary.passed_findings == 5
        assert summary.failed_findings == 1
        assert summary.findings == 5
        assert summary.failures == 0
        assert summary.warnings == 1
        assert summary.kinds["diagnostic"] == Tally(
            total=2, passed=1, failed=1, blocking=1, failures=0
        )
        assert set(summary.kinds) == {kind.value for kind in Kind}
        assert json.loads(summary.canonize()) == summary.encode()
        assert summary.canonize() == result.tally().canonize()
        assert result.encode()["readiness"] == summary.encode()

    def test_blocked_readiness_summary_distinguishes_blocking_failures(self):
        """A failed blocking finding produces an explicit blocked status.

        Also enforces website/src/pages/docs/evidence.astro:78.
        """
        policy = ReleaseEvaluation.make_policy()
        result = Verdict.assess(
            policy,
            {"roc_auc": 0.70},
            {"metric_uncertainty": {"estimate": 0.70}},
            ReleaseEvaluation.make_index(policy),
        )

        summary = result.tally()

        assert summary.status is Readiness.BLOCKED
        assert summary.failed_findings == 1 + len(
            [
                item
                for item in result.findings
                if item.kind is Kind.EVIDENCE and not item.passed
            ]
        )
        assert summary.failures == summary.failed_findings
        assert summary.kinds["metric"].failures == 1

    @pytest.mark.parametrize(
        ("field", "value", "message"),
        [
            ("status", Readiness.READY, "status"),
            ("total_findings", 2, "total_findings"),
            ("kinds", {}, "counts_by_kind"),
        ],
    )
    def test_readiness_summary_rejects_inconsistent_values(
        self, field: str, value: object, message: str
    ):
        """Summary construction fails closed when its counts are inconsistent."""
        values: dict[str, object] = {
            "task": "binary_classification",
            "policy": 1,
            "status": Readiness.BLOCKED,
            "total_findings": 1,
            "passed_findings": 0,
            "failed_findings": 1,
            "findings": 1,
            "failures": 1,
            "warnings": 0,
            "kinds": {
                kind.value: Tally(
                    total=1 if kind is Kind.METRIC else 0,
                    passed=0,
                    failed=1 if kind is Kind.METRIC else 0,
                    blocking=1 if kind is Kind.METRIC else 0,
                    failures=(1 if kind is Kind.METRIC else 0),
                )
                for kind in Kind
            },
        }
        values[field] = value

        with pytest.raises((TypeError, ValueError), match=message):
            Scorecard(**values)  # type: ignore[arg-type]

    def test_attestation_gate_requires_a_signed_release_record(self):
        """A release record without an HMAC signature fails closed.

        Also enforces website/src/pages/docs/evidence.astro:77.
        Also enforces website/src/pages/docs/operations.astro:60.
        """
        outcome = Verdict(
            task="classification",
            policy=1,
            passed=True,
            findings=(),
            reasons=(),
        )

        blocked = guard.Attestation(record={}, verified=True).check(outcome)
        unchecked = guard.Attestation(
            record={
                "signature": {"algorithm": "hmac-sha256", "value": "digest"}
            },
            verified=False,
        ).check(outcome)
        assert not unchecked.passed
        signed = guard.Attestation(
            record={
                "signature": {
                    "algorithm": "hmac-sha256",
                    "value": "digest",
                }
            },
            verified=True,
        ).check(outcome)

        assert not blocked.passed
        assert blocked.findings[-1].kind is Kind.SECURITY
        assert signed is outcome

    def test_attestation_gate_rejects_a_tampered_signature(self):
        """A present signature is insufficient when verification fails.

        Also enforces website/src/pages/docs/operations.astro:60.
        """
        outcome = Verdict(
            task="classification",
            policy=1,
            passed=True,
            findings=(),
            reasons=(),
        )

        blocked = guard.Attestation(
            record={
                "signature": {
                    "algorithm": "hmac-sha256",
                    "value": "tampered",
                }
            },
            verified=False,
        ).check(outcome)

        assert not blocked.passed
        assert blocked.findings[-1].observed == "invalid"
