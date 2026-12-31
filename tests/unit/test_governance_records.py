"""The governance and operations records write single-word keys (phase 5).

Each write-only record of the governance, deploy, monitoring, operations,
runners and workflow packages routes `encode` through its `KEYS` migration:
the new keys are written, and the downgrade gives back the version-1 layout, so a version-1
sample still reads where a reader exists. The self-hashing records (job,
workflow, alert id) and the signed promotion approval hash the version-1
layout, so the pinned digests below are the ones stored before the rename.
"""

from scmle.contracts import observability
from scmle.deploy import observation
from scmle.deploy import parity
from scmle.governance import escalation
from scmle.governance import registry
from scmle.monitoring import abtest
from scmle.monitoring import alerts
from scmle.monitoring import slo
import scmle.monitoring.observability
from scmle.operations import notify
from scmle.operations import recovery
from scmle.operations import respond
from scmle.operations.continuous import policies
from scmle.runners import base
from scmle.workflow import definition

NOW = "2026-01-01T00:00:00+00:00"
DIGEST = "sha256:" + "a" * 64
KEY = "governance-records-key"
WORKFLOW_DIGEST = (
    "5d9f8fa8a008d0718bce869589c548ed551578730bc44eb57da3ba881bf3d7c0"
)
JOB_DIGEST = "7f9f25072040c409ad824e3df462c4e0b515190100bd1eca547332549dcaa35b"
ALERT_ID = "ef33f54b7fca6323d9d9bbdc79f220112d13d4e6ca6ec1e80592525134418bb0"


class GovernanceRecords:
    """Fixtures and helpers the governance records tests share."""

    @staticmethod
    def seen() -> observation.Observation:
        return observation.Observation(
            provider="aws",
            service="serve",
            revision="serve:12",
            image_digest=DIGEST,
            ready=True,
            traffic=(observation.Traffic(revision="serve:12", percent=100),),
            observed=NOW,
        )

    @staticmethod
    def approval() -> registry.Sanction:
        return registry.Sanction(
            model="churn",
            version=3,
            content="9" * 64,
            reviewer="reviewer-1",
            decision=registry.Verdict.APPROVED,
            reason="evidence reviewed",
            evidence=("ticket-17",),
            approved=NOW,
        )

    @staticmethod
    def target() -> slo.Slo:
        return slo.Slo(
            name="latency",
            metric="p95_latency_ms",
            kind=observability.Indicator.LATENCY,
            maximum=200.0,
            window=7,
            samples=2,
            owner="ml-on-call",
            runbook="https://runbooks.example/latency",
            route="on-call",
        )

    @staticmethod
    def assessment() -> slo.Assessment:
        return slo.Assessment(
            target=GovernanceRecords.target(),
            observed=NOW,
            status=slo.Status.BREACHED,
            samples=3,
            windowed=2,
            maximum=300.0,
            remaining=0.0,
            reason="over",
        )

    @staticmethod
    def alert() -> alerts.Alert:
        return alerts.Alert.assemble(
            route="ops",
            severity="high",
            title="breach",
            details={"k": 1},
            evidence={"e": 2},
            created_at=NOW,
        )

    @staticmethod
    def delivery() -> notify.Delivery:
        return notify.Delivery(
            kind="pager",
            delivered=True,
            attempts=1,
            code=202,
            reason="delivered",
            idempotency="k-1",
        )

    @staticmethod
    def job() -> base.Job:
        return base.Job(
            identifier="run-1",
            name="train",
            project={"task": "binary", "target": "y"},
            identity="role",
        )


class Verdict:
    """Stands in for a classification: only its record is written."""

    def encode(self):
        return {"verdict": "none"}


# record, the written keys it gains, the version-1 keys it loses
CASES = {
    "observation": (
        GovernanceRecords.seen(),
        {"digests", "observed"},
        {"image_digest", "observed_at"},
    ),
    "parity": (
        parity.Parity(
            passed=True, records=1, error=0.0, tolerance=0.01, mismatches=()
        ),
        {"error"},
        {"max_probability_error"},
    ),
    "threshold": (
        escalation.Threshold(
            tau=0.5,
            coverage=0.9,
            risk=0.01,
            target=0.02,
            delta=0.05,
            weighted=False,
            steps=(),
        ),
        {"target"},
        {"r_star"},
    ),
    "approval": (
        GovernanceRecords.approval(),
        {"content", "approved"},
        {"content_id", "approved_at"},
    ),
    "abtest": (
        abtest.Comparison(
            metric="auc",
            control_score=0.7,
            treatment_score=0.8,
            advantage=0.1,
            interval=(0.0, 0.2),
            control_rows=10,
            treatment_rows=12,
            decision="adopt",
        ),
        {"scores", "rows"},
        {"control_score", "treatment_score", "control_rows", "treatment_rows"},
    ),
    "alert": (
        GovernanceRecords.alert(),
        {"identifier", "digests", "created"},
        {"alert_id", "evidence_digest", "created_at"},
    ),
    "alert delivery": (
        alerts.Delivery(
            alert="a" * 64,
            route="ops",
            status="delivered",
            attempts=1,
            reason="ok",
            observed=NOW,
        ),
        {"alert", "observed"},
        {"alert_id", "observed_at"},
    ),
    "observability": (
        scmle.monitoring.observability.Evaluation(
            passed=True,
            observed=NOW,
            signals=(),
            metrics=(),
            future=(),
            breaches=(),
        ),
        {"observed", "missing", "expired", "future", "breaches"},
        {
            "observed_at",
            "missing_signals",
            "expired_metrics",
            "future_metrics",
            "threshold_breaches",
        },
    ),
    "slo": (
        GovernanceRecords.target(),
        {"metric", "window", "samples", "route"},
        {"metric_name", "window_days", "minimum_samples", "alert_route"},
    ),
    "assessment": (
        GovernanceRecords.assessment(),
        {"observed", "samples", "windowed", "maximum", "remaining"},
        {
            "observed_at",
            "sample_count",
            "in_window_count",
            "observed_maximum",
            "error_budget_remaining",
            "incident_required",
        },
    ),
    "retrain": (
        policies.Decision(
            action="none",
            reasons=(),
            withheld="cooldown",
            escalation="e-1",
            challenger=None,
            retrain=False,
        ),
        {"withheld", "escalation", "retrain"},
        {"held_back", "escalation_id", "alarm_gates_retrain"},
    ),
    "notify": (
        GovernanceRecords.delivery(),
        {"code", "idempotency"},
        {"http_status", "idempotency_key"},
    ),
    "measurement": (
        recovery.Measurement(
            component="service", rto=1.5, lost=0, method="probe"
        ),
        {"rto", "rpo"},
        {"rto_seconds", "rpo_lost"},
    ),
    "outcome": (
        recovery.Outcome(fault="process_kill"),
        {"fault"},
        {"fault_id"},
    ),
    "response": (
        respond.Response(
            incident="i-1",
            classification=Verdict(),
            deliveries=(GovernanceRecords.delivery(),),
            digest="t" * 64,
            head="h" * 64,
        ),
        {"incident", "digests", "head"},
        {"incident_id", "telemetry_digest", "audit_head"},
    ),
    "job": (
        GovernanceRecords.job(),
        {"identifier", "timeout", "digests"},
        {"run_id", "timeout_seconds", "project_digest"},
    ),
    "step": (
        definition.Workflow.scaffold().step("train"),
        {"needs", "timeout", "budget", "concurrency", "expiry"},
        {
            "depends_on",
            "timeout_seconds",
            "cost_budget",
            "concurrency_group",
            "expires_seconds",
        },
    ),
    "workflow": (
        definition.Workflow.scaffold(),
        {"concurrency", "budget", "limits", "parallel"},
        {"max_concurrent_runs", "cost_budget", "group_limits", "max_parallel"},
    ),
}


class TestGovernanceRecords:
    """The governance records tests."""

    def test_the_assessment_names_the_incident_path_and_route_once(self):
        written = GovernanceRecords.assessment().encode()
        assert written["escalate"] is True
        assert written["alert_route"] == "on-call"
        assert written["target"]["route"] == "on-call"

    def test_the_workflow_steps_are_written_with_the_step_keys(self):
        written = definition.Workflow.scaffold().encode()
        train = next(s for s in written["steps"] if s["name"] == "train")
        assert train["needs"] == ["ingest"] and train["concurrency"] == "train"
        restored = definition.Workflow.spelling.read(written)
        assert restored["steps"][0]["depends_on"] == []
