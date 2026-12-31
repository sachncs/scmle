"""Tests for the auditable incident workflow."""

import pytest

from scmle.contracts import observability
from scmle.monitoring import incidents
from scmle.monitoring import slo


class TestIncidents:
    """The incidents tests."""

    @staticmethod
    def evaluation() -> slo.Assessment:
        """Build one breached SLO evaluation."""
        target = slo.Slo(
            name="latency",
            metric="p95_latency_ms",
            kind=observability.Indicator.LATENCY,
            maximum=250.0,
            window=7,
            samples=1,
            owner="ml-on-call",
            runbook="https://runbooks.example/latency",
            route="on-call",
        )
        sample = observability.Sample(
            name="p95_latency_ms",
            kind=observability.Indicator.LATENCY,
            value=400.0,
            unit="ms",
            timestamp="2026-10-20T12:00:00+00:00",
        )
        return slo.Assessment.evaluate(
            target, (sample,), observed_at="2026-10-20T12:00:00+00:00"
        )

    @staticmethod
    def open_incident(workflow: incidents.Incidents) -> incidents.Incident:
        """Open the shared fixture incident."""
        return workflow.open(
            TestIncidents.evaluation(),
            opened_at="2026-10-20T12:01:00+00:00",
            run_id="run-42",
            rollback_target="model-previous",
        )

    def test_workflow_is_idempotent_and_preserves_runbook_and_rollback(
        self, tmp_path
    ):
        # Enforces website/src/pages/docs/operations.astro:122.
        workflow = incidents.Incidents(tmp_path / "incidents.jsonl")
        first = self.open_incident(workflow)
        second = self.open_incident(workflow)

        assert first == second
        assert first.status is incidents.Phase.OPEN
        assert first.run == "run-42"
        assert first.rollback == "model-previous"
        assert len(workflow.read()) == 1

    def test_workflow_requires_acknowledgement_before_evidence_backed_resolution(
        self,
        tmp_path,
    ):
        workflow = incidents.Incidents(tmp_path / "incidents.jsonl")
        opened = self.open_incident(workflow)

        with pytest.raises(ValueError, match="acknowledged"):
            workflow.resolve(
                opened.identifier,
                actor="operator",
                resolved_at="2026-10-20T12:03:00+00:00",
                resolution="rolled back",
                evidence_digest="sha256:fix",
            )

        acknowledged = workflow.acknowledge(
            opened.identifier,
            actor="operator",
            acknowledged_at="2026-10-20T12:02:00+00:00",
        )
        resolved = workflow.resolve(
            opened.identifier,
            actor="operator",
            resolved_at="2026-10-20T12:03:00+00:00",
            resolution="rolled back to the previous model",
            evidence_digest="sha256:fix",
        )

        assert acknowledged.status is incidents.Phase.ACKNOWLEDGED
        assert resolved.status is incidents.Phase.RESOLVED
        assert resolved.digests["evidence"] == "sha256:fix"
        assert (
            workflow.resolve(
                opened.identifier,
                actor="another-operator",
                resolved_at="2026-10-20T12:04:00+00:00",
                resolution="duplicate retry",
                evidence_digest="sha256:other",
            )
            == resolved
        )

    def test_tampered_or_reordered_journal_fails_closed(self, tmp_path):
        # Enforces website/src/pages/docs/operations.astro:122.
        path = tmp_path / "incidents.jsonl"
        workflow = incidents.Incidents(path)
        self.open_incident(workflow)
        original = path.read_text(encoding="utf-8")
        path.write_text(
            original.replace('"status":"open"', '"status":"resolved"'),
            encoding="utf-8",
        )

        with pytest.raises(ValueError, match="digest"):
            workflow.records()

    def test_a_valid_digest_cannot_hide_an_invalid_transition(self, tmp_path):
        workflow = incidents.Incidents(tmp_path / "incidents.jsonl")
        opened = self.open_incident(workflow)
        workflow.log("resolved", opened)

        with pytest.raises(ValueError, match="event type"):
            workflow.records()

    def test_passing_evaluation_cannot_open_an_incident(self, tmp_path):
        current = self.evaluation()
        passing = slo.Assessment(
            target=current.target,
            observed=current.observed,
            status=slo.Status.PASS,
            samples=1,
            windowed=1,
            maximum=100.0,
            remaining=0.6,
            reason="maximum 100 is within 250",
        )

        with pytest.raises(ValueError, match="passing"):
            incidents.Incidents(tmp_path / "incidents.jsonl").open(
                passing,
                opened_at="2026-10-20T12:01:00+00:00",
                run_id="run-42",
                rollback_target="model-previous",
            )

    @pytest.mark.parametrize(
        ("status", "changes", "message"),
        [
            (
                incidents.Phase.OPEN,
                {
                    "acknowledged": "2026-10-20T12:02:00+00:00",
                    "acknowledger": "alex",
                },
                "must not have acknowledgement",
            ),
            (incidents.Phase.ACKNOWLEDGED, {}, "require acknowledgement"),
            (incidents.Phase.RESOLVED, {}, "require resolution"),
        ],
    )
    def test_each_phase_refuses_fields_that_do_not_fit_it(
        self, tmp_path, status, changes, message
    ):
        opened = self.open_incident(
            incidents.Incidents(tmp_path / "incidents.jsonl")
        )
        record = {**opened.encode(), "status": status.value, **changes}

        with pytest.raises(ValueError, match=message):
            incidents.Incident.decode(record)
