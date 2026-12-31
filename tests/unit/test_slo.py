"""Tests for service-level objective contracts."""

import pytest

from scmle.contracts import observability
from scmle.monitoring import slo


class Slo:
    """Fixtures and helpers the slo tests share."""

    @staticmethod
    def target() -> slo.Slo:
        """Build a target with an explicit operational response path."""
        return slo.Slo(
            name="prediction-latency",
            metric="p95_latency_ms",
            kind=observability.Indicator.LATENCY,
            maximum=250.0,
            window=7,
            samples=2,
            owner="ml-on-call",
            runbook="https://runbooks.example/prediction-latency",
            route="on-call",
        )

    @staticmethod
    def metric(value: float, timestamp: str) -> observability.Sample:
        """Build a timestamped latency observation."""
        return observability.Sample(
            name="p95_latency_ms",
            kind=observability.Indicator.LATENCY,
            value=value,
            unit="ms",
            timestamp=timestamp,
        )


class TestSlo:
    """The slo tests."""

    def test_slo_passes_and_records_owner_runbook_and_budget(self):
        """A complete healthy window is auditable by an operator."""
        result = slo.Assessment.evaluate(
            Slo.target(),
            (
                Slo.metric(100.0, "2026-10-19T12:00:00+00:00"),
                Slo.metric(200.0, "2026-10-20T12:00:00+00:00"),
            ),
            observed_at="2026-10-20T12:00:00+00:00",
        )

        assert result.status is slo.Status.PASS
        assert result.required is False
        assert result.remaining == pytest.approx(0.2)
        assert result.encode()["owner"] == "ml-on-call"

    def test_slo_breach_preserves_incident_path_and_uses_worst_sample(self):
        """One bad observation cannot be averaged away.

        Also enforces website/src/pages/docs/operations.astro:99.
        Also enforces website/src/pages/docs/operations.astro:8.
        """
        result = slo.Assessment.evaluate(
            Slo.target(),
            (
                Slo.metric(100.0, "2026-10-19T12:00:00+00:00"),
                Slo.metric(400.0, "2026-10-20T12:00:00+00:00"),
            ),
            observed_at="2026-10-20T12:00:00+00:00",
        )

        assert result.status is slo.Status.BREACHED
        assert result.required
        assert result.target.runbook.endswith("prediction-latency")
        assert result.maximum == 400.0

    def test_slo_is_not_green_when_data_is_missing_or_future(self):
        """Missing and temporally invalid telemetry fail closed.

        Also enforces website/src/pages/docs/operations.astro:64.
        """
        missing = slo.Assessment.evaluate(
            Slo.target(),
            (Slo.metric(100.0, "2026-10-20T12:00:00+00:00"),),
            observed_at="2026-10-20T12:00:00+00:00",
        )
        future = slo.Assessment.evaluate(
            Slo.target(),
            (
                Slo.metric(100.0, "2026-10-19T12:00:00+00:00"),
                Slo.metric(100.0, "2026-10-21T12:00:00+00:00"),
            ),
            observed_at="2026-10-20T12:00:00+00:00",
        )

        assert missing.status is slo.Status.INSUFFICIENT_DATA
        assert missing.required
        assert future.status is slo.Status.INVALID
        assert future.required

    def test_slo_rejects_missing_operational_metadata_and_invalid_limits(self):
        """An SLO without an owner or runbook is not an operating contract."""
        with pytest.raises(ValueError, match="owner"):
            slo.Slo(
                name="latency",
                metric="p95_latency_ms",
                kind=observability.Indicator.LATENCY,
                maximum=250.0,
                window=7,
                samples=1,
                owner="",
                runbook="runbook",
                route="on-call",
            )
        with pytest.raises(ValueError, match="maximum"):
            slo.Slo(
                name="latency",
                metric="p95_latency_ms",
                kind=observability.Indicator.LATENCY,
                maximum=-1.0,
                window=7,
                samples=1,
                owner="owner",
                runbook="runbook",
                route="on-call",
            )
