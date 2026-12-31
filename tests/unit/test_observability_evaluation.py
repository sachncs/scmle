"""Tests for policy-driven observability evaluation."""

import pytest

from scmle.contracts import observability
from scmle.monitoring import events
import scmle.monitoring.observability


class TestObservabilityEvaluation:
    """The observability evaluation tests."""

    @staticmethod
    def make_policy() -> observability.Requirements:
        """Build a policy with one required signal and one upper bound."""
        return observability.Requirements(
            retention=30,
            signals=(observability.Indicator.LATENCY,),
            fields=("email",),
            thresholds={"latency_p95_ms": 250.0},
        )

    @staticmethod
    def make_metric(
        name: str = "latency_p95_ms",
        value: float = 100.0,
        kind: observability.Indicator = observability.Indicator.LATENCY,
        timestamp: str = "2026-10-20T10:00:00+00:00",
    ) -> observability.Sample:
        """Build a timestamped metric sample."""
        return observability.Sample(
            name=name,
            kind=kind,
            value=value,
            unit="ms",
            timestamp=timestamp,
        )

    def test_evaluation_passes_fresh_metrics_under_threshold(self):
        result = scmle.monitoring.observability.Evaluation.evaluate(
            [self.make_metric()],
            self.make_policy(),
            observed_at="2026-10-20T10:01:00+00:00",
        )

        assert result.passed
        assert result.encode()["breaches"] == []

    def test_evaluation_fails_closed_for_missing_stale_future_and_breached_metrics(
        self,
    ):
        # Enforces website/src/pages/docs/operations.astro:61.
        policy = observability.Requirements(
            retention=1,
            signals=(
                observability.Indicator.LATENCY,
                observability.Indicator.ERROR,
            ),
            fields=(),
            thresholds={"latency_p95_ms": 250.0},
        )
        metrics = [
            self.make_metric(value=300.0),
            self.make_metric(
                name="old_latency",
                timestamp="2026-10-18T09:00:00+00:00",
            ),
            self.make_metric(
                name="future_latency",
                timestamp="2026-10-20T11:00:00+00:00",
            ),
        ]

        result = scmle.monitoring.observability.Evaluation.evaluate(
            metrics,
            policy,
            observed_at="2026-10-20T10:00:00+00:00",
        )

        assert not result.passed
        assert result.signals == ("error",)
        assert result.metrics == ("old_latency",)
        assert result.future == ("future_latency",)
        assert result.breaches[0]["metric"] == "latency_p95_ms"

    def test_prediction_log_enforces_sidecar_retention_atomically(
        self, tmp_path
    ):
        policy = observability.Requirements(
            retention=1,
            signals=(observability.Indicator.LATENCY,),
            fields=(),
            thresholds={},
        )
        log = events.Journal(tmp_path / "predictions.jsonl", policy=policy)
        log.sidecar.write_text(
            '{"type":"inference","timestamp":"2026-10-18T10:00:00+00:00"}\n'
            '{"type":"inference","timestamp":"2026-10-20T10:00:00+00:00"}\n',
            encoding="utf-8",
        )

        result = log.purge("2026-10-20T10:00:00+00:00")

        assert result["removed"] == 1
        assert result["retained"] == 1
        assert log.sidecar.read_text(encoding="utf-8").count("inference") == 1

    def test_prediction_log_does_not_replace_malformed_sidecar(self, tmp_path):
        policy = self.make_policy()
        log = events.Journal(tmp_path / "predictions.jsonl", policy=policy)
        original = "not-json\n"
        log.sidecar.write_text(original, encoding="utf-8")

        with pytest.raises(ValueError):
            log.purge("2026-10-20T10:00:00+00:00")

        assert log.sidecar.read_text(encoding="utf-8") == original
