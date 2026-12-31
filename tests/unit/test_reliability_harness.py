"""Tests for durable fault-injection evidence recording."""

import hashlib

import pytest

from scmle.contracts import errors
from scmle.contracts import reliability
import scmle.governance.reliability


class TestReliabilityHarness:
    """The reliability harness tests."""

    @staticmethod
    def artifact(evidence_type: str) -> scmle.governance.reliability.Emission:
        """Build a safe fixture artifact for one requirement."""
        return scmle.governance.reliability.Emission(
            kind=evidence_type,
            content=f"observed:{evidence_type}".encode(),
            outcome=reliability.Outcome.SAFE_OUTCOME_OBSERVED,
            observation="safe outcome observed in the injected execution",
        )

    @staticmethod
    def harness(tmp_path):
        """Build a complete plan and deterministic evidence writer."""
        return scmle.governance.reliability.Harness(
            reliability.Registry.prerelease(),
            tmp_path,
            execution="fault-run-001",
            reviewer="reliability-reviewer",
            recorded="2026-10-20T10:00:00+00:00",
        )

    def test_harness_persists_digest_bound_evidence_and_passes_scenario(
        self, tmp_path
    ):
        runner = self.harness(tmp_path)
        scenario = reliability.Contingency.PARTIAL_WRITE
        requirements = runner.registry.plans[scenario].requirements

        plan = runner.run(
            scenario,
            lambda current_scenario: tuple(map(self.artifact, requirements)),
        )

        assert plan.verification is reliability.Verification.PASSED
        for evidence in plan.evidence:
            path = tmp_path / evidence.uri.rsplit("/", 1)[-1]
            assert path.exists()
            assert (
                evidence.digests["artifact"]
                == hashlib.sha256(path.read_bytes()).hexdigest()
            )

    def test_harness_keeps_partial_executor_output_inconclusive(self, tmp_path):
        runner = self.harness(tmp_path)
        scenario = reliability.Contingency.INVALID_SIGNATURE

        plan = runner.run(
            scenario,
            lambda current_scenario: (self.artifact("signature_tampering"),),
        )

        assert plan.verification is reliability.Verification.INCONCLUSIVE

    def test_harness_rejects_duplicate_evidence_before_writing(self, tmp_path):
        """Duplicate evidence cannot overwrite a previously emitted artifact."""
        runner = self.harness(tmp_path)
        scenario = reliability.Contingency.INVALID_SIGNATURE

        with pytest.raises(ValueError, match="duplicate evidence types"):
            runner.run(
                scenario,
                lambda current_scenario: (
                    self.artifact("signature_tampering"),
                    self.artifact("signature_tampering"),
                ),
            )

        assert not list(tmp_path.iterdir())

    def test_harness_rejects_unexpected_evidence_before_writing(self, tmp_path):
        """Evidence names outside the scenario's expected set leave no artifacts."""
        runner = self.harness(tmp_path)
        scenario = reliability.Contingency.INVALID_SIGNATURE

        with pytest.raises(ValueError, match="unexpected=unexpected"):
            runner.run(
                scenario,
                lambda current_scenario: (
                    self.artifact("signature_tampering"),
                    self.artifact("verification_failure"),
                    self.artifact("quarantine_record"),
                    self.artifact("unexpected"),
                ),
            )

        assert not list(tmp_path.iterdir())

    def test_harness_wraps_executor_failure_without_claiming_evidence(
        self, tmp_path
    ):
        runner = self.harness(tmp_path)

        def fail(scenario: reliability.Contingency):
            del scenario
            raise OSError("worker disappeared")

        with pytest.raises(errors.ReliabilityError, match="before evidence"):
            runner.run(reliability.Contingency.WORKER_LOSS, fail)
        assert not list(tmp_path.iterdir())

    def test_harness_rejects_path_injection_in_evidence_name(self, tmp_path):
        with pytest.raises(ValueError, match="path-safe"):
            scmle.governance.reliability.Emission(
                kind="../escape",
                content=b"evidence",
                outcome=reliability.Outcome.INCONCLUSIVE,
                observation="not enough evidence",
            )
