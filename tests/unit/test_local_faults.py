"""Tests for the controlled local reliability fault executor."""

from pathlib import Path
from urllib.parse import urlparse
from urllib.request import url2pathname

import pytest

from scmle.contracts import reliability
import scmle.governance.reliability
from scmle.rehearsal import local_faults


class TestLocalFaults:
    """The local faults tests."""

    def test_local_executor_passes_every_declared_scenario(self, tmp_path):
        """Every local scenario must satisfy its complete evidence contract.

        Also enforces website/src/pages/docs/operations.astro:193.
        """
        root = tmp_path / "local-faults"
        executor = local_faults.Executor(root=root)
        registry = reliability.Registry.prerelease()
        harness = scmle.governance.reliability.Harness(
            registry,
            root / "evidence",
            execution="local-fault-run",
            reviewer="local-release-rehearsal",
            recorded="2026-10-20T12:00:00+00:00",
        )

        for scenario in reliability.Contingency:
            plan = harness.run(scenario, executor.execute)

            assert plan.verification is reliability.Verification.PASSED
            assert all(
                evidence.outcome is reliability.Outcome.SAFE_OUTCOME_OBSERVED
                for evidence in plan.evidence
            )
            assert all(
                Path(url2pathname(urlparse(evidence.uri).path)).exists()
                for evidence in plan.evidence
            )

    @pytest.mark.parametrize("scenario", tuple(reliability.Contingency))
    def test_local_executor_returns_declared_evidence_only(
        self, tmp_path, scenario
    ):
        """A scenario cannot pass by omitting or inventing evidence types."""
        executor = local_faults.Executor(root=tmp_path / scenario.value)
        artifacts = executor.execute(scenario)
        plan = next(
            plan
            for plan in reliability.Plan.drills()
            if plan.scenario is scenario
        )

        assert tuple(item.kind for item in artifacts) == (plan.requirements)

    def test_local_executor_rejects_unknown_scenario(self, tmp_path):
        """The executor validates the typed scenario boundary."""
        executor = local_faults.Executor(root=tmp_path)

        with pytest.raises(TypeError, match="Contingency"):
            executor.execute("process_death")  # type: ignore[arg-type]

    def test_local_resource_injectors_do_not_fill_or_allocate_the_host(
        self, tmp_path
    ):
        """Disk and memory exercises remain bounded controlled failures."""
        executor = local_faults.Executor(root=tmp_path)

        executor.execute(reliability.Contingency.DISK_FULL)
        executor.execute(reliability.Contingency.MEMORY_EXHAUSTION)

        files = tuple(path for path in tmp_path.rglob("*") if path.is_file())
        assert all(path.stat().st_size < 1_000_000 for path in files)
