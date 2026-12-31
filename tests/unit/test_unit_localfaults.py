"""Behaviour of each local fault scenario and the evidence it records."""

import errno
import hashlib
import json

import pytest

from scmle.contracts import errors
from scmle.contracts import reliability
from scmle.rehearsal.local_faults import executor
from scmle.rehearsal.local_faults import interruptions
from scmle.rehearsal.local_faults import provenance
from scmle.rehearsal.local_faults import resources
from scmle.rehearsal.local_faults import workspace


class TestUnitLocalfaults:
    """The unit localfaults tests."""

    @pytest.fixture
    def runner(self, tmp_path):
        return executor.Executor(root=tmp_path / "faults")

    @staticmethod
    def facts(artifacts):
        """Each artifact's evidence type with its recorded details."""
        found = {}
        for item in artifacts:
            record = json.loads(item.content)
            found[item.kind] = record["details"]
        return found

    # ---- workspace -------------------------------------------------------------

    def test_a_workspace_creates_and_resolves_its_root(self, tmp_path):
        made = workspace.Workspace(root=tmp_path / "a" / ".." / "b")
        assert made.root == (tmp_path / "b").resolve()
        assert made.root.is_dir()

    def test_an_artifact_is_compact_sorted_json_marked_safe(self, tmp_path):
        made = workspace.Workspace(root=tmp_path)
        item = made.artifact(
            reliability.Contingency.TIMEOUT, "kind", "seen", {"b": 1, "a": "é"}
        )
        assert item.content == (
            b'{"details":{"a":"\\u00e9","b":1},"evidence_type":"kind",'
            b'"observation":"seen","scenario":"timeout"}'
        )
        assert item.kind == "kind"
        assert item.observation == "seen"
        assert item.outcome is reliability.Outcome.SAFE_OUTCOME_OBSERVED

    def test_write_json_writes_compact_sorted_json(self, tmp_path):
        made = workspace.Workspace(root=tmp_path)
        made.write(tmp_path / "x.json", {"b": [1], "a": None})
        assert (tmp_path / "x.json").read_bytes() == b'{"a":null,"b":[1]}'

    def test_halt_terminates_a_sleeping_child(self, tmp_path):
        # Enforces website/src/pages/docs/operations.astro:193.
        terminated, code = workspace.Workspace(root=tmp_path).halt()
        assert terminated is True
        assert code != 0

    # ---- interruptions ---------------------------------------------------------

    def test_unreachable_always_fails_like_a_connector(self):
        with pytest.raises(OSError, match="controlled connector failure"):
            interruptions.Interruptions.unreachable()

    def test_process_death_keeps_the_checkpoint(self, runner):
        found = self.facts(runner.kill())
        assert list(found) == [
            "process_termination",
            "checkpoint_resume",
            "artifact_integrity",
        ]
        assert found["process_termination"]["terminated"] is True
        assert found["checkpoint_resume"] == {"restored_step": 3}
        checkpoint = runner.root / "process-death-checkpoint.json"
        assert json.loads(checkpoint.read_text()) == {
            "run_id": "local-process-death",
            "step": 3,
        }
        assert (
            found["artifact_integrity"]["sha256"]
            == hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        )

    def test_a_stale_checkpoint_is_rejected(self, runner):
        # Enforces website/src/pages/docs/operations.astro:19.
        # Enforces website/src/pages/docs/recovery.astro:11.
        found = self.facts(runner.rebind())
        assert found == {
            "checkpoint_identity": {"source": "source-old"},
            "stale_checkpoint_rejection": {"rejected": True},
            "run_state": {"state": "blocked_before_resume"},
        }
        assert (runner.root / "stale-checkpoint.json").is_file()

    def test_worker_loss_writes_one_event(self, runner):
        found = self.facts(runner.lose())
        assert found["idempotent_retry"] == {"event_count": 1}
        assert found["event_deduplication"] == {"event_ids": ["event-1"]}
        assert found["worker_termination"]["terminated"] is True
        output = json.loads((runner.root / "worker-output.json").read_text())
        assert output == {"event_ids": ["event-1"]}

    def test_a_timeout_is_cancelled_and_publishes_nothing(self, runner):
        # Enforces website/src/pages/docs/operations.astro:193.
        found = self.facts(runner.expire())
        assert found["timeout_injection"] == {"terminated": True}
        assert found["cancellation_record"] == {"state": "cancelled"}
        assert found["resource_error"] == {"public_result_exists": False}
        terminal = json.loads(
            (runner.root / "timeout-terminal.json").read_text()
        )
        assert terminal["state"] == "cancelled"

    def test_retries_are_exhausted_after_three_attempts(self, runner):
        # Enforces website/src/pages/docs/operations.astro:193.
        found = self.facts(runner.exhaust())
        assert found == {
            "retry_history": {"attempts": 3},
            "terminal_event": {"state": "retry_exhausted"},
            "partial_publication_check": {"public_result_exists": False},
        }
        terminal = json.loads((runner.root / "retry-terminal.json").read_text())
        assert terminal == {"attempts": 3, "state": "retry_exhausted"}

    # ---- resources -------------------------------------------------------------

    def test_resource_budgets_are_the_documented_constants(self):
        assert resources.DISK_BUDGET_BYTES == 8
        assert resources.MEMORY_BUDGET_BYTES == 1024
        assert resources.REQUIRED_DEPENDENCY == "numpy==2.3.0"
        assert resources.OBSERVED_DEPENDENCY == "numpy==2.4.0"

    def test_cap_refuses_only_a_payload_over_the_disk_budget(self):
        resources.Resources.cap(b"x" * 8)
        with pytest.raises(OSError) as caught:
            resources.Resources.cap(b"x" * 9)
        assert caught.value.errno == errno.ENOSPC

    def test_ration_refuses_only_an_allocation_over_the_budget(self):
        resources.Resources.ration(bytearray(1024))
        with pytest.raises(MemoryError, match="memory budget exhausted"):
            resources.Resources.ration(bytearray(1025))

    def test_a_full_disk_publishes_nothing(self, runner):
        found = self.facts(runner.fill())
        assert found == {
            "disk_capacity_exhaustion": {
                "errno": errno.ENOSPC,
                "rejected": True,
            },
            "artifact_integrity": {"public_artifact_exists": False},
            "resource_error": {"error": "ENOSPC"},
        }

    def test_a_corrupt_artifact_is_detected_and_quarantined(self, runner):
        found = self.facts(runner.corrupt())
        assert found["corruption_injection"] == {"changed": True}
        assert found["digest_mismatch"] == {
            "expected": hashlib.sha256(b"valid-artifact").hexdigest(),
            "actual": hashlib.sha256(b"corrupted-artifact").hexdigest(),
        }
        assert found["quarantine_record"] == {"quarantined": True}
        assert not (runner.root / "artifact.bin").exists()

    def test_memory_exhaustion_stops_just_past_the_budget(self, runner):
        found = self.facts(runner.starve())
        assert found["memory_pressure"] == {"rejected": True, "bytes": 1280}
        assert found["publication_absence"] == {"public_result_exists": False}
        assert found["resource_error"] == {"error": "MemoryError"}

    def test_a_partial_write_never_reaches_the_public_path(self, runner):
        # Enforces website/src/pages/docs/recovery.astro:11.
        found = self.facts(runner.truncate())
        assert found == {
            "write_interruption": {"temporary_exists": True},
            "atomicity_check": {"public_exists": False},
            "artifact_integrity": {"public_bytes": 0},
        }
        assert list(runner.root.iterdir()) == []

    def test_a_dependency_mismatch_blocks_the_run(self, runner):
        found = self.facts(runner.mismatch())
        assert found == {
            "environment_identity": {
                "required": "numpy==2.3.0",
                "observed": "numpy==2.4.0",
            },
            "dependency_rejection": {"rejected": True},
            "run_state": {"state": "blocked_before_execution"},
        }

    # ---- provenance ------------------------------------------------------------

    def test_a_tampered_signature_is_quarantined(self, runner):
        # Enforces website/src/pages/docs/operations.astro:193.
        # Enforces website/src/pages/docs/recovery.astro:11.
        found = self.facts(runner.forge())
        assert found == {
            "signature_tampering": {"rejected": True},
            "verification_failure": {"verified": False},
            "quarantine_record": {"quarantined": True},
        }
        record = json.loads(
            (runner.root / "quarantine-signature.json").read_text()
        )
        assert record == {"rejected": True, "state": "quarantined"}

    def test_a_duplicate_event_is_committed_once(self, runner):
        # Enforces website/src/pages/docs/operations.astro:178.
        found = self.facts(runner.duplicate())
        assert found["duplicate_event"]["first"] == ["event-1"]
        assert found["duplicate_event"]["second"] == ["event-1"]
        assert found["idempotency_key"] == {"accepted": ["event-1"]}
        assert found["state_transition"]["committed"] == ["event-1"]

    def test_an_incomplete_lineage_blocks_release(self, runner):
        # Enforces website/src/pages/docs/operations.astro:193.
        found = self.facts(runner.orphan())
        assert found == {
            "lineage_gap": {"rejected": True},
            "release_block": {"release_ready": False},
            "audit_record": {"node": "curation"},
        }

    def test_a_rejected_approval_blocks_release(self, runner):
        # Enforces website/src/pages/docs/operations.astro:193.
        found = self.facts(runner.reject())
        assert found == {
            "approval_rejection": {"rejected": True},
            "release_block": {"release_ready": False},
            "audit_record": {"reviewer": "independent-reviewer"},
        }

    def test_a_changed_snapshot_is_rejected(self, runner):
        # Enforces website/src/pages/docs/operations.astro:178.
        # Enforces website/src/pages/docs/recovery.astro:11.
        # Enforces website/src/pages/docs/recovery.astro:29.
        found = self.facts(runner.mutate())
        assert found == {
            "snapshot_digest_change": {"snapshot_id": "snapshot-1"},
            "run_invalidation": {"rejected": True},
            "lineage_record": {"release_ready": False},
        }

    def test_provenance_scenarios_live_on_the_workspace(self):
        assert issubclass(provenance.Provenance, workspace.Workspace)

    # ---- executor --------------------------------------------------------------

    @pytest.mark.parametrize("scenario", list(reliability.Contingency))
    def test_execute_returns_exactly_the_planned_evidence(
        self, runner, scenario
    ):
        artifacts = runner.execute(scenario)
        expected = next(
            plan.requirements
            for plan in reliability.Plan.drills()
            if plan.scenario is scenario
        )
        names = [item.kind for item in artifacts]
        assert sorted(names) == sorted(expected)
        assert len(names) == len(set(names))
        for item in artifacts:
            assert json.loads(item.content)["scenario"] == scenario.value

    def test_execute_refuses_a_value_that_is_not_a_scenario(self, runner):
        with pytest.raises(
            errors.KindError, match="scenario must be Contingency"
        ):
            runner.execute("timeout")

    def test_every_scenario_has_one_registered_handler(self):
        assert set(workspace.Workspace.handlers) == set(reliability.Contingency)
        assert all(
            callable(getattr(executor.Executor, name))
            for name in workspace.Workspace.handlers.values()
        )

    def test_a_second_handler_for_a_scenario_is_refused(self):
        with pytest.raises(errors.InputError, match="needs one handler"):

            class Again(workspace.Workspace):
                __slots__ = ()
                handles = {reliability.Contingency.TIMEOUT: "again"}

                def again(self):
                    return ()

        with pytest.raises(errors.InputError, match="needs one handler"):

            class Missing(workspace.Workspace):
                __slots__ = ()
                handles = {reliability.Contingency.TIMEOUT: "expire"}

    def test_a_handler_failure_is_reported_as_a_reliability_error(
        self, tmp_path
    ):
        class Broken(executor.Executor):
            __slots__ = ()

            def expire(self):
                raise OSError("boom")

        with pytest.raises(
            errors.ReliabilityError,
            match="local fault scenario failed: timeout",
        ):
            Broken(root=tmp_path).execute(reliability.Contingency.TIMEOUT)

    def test_evidence_other_than_the_plan_is_refused(self, tmp_path):
        class Short(executor.Executor):
            __slots__ = ()

            def expire(self):
                return super().expire()[:2]

        with pytest.raises(
            errors.ReliabilityError, match="scenario timeout returned evidence"
        ):
            Short(root=tmp_path).execute(reliability.Contingency.TIMEOUT)

    def test_repeated_evidence_is_refused(self, tmp_path):
        class Twice(executor.Executor):
            __slots__ = ()

            def expire(self):
                found = super().expire()
                return (*found, found[0])

        with pytest.raises(errors.ReliabilityError, match="expected"):
            Twice(root=tmp_path).execute(reliability.Contingency.TIMEOUT)
