"""Human-approval gates inside the orchestrator."""

import json
import pathlib

import pytest
import support

import scmle.api.project
from scmle.contracts import errors
from scmle.pipeline import policies
from scmle.runtime import state
import scmle.runtime.state


class TestCheckpoints:
    """The checkpoints tests."""

    @staticmethod
    def project(frame, tmp_path, *gates):
        return support.make_project(
            frame,
            "y",
            budget=300,
            directory=tmp_path,
            checkpoints=tuple(gates),
        )

    @staticmethod
    def kinds(run_dir):
        lines = (
            (pathlib.Path(run_dir) / "events.jsonl").read_text().splitlines()
        )
        return [json.loads(line) for line in lines]

    def test_auto_approval_runs_and_audits_both_gates(
        self, binary_frame, tmp_path
    ):
        approve = policies.Callback(lambda review: True)
        result = self.project(binary_frame, tmp_path, approve).run()
        events = self.kinds(result.directory)
        approvals = [e for e in events if e["kind"] == "policy.approved"]
        assert [a["data"]["gate"] for a in approvals] == [
            "PLANNING",
            "SELECTING",
        ]
        assert all(a["data"]["reviewer"] == "callback" for a in approvals)

    def test_reviewers_see_the_plan_and_the_selection(
        self, binary_frame, tmp_path
    ):
        seen = []

        def decide(review):
            seen.append(review)
            return True

        self.project(binary_frame, tmp_path, policies.Callback(decide)).run()
        plan_review, selection_review = seen
        assert plan_review.gate is state.Progress.PLANNING
        assert "Candidates:" in plan_review.summary
        assert plan_review.details["candidates"]
        assert selection_review.gate is state.Progress.SELECTING
        assert "test set is still locked" in selection_review.summary
        assert selection_review.details["status"] == "ok"

    def test_rejecting_the_plan_stops_before_any_training(
        self, binary_frame, tmp_path
    ):
        # Enforces README.md:151.
        # Enforces website/src/pages/index.astro:326.
        reject = policies.Callback(
            lambda review: policies.Approval(
                approved=False, reviewer="alice", reason="too many models"
            ),
            gates=frozenset({scmle.runtime.state.Progress.PLANNING}),
        )
        with pytest.raises(
            errors.BlockedError, match="alice: too many models"
        ) as caught:
            self.project(binary_frame, tmp_path, reject).run()
        run_dir = pathlib.Path(caught.value.details["run_dir"])
        events = self.kinds(run_dir)
        assert events[-1]["kind"] == "state.BLOCKED"
        assert any(
            e["kind"] == "policy.rejected" and e["data"]["reviewer"] == "alice"
            for e in events
        )
        assert not (run_dir / "trials").exists()

    def test_rejecting_the_selection_keeps_the_test_set_locked(
        self, binary_frame, tmp_path
    ):
        # Enforces docs/WHEN_THINGS_GO_WRONG.md:83.
        # Enforces website/src/learn/when-things-go-wrong.html:50.
        reject = policies.Callback(
            lambda review: (
                review.gate is not scmle.runtime.state.Progress.SELECTING
            )
        )
        with pytest.raises(
            errors.BlockedError, match="SELECTING not approved"
        ) as caught:
            self.project(binary_frame, tmp_path, reject).run()
        run_dir = pathlib.Path(caught.value.details["run_dir"])
        names = [e["kind"] for e in self.kinds(run_dir)]
        assert "selection.frozen" in names
        assert "test.opened" not in names
        assert not (run_dir / "evaluation.json").exists()

    def test_every_checkpoint_must_approve(self, binary_frame, tmp_path):
        yes = policies.Callback(lambda review: True)
        no = policies.Callback(
            lambda review: policies.Approval(
                approved=False, reviewer="bob", reason="veto"
            ),
            gates=frozenset({scmle.runtime.state.Progress.SELECTING}),
        )
        with pytest.raises(errors.BlockedError, match="bob"):
            self.project(binary_frame, tmp_path, yes, no).run()

    def test_a_blocked_run_can_be_resumed_once_approved(
        self, binary_frame, tmp_path
    ):
        gate = {"open": False}
        reviewer = policies.Callback(lambda review: gate["open"])
        first = self.project(binary_frame, tmp_path, reviewer)
        with pytest.raises(errors.BlockedError) as caught:
            first.run()
        gate["open"] = True
        resumed = first.orchestrator.resume(caught.value.details["run_dir"])
        assert resumed.state == "COMPLETED"
        names = [e["kind"] for e in self.kinds(resumed.directory)]
        assert "policy.rejected" in names and names.count("test.opened") == 1

    def test_checkpoints_do_not_change_results(self, binary_frame, tmp_path):
        plain = self.project(binary_frame, tmp_path / "a").run()
        approve = policies.Callback(lambda review: True)
        gated = self.project(binary_frame, tmp_path / "b", approve).run()
        assert gated.model == plain.model
        assert gated.evaluation["selected"]["score"] == pytest.approx(
            plain.evaluation["selected"]["score"]
        )
        assert isinstance(scmle.api.project.Project, type)
