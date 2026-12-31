"""Post-training steps that cannot stop are priced, timed and noted.

The diagnostics run under hard deadlines, but the final evaluation's other
steps and packaging (building, saving and certifying the bundle) run to
completion in the main process. On amazon_commerce_reviews (1,500 rows,
10,000 columns, 240 s budget) building the bundle took 5.7 s and certifying
it 12.2 s against a 12 s package share, the run ended past its budget, and
`within_limit`, read before packaging, still said True. These tests hold
the packaging work per column in the time the earlier steps leave, the
note a late stage writes, and the limits read after packaging.
"""

import json
import time
import types

import pytest
import support

from scmle.contracts import errors
from scmle.contracts import experiments
from scmle.contracts import tasks
from scmle.pipeline import orchestrator
from scmle.pipeline.stages import assessment
from scmle.pipeline.stages import cost
from scmle.pipeline.stages import pacing
from scmle.pipeline.stages import packaging
from scmle.pipeline.stages import profiling
from scmle.runtime import limits

WIDE = 10_000


class Ticks:
    """A clock that reads the seconds it is set to."""

    def __init__(self):
        self.seconds = 0.0

    def __call__(self):
        return self.seconds


class TestGuard:
    """The guard tests."""

    @staticmethod
    def watch(due, ticks, notes):
        return pacing.Watch(
            stage="PackageStage",
            due=due,
            forgo=lambda work, reason: notes.append((work, reason)),
            clock=ticks,
        )

    def test_a_stage_ending_in_time_writes_no_note(self):
        ticks, notes = Ticks(), []
        timed = self.watch(10.0, ticks, notes)
        with timed.lap("assemble"):
            ticks.seconds = 10.0 + limits.SLACK_SECONDS
        assert timed.close() is None
        assert notes == []
        assert timed.laps == {
            "assemble": pytest.approx(10.0 + limits.SLACK_SECONDS)
        }

    def test_a_stage_without_an_end_writes_no_note(self):
        ticks, notes = Ticks(), []
        timed = self.watch(None, ticks, notes)
        ticks.seconds = 1e6
        assert timed.close() is None
        assert notes == []

    def test_a_late_stage_names_its_steps_slowest_first(self):
        ticks, notes = Ticks(), []
        timed = self.watch(10.0, ticks, notes)

        def certify():
            ticks.seconds += 12.0
            return "certified"

        with timed.lap("assemble"):
            ticks.seconds += 5.0
        assert timed.run("certify", certify) == "certified"
        reason = timed.close()
        assert notes == [("PackageStage time", reason)]
        assert reason.startswith("ended 7.00 s past the time it had to end by")
        assert "nothing was skipped" in reason
        assert reason.index("certify 12.00 s") < reason.index("assemble 5.00 s")

    def test_a_step_that_raises_is_still_timed(self):
        ticks, notes = Ticks(), []
        timed = self.watch(10.0, ticks, notes)

        def broken():
            ticks.seconds += 1.0
            raise errors.InputError("broken")

        with pytest.raises(errors.InputError):
            timed.run("save", broken)
        assert timed.laps == {"save": pytest.approx(1.0)}

    @staticmethod
    def board(columns, seconds=100.0, package=0.0):
        """A board stand-in whose split has `columns` feature columns."""
        recorded = []

        class Governor:
            reserve = types.SimpleNamespace(parts={"package": package})

            def overdue(self, need, keep=0.0):
                left = seconds - keep
                return (
                    f"needs {need:.1f} s of {left:.1f} s"
                    if need > left
                    else None
                )

        features = types.SimpleNamespace(shape=(10, columns))
        partition = types.SimpleNamespace(
            split=types.SimpleNamespace(features=features)
        )
        made = {profiling.Partition: partition}
        return types.SimpleNamespace(
            get=lambda kind: made[kind],
            find=made.get,
            services=types.SimpleNamespace(governor=Governor()),
            journal=types.SimpleNamespace(
                forgo=lambda work, reason: recorded.append((work, reason))
            ),
            recorded=recorded,
        )

    @staticmethod
    def trial(seconds):
        return experiments.Trial(
            "t-1",
            "m",
            experiments.Termination.OK,
            "accuracy",
            0.5,
            0.0,
            [0.5] * 5,
            seconds,
        )

    def test_the_work_packaging_cannot_skip_is_priced_per_column(self):
        assert cost.BUILD_COLUMN > 0 and cost.SEAL_COLUMN > 0
        built = cost.TAIL_SECONDS + cost.SEAL_COLUMN * WIDE
        assert cost.Schedule(board=self.board(WIDE)).seal(
            built=True
        ) == pytest.approx(built)
        assert cost.Schedule(board=self.board(WIDE)).seal(
            built=False
        ) == pytest.approx(built + cost.BUILD_COLUMN * WIDE)
        assert (
            cost.Schedule(board=self.board(0)).seal(built=True)
            == cost.TAIL_SECONDS
        )

    def test_the_final_evaluation_leaves_packaging_its_priced_work(self):
        # The 12 s package share of a 240 s budget is smaller than the work
        # 10,000 columns need; the larger is held.
        wide = self.board(WIDE, package=12.0)
        assert cost.Schedule(board=wide).hold() == pytest.approx(
            cost.Schedule(board=wide).seal(built=False)
        )
        assert cost.Schedule(board=wide).hold() > 12.0
        assert cost.Schedule(board=self.board(10, package=12.0)).hold() == 12.0

    def test_a_packaging_fit_leaves_room_for_certifying_a_wide_bundle(self):
        # A 3 s fold fit with 5 s left: room under the 1 s narrow tail, none
        # once certifying 10,000 columns is kept.
        assert (
            cost.Schedule(board=self.board(10, seconds=5.0)).halt(
                self.trial(10.0), "curve"
            )
            is None
        )
        wide = self.board(WIDE, seconds=5.0)
        reason = cost.Schedule(board=wide).halt(self.trial(10.0), "curve")
        assert reason is not None
        assert wide.recorded == [("curve", reason)]

    def test_coverage_is_skipped_on_record_when_certifying_needs_the_time(self):
        wide = self.board(WIDE, seconds=5.0)
        exam = types.SimpleNamespace(rows=("features", "target"))
        found = wide.get
        wide.get = lambda kind: exam if kind is assessment.Exam else found(kind)
        bundle = types.SimpleNamespace(conformal="calibrated", quantile=None)
        measured = packaging.Packaging().gauge(wide, bundle)
        assert measured.report is None and measured.curve is None
        assert measured.conformal == "calibrated"
        ((work, reason),) = wide.recorded
        assert work == "coverage measurement"
        assert reason.startswith("needs")

    @staticmethod
    def run(frame, directory):
        spec = tasks.Config(
            data=tasks.Dataset(uri="<in-memory>", target="y"),
            resources=tasks.Resources(budget=600),
            search=support.NO_TUNING,
            strategies=support.NO_STRATEGIES,
            ensemble=support.NO_ENSEMBLE,
        )
        return orchestrator.Orchestrator(spec, frame).run(directory)

    @staticmethod
    def jump(monkeypatch, owner, name):
        """Makes `owner.name` end with the clock moved past the budget.

        Args:
            monkeypatch: The test's patcher.
            owner: The class holding the step.
            name: The step.
        """
        original = getattr(owner, name)
        real = time.monotonic

        def late(self, board, *args):
            found = original(self, board, *args)
            ahead = board.services.spec.resources.budget + 1.0
            monkeypatch.setattr(time, "monotonic", lambda: real() + ahead)
            return found

        monkeypatch.setattr(owner, name, late)

    @staticmethod
    def notes(evaluation, stage):
        return [
            entry["reason"]
            for entry in evaluation["skipped"]
            if entry["work"] == f"{stage} time"
        ]

    def test_a_packaging_overrun_is_recorded(
        self, binary_frame, tmp_path, monkeypatch
    ):
        self.jump(monkeypatch, packaging.Packaging, "certify")
        result = self.run(binary_frame, tmp_path)
        assert result.state == "COMPLETED"
        for evaluation in (
            result.evaluation,
            json.loads((result.directory / "evaluation.json").read_text()),
        ):
            assert evaluation["limits"]["time_budget"]["within_limit"] is False
            (reason,) = self.notes(evaluation, "PackageStage")
            assert "certify" in reason
            assert self.notes(evaluation, "FinalEvaluationStage") == []
        assert (result.directory / "model_card.json").exists()
        assert (result.directory / "evidence_graph.json").exists()

    def test_a_final_evaluation_overrun_is_recorded(
        self, binary_frame, tmp_path, monkeypatch
    ):
        self.jump(monkeypatch, assessment.Assessment, "measure")
        result = self.run(binary_frame, tmp_path)
        (reason,) = self.notes(result.evaluation, "FinalEvaluationStage")
        assert "measure" in reason
        assert (
            result.evaluation["limits"]["time_budget"]["within_limit"] is False
        )
