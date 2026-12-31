"""The pipeline engine on fake stages: order, state, review, until, aborts."""

import contextlib
import json
import subprocess
import sys

import pytest

from scmle.contracts import errors
from scmle.contracts import events
from scmle.pipeline import engine
from scmle.runtime import state
import scmle.runtime.engine


class Regulator:
    def cap(self):
        return contextlib.nullcontext()


class Board:
    """Stands in for the run context: a cancel flag and a thread cap."""

    def __init__(self):
        self.cancelled = False
        self.ran = []
        self.regulator = Regulator()

    def check(self):
        if self.cancelled:
            raise errors.CancelledError("cancelled")


class Step:
    """Stands in for a workflow step: needs are names, ties go by name."""

    def __init__(self, name, depends_on=()):
        self.name = name
        self.needs = depends_on


class TestEngine:
    """The engine tests."""

    @staticmethod
    def stage(name, progress, needs=(), effect=None):
        def execute(self, context):
            context.ran.append(name)
            if effect is not None:
                effect(context)

        return type(
            name,
            (),
            {
                "state": progress,
                "requires": needs,
                "makes": None,
                "describe": lambda self, context: f"enter {name}",
                "execute": execute,
            },
        )

    @staticmethod
    def ignore(gate, context):
        """A reviewer that approves every gate."""

    @staticmethod
    def chain(effect=None):
        first = TestEngine.stage("First", state.Progress.VALIDATING)
        second = TestEngine.stage("Second", state.Progress.VALIDATING, (first,))
        third = TestEngine.stage(
            "Third", state.Progress.PROFILING, (first,), effect
        )
        return first(), second(), third()

    @staticmethod
    def machine(tmp_path):
        log = events.Log(tmp_path / "events.jsonl")
        return state.Tracker("r1", log), tmp_path / "events.jsonl"

    @staticmethod
    def kinds(path):
        with path.open(encoding="utf-8") as handle:
            return [json.loads(line)["kind"] for line in handle]

    def test_stages_run_in_dependency_order_and_share_a_state(self, tmp_path):
        board = Board()
        tracker, path = self.machine(tmp_path)
        reviewed = []
        pipeline = engine.Pipeline(tuple(reversed(self.chain())))
        pipeline.advance(
            board, tracker, lambda gate, context: reviewed.append(gate)
        )
        assert board.ran == ["First", "Second", "Third"]
        assert self.kinds(path) == [
            "state.CREATED",
            "state.VALIDATING",
            "state.PROFILING",
        ]
        assert reviewed == [state.Progress.VALIDATING, state.Progress.PROFILING]
        assert set(pipeline.timings) == {"First", "Second", "Third"}
        assert all(lap.seconds >= 0 for lap in pipeline.timings.values())

    def test_a_missing_need_a_duplicate_and_a_cycle_are_refused(self):
        first, second, third = self.chain()
        with pytest.raises(errors.ConfigError, match="requires"):
            engine.Pipeline((second, third))
        with pytest.raises(errors.ConfigError, match="more than once"):
            engine.Pipeline((first, first))
        left = self.stage("Left", state.Progress.VALIDATING)
        right = self.stage("Right", state.Progress.VALIDATING, (left,))
        left.requires = (right,)
        with pytest.raises(errors.ConfigError, match="cycle"):
            engine.Pipeline((left(), right()))

    def test_until_runs_only_the_stage_and_what_it_needs(self):
        board = Board()
        first, second, third = self.chain()
        engine.Pipeline((first, second, third)).advance(
            board, until=type(third)
        )
        assert board.ran == ["First", "Third"]
        with pytest.raises(errors.ConfigError, match="no Board"):
            engine.Pipeline((first,)).select(Board)

    def test_cancellation_is_checked_before_each_stage(self, tmp_path):
        def cancel(context):
            context.cancelled = True

        board = Board()
        tracker, path = self.machine(tmp_path)
        first = self.stage("First", state.Progress.VALIDATING, (), cancel)
        second = self.stage("Second", state.Progress.PROFILING, (first,))
        pipeline = engine.Pipeline((first(), second()))
        with pytest.raises(errors.CancelledError) as caught:
            pipeline.run(
                board, tracker, self.ignore, lambda: {"run_dir": "d", "n": 1}
            )
        assert board.ran == ["First"]
        assert caught.value.details == {"run_dir": "d", "n": 1}
        assert self.kinds(path)[-1] == "state.CANCELLED"

    @pytest.mark.parametrize(
        ("raised", "escaped", "final"),
        [
            (errors.BlockedError("no"), errors.BlockedError, "state.BLOCKED"),
            (errors.InputError("bad"), errors.InputError, "state.FAILED"),
            (ValueError("defect"), errors.ScmleError, "state.FAILED"),
            (KeyboardInterrupt(), errors.CancelledError, "state.CANCELLED"),
        ],
    )
    def test_each_failure_ends_in_its_terminal_state(
        self, tmp_path, raised, escaped, final
    ):
        def fail(context):
            raise raised

        tracker, path = self.machine(tmp_path)
        pipeline = engine.Pipeline(self.chain(fail))
        with pytest.raises(escaped) as caught:
            pipeline.run(
                Board(), tracker, self.ignore, lambda: {"run_dir": "d"}
            )
        assert caught.value.details["run_dir"] == "d"
        assert self.kinds(path)[-1] == final

    def test_a_complete_run_ends_completed_with_its_artifacts(self, tmp_path):
        tracker, path = self.machine(tmp_path)
        lifecycle = state.ORDER[1:-1]
        stages = [
            self.stage(f"S{index}", progress)()
            for index, progress in enumerate(lifecycle)
        ]
        engine.Pipeline(stages).run(
            Board(), tracker, self.ignore, dict, ("model/",)
        )
        with path.open(encoding="utf-8") as handle:
            last = [json.loads(line) for line in handle][-1]
        assert last["kind"] == "state.COMPLETED"
        assert last["artifacts"] == ["model/"]

    def test_ready_lists_the_stages_whose_needs_are_done(self):
        first, second, third = self.chain()
        assert scmle.runtime.engine.CLASSES.ready(
            (), (first, second, third)
        ) == (first,)
        assert scmle.runtime.engine.CLASSES.ready(
            (first,), (second, third)
        ) == (
            second,
            third,
        )

    def test_steps_are_matched_by_name_and_ordered_by_name(self):
        steps = (Step("c", ("a",)), Step("b"), Step("a"))
        ordered = scmle.runtime.engine.NAMES.order(steps)
        assert [step.name for step in ordered] == ["a", "b", "c"]
        done = (steps[2],)
        assert scmle.runtime.engine.NAMES.ready(done, steps[:2]) == steps[:2]
        with pytest.raises(errors.ConfigError, match=r"c requires \['z'\]"):
            scmle.runtime.engine.NAMES.order((Step("c", ("z",)),))
        with pytest.raises(errors.ConfigError, match="more than once"):
            scmle.runtime.engine.NAMES.order((Step("a"), Step("a")))

    def test_layers_group_steps_into_waves_that_need_only_earlier_waves(self):
        steps = (
            Step("d", ("b", "c")),
            Step("c", ("a",)),
            Step("b"),
            Step("a"),
        )
        waves = scmle.runtime.engine.NAMES.layers(steps)
        assert [[step.name for step in wave] for wave in waves] == [
            ["a", "b"],
            ["c"],
            ["d"],
        ]
        loop = (Step("x", ("y",)), Step("y", ("x",)))
        with pytest.raises(
            errors.ConfigError, match=r"cycle among \['x', 'y'\]"
        ):
            scmle.runtime.engine.NAMES.layers(loop)
        with pytest.raises(errors.ConfigError, match=r"c requires \['z'\]"):
            scmle.runtime.engine.NAMES.layers((Step("c", ("z",)),))

    def test_the_ordering_engine_imports_none_of_the_pipeline(self):
        found = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys, scmle.runtime.engine, scmle.workflow.executor; "
                    "print(sorted(m for m in sys.modules if m.startswith("
                    "('scmle.pipeline', 'pandas', 'sklearn'))))"
                ),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        assert found.stdout.strip() == "[]"
