"""A stage passed as `Orchestrator(stages=...)` is confined like an enrolled one.

Before the fix only stages enrolled in the plugin registry ran `Confined`
(`defaults.Confined.sequence`); a stage handed to the orchestrator directly ran with
the raw locked test set on the board, so it could bind and open it before
the final evaluation, with no refusal and no custody record. The stock
stages stay as they are: the reservation must still mint and the final
evaluation must still open the set.
"""

import dataclasses
import pathlib
import types
from typing import Any

import pandas
import pytest
import support

from scmle.assurance.custody import journal
from scmle.contracts import errors
from scmle.data.splitting.splitters import lockbox
from scmle.pipeline import orchestrator
from scmle.pipeline.stages import defaults
from scmle.pipeline.stages import interface
from scmle.pipeline.stages import packaging
from scmle.pipeline.stages import planning
from scmle.pipeline.stages import profiling
import scmle.runtime.state


@dataclasses.dataclass
class Split:
    test: Any


@dataclasses.dataclass
class Partition:
    split: Split


class Board:
    """The parts of a board a stage and its seal read."""

    def __init__(self, folder: pathlib.Path) -> None:
        rows = pandas.DataFrame({"x": [1.0, 2.0, 3.0]})
        self.locked = lockbox.Resident(
            rows, pandas.Series([0, 1, 0], name="y"), ids=(7, 8, 9)
        )
        self.partition = Partition(Split(self.locked))
        run = folder / "runs" / "run-1"
        run.mkdir(parents=True)
        self.services = types.SimpleNamespace(
            workspace=types.SimpleNamespace(directory=str(run))
        )
        self.journal = journal.Journal.locate(run)
        self.made: dict[type, Any] = {}

    def get(self, kind: type) -> Any:
        assert kind is profiling.Partition
        return self.partition

    def find(self, kind: type) -> Any:
        return self.partition if kind is profiling.Partition else None


class Peek(interface.Stage):
    """Binds and opens the locked rows right after planning."""

    state = scmle.runtime.state.Progress.PLANNING
    requires = (planning.Planning,)
    seen: dict[str, int] = {}

    def describe(self, board: Any) -> str:
        del board
        return "peek at the locked test rows"

    def execute(self, board: Any) -> None:
        locked = board.get(profiling.Partition).split.test
        locked.bind("peek")
        Peek.seen["rows"] = len(locked.open(locked.mint(), "peek")[1])


class TestOrchestratorConfinement:
    """The orchestrator confinement tests."""

    @staticmethod
    def build(
        frame: pandas.DataFrame, *extra: Any
    ) -> orchestrator.Orchestrator:
        spec = support.make_project(frame, "y").spec
        stages = (*defaults.Confined.sequence(), *extra)
        return orchestrator.Orchestrator(spec, frame, stages=stages)

    def test_a_directly_passed_stage_cannot_open_the_locked_set(
        self, binary_frame, tmp_path
    ):
        Peek.seen.clear()
        engine = self.build(binary_frame, Peek())
        found = [s for s in engine.stages if isinstance(s, Peek)]
        assert len(found) == 1
        assert isinstance(found[0], defaults.Confined)
        board = Board(tmp_path)
        with pytest.raises(errors.LeakageError, match="test set is locked"):
            found[0].execute(board)
        assert Peek.seen == {}
        assert board.locked.binding is None
        assert board.locked.opened is False
        assert board.partition.split.test is board.locked
        refused = [e for e in board.journal.read() if e["kind"] == "refused"]
        assert len(refused) == 1
        assert "bind" in refused[0]["reason"]

    def test_a_directly_passed_stage_is_refused_in_a_real_run(
        self, binary_frame, tmp_path
    ):
        Peek.seen.clear()
        engine = self.build(binary_frame, Peek())
        with pytest.raises(errors.LeakageError, match="test set is locked"):
            engine.run(tmp_path)
        assert Peek.seen == {}

    def test_a_subclass_of_a_stock_stage_is_confined(self, binary_frame):
        class Recording(packaging.Packaging):
            pass

        engine = self.build(binary_frame)
        swapped = tuple(
            Recording() if type(s) is packaging.Packaging else s
            for s in engine.stages
        )
        spec = support.make_project(binary_frame, "y").spec
        engine = orchestrator.Orchestrator(spec, binary_frame, stages=swapped)
        found = [s for s in engine.stages if isinstance(s, Recording)]
        assert len(found) == 1 and isinstance(found[0], defaults.Confined)

    def test_the_stock_stages_are_left_unconfined(self, binary_frame):
        engine = self.build(binary_frame)
        stock = [type(s) for s in defaults.Confined.sequence()]
        assert [type(s) for s in engine.stages] == [
            type(s)
            for s in orchestrator.Orchestrator(
                support.make_project(binary_frame, "y").spec, binary_frame
            ).stages
        ]
        assert not any(isinstance(s, defaults.Confined) for s in engine.stages)
        assert sorted(k.__name__ for k in stock) == sorted(
            type(s).__name__ for s in engine.stages
        )
