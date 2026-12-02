"""An enrolled stage never reaches the locked test set (red-team PLUGIN).

`defaults.sequence` runs stages enrolled under kind `stages` with the run's
board. Before the fix the board's `profiling.Partition` held the raw locked
set, so a plugin stage could bind and open it before any selection, with no
refusal and no custody record. These tests run the enrolled stage as the
sequence builds it, on a board holding a real `Resident` lockbox.
"""

import dataclasses
import pathlib
import types
from typing import Any

import pandas
import pytest

from scmle.assurance.custody import journal
from scmle.contracts import errors
from scmle.data.splitting.splitters import lockbox
from scmle.pipeline.stages import defaults
from scmle.pipeline.stages import interface
from scmle.pipeline.stages import planning
from scmle.pipeline.stages import profiling
from scmle.runtime import engine
from scmle.runtime import plugins
import scmle.runtime.state


@dataclasses.dataclass
class Split:
    test: Any


@dataclasses.dataclass
class Partition:
    split: Split


class Board:
    """The parts of a board an enrolled stage and its seal read."""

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


class Look(interface.Stage):
    """Reads only how many locked rows there are."""

    state = scmle.runtime.state.Progress.PLANNING
    requires = (planning.Planning,)

    def describe(self, board: Any) -> str:
        del board
        return "count the locked rows"

    def execute(self, board: Any) -> None:
        locked = board.get(profiling.Partition).split.test
        Look.counted = (len(locked), locked.ids, locked.opened)


@pytest.fixture
def enrolled():
    names = []

    def enrol(name: str, item: Any) -> interface.Stage:
        plugins.REGISTRY.enrol(plugins.Kind.STAGES, name, item)
        names.append(name)
        kind = item if isinstance(item, type) else type(item)
        found = [s for s in defaults.sequence() if isinstance(s, kind)]
        assert len(found) == 1
        return found[0]

    yield enrol
    for name in names:
        plugins.REGISTRY.withdraw(plugins.Kind.STAGES, name)


@pytest.mark.parametrize("given", ["class", "instance"])
def test_an_enrolled_stage_cannot_open_the_locked_set(
    given, enrolled, tmp_path
):
    Peek.seen.clear()
    stage = enrolled("peek", Peek if given == "class" else Peek())
    board = Board(tmp_path)
    with pytest.raises(errors.LeakageError, match="enrolled stage"):
        stage.execute(board)
    assert Peek.seen == {}
    assert board.locked.binding is None
    assert board.locked.opened is False
    assert board.partition.split.test is board.locked
    refused = [e for e in board.journal.read() if e["kind"] == "refused"]
    assert len(refused) == 1
    assert "peek" in refused[0]["reason"].lower()
    assert "bind" in refused[0]["reason"]


def test_the_final_evaluation_still_opens_the_set_after_a_refusal(
    enrolled, tmp_path
):
    stage = enrolled("peek", Peek)
    board = Board(tmp_path)
    with pytest.raises(errors.LeakageError):
        stage.execute(board)
    locked = board.partition.split.test
    locked.bind("frozen")
    assert len(locked.open(locked.mint(), "frozen")[1]) == 3


def test_an_enrolled_stage_still_sees_the_size_of_the_set(enrolled, tmp_path):
    stage = enrolled("look", Look)
    board = Board(tmp_path)
    stage.execute(board)
    assert Look.counted == (3, (7, 8, 9), False)
    assert board.journal.read() == []


def test_the_enrolled_stage_keeps_its_name_and_its_dependents(enrolled):
    stage = enrolled("peek", Peek)
    assert engine.recorded(type(stage)) == "Peek"
    assert isinstance(stage, Peek)
    assert stage.state is Peek.state
    assert stage.requires == Peek.requires


def test_the_standard_stages_are_not_wrapped():
    for stage in defaults.sequence():
        assert type(stage).__module__.startswith("scmle.pipeline.stages")
        assert not isinstance(stage, defaults.Confined)


@dataclasses.dataclass(slots=True)
class Slotted(interface.Stage):
    """An enrolled instance whose state lives in slots."""

    state = scmle.runtime.state.Progress.PLANNING
    requires = (planning.Planning,)
    label: str = "slotted"

    def describe(self, board: Any) -> str:
        del board
        return self.label

    def execute(self, board: Any) -> None:
        board.get(profiling.Partition).split.test.open("0" * 16, None)


def test_a_slotted_instance_keeps_its_state_and_is_sealed(enrolled, tmp_path):
    stage = enrolled("slotted", Slotted("kept"))
    assert stage.describe(None) == "kept"
    board = Board(tmp_path)
    with pytest.raises(errors.LeakageError, match="called open"):
        stage.execute(board)
    assert board.locked.opened is False
    assert [e["kind"] for e in board.journal.read()] == ["refused"]
