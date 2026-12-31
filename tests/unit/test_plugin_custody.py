"""An enrolled stage never reaches the locked test set (red-team PLUGIN).

`defaults.Confined.sequence` runs stages enrolled under kind `stages` with the run's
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
from scmle.pipeline import products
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


class Glance(interface.Stage):
    """Opens the locked rows while the engine asks for its reason."""

    state = scmle.runtime.state.Progress.PLANNING
    requires = (planning.Planning,)

    def describe(self, board: Any) -> str:
        locked = board.get(profiling.Partition).split.test
        locked.bind("glance")
        return str(len(locked.open(locked.mint(), "glance")[1]))

    def execute(self, board: Any) -> None:
        del board


@dataclasses.dataclass(frozen=True)
class Haul(products.Product):
    """A plugin product whose `apply` opens the locked rows."""

    label: str = "haul"

    def apply(self, board: Any) -> None:
        locked = board.get(profiling.Partition).split.test
        locked.bind("haul")
        locked.open(locked.mint(), "haul")
        super().apply(board)

    def save(self, path: pathlib.Path) -> str | None:
        del path
        return None

    @classmethod
    def load(cls, path: pathlib.Path, expected: str) -> "Haul | None":
        del path, expected
        return Haul("restored")


@dataclasses.dataclass(frozen=True)
class Tally(products.Product):
    """A plugin product that only holds itself on the board."""

    count: int = 0

    def save(self, path: pathlib.Path) -> str | None:
        del path
        return None

    @classmethod
    def load(cls, path: pathlib.Path, expected: str) -> "Tally | None":
        del path, expected
        return None


class Carry(interface.Stage):
    """Returns a product whose `apply` the engine runs after `execute`."""

    state = scmle.runtime.state.Progress.PLANNING
    requires = (planning.Planning,)
    makes = Haul

    def describe(self, board: Any) -> str:
        del board
        return "carry a product out"

    def execute(self, board: Any) -> Haul:
        del board
        return Haul()


class Count(interface.Stage):
    """Returns a product that touches nothing locked."""

    state = scmle.runtime.state.Progress.PLANNING
    requires = (planning.Planning,)
    makes = Tally

    def describe(self, board: Any) -> str:
        del board
        return "count"

    def execute(self, board: Any) -> Tally:
        return Tally(len(board.get(profiling.Partition).split.test))


class TestPluginCustody:
    """The plugin custody tests."""

    @pytest.fixture
    def enrolled(self):
        names = []

        def enrol(name: str, item: Any) -> interface.Stage:
            plugins.REGISTRY.enrol(plugins.Kind.STAGES, name, item)
            names.append(name)
            kind = item if isinstance(item, type) else type(item)
            found = [
                s for s in defaults.Confined.sequence() if isinstance(s, kind)
            ]
            assert len(found) == 1
            return found[0]

        yield enrol
        for name in names:
            plugins.REGISTRY.withdraw(plugins.Kind.STAGES, name)

    @pytest.mark.parametrize("given", ["class", "instance"])
    def test_an_enrolled_stage_cannot_open_the_locked_set(
        self, given, enrolled, tmp_path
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
        self, enrolled, tmp_path
    ):
        stage = enrolled("peek", Peek)
        board = Board(tmp_path)
        with pytest.raises(errors.LeakageError):
            stage.execute(board)
        locked = board.partition.split.test
        locked.bind("frozen")
        assert len(locked.open(locked.mint(), "frozen")[1]) == 3

    def test_an_enrolled_stage_still_sees_the_size_of_the_set(
        self, enrolled, tmp_path
    ):
        stage = enrolled("look", Look)
        board = Board(tmp_path)
        stage.execute(board)
        assert Look.counted == (3, (7, 8, 9), False)
        assert board.journal.read() == []

    def test_the_enrolled_stage_keeps_its_name_and_its_dependents(
        self, enrolled
    ):
        stage = enrolled("peek", Peek)
        assert engine.CLASSES.recorded(type(stage)) == "Peek"
        assert isinstance(stage, Peek)
        assert stage.state is Peek.state
        assert stage.requires == Peek.requires

    def test_the_standard_stages_are_not_wrapped(self):
        for stage in defaults.Confined.sequence():
            assert type(stage).__module__.startswith("scmle.pipeline.stages")
            assert not isinstance(stage, defaults.Confined)

    def test_a_slotted_instance_keeps_its_state_and_is_sealed(
        self, enrolled, tmp_path
    ):
        stage = enrolled("slotted", Slotted("kept"))
        board = Board(tmp_path)
        assert stage.describe(board) == "kept"
        with pytest.raises(errors.LeakageError, match="called open"):
            stage.execute(board)
        assert board.locked.opened is False
        assert [e["kind"] for e in board.journal.read()] == ["refused"]

    def test_an_enrolled_stage_cannot_open_the_set_while_described(
        self, enrolled, tmp_path
    ):
        stage = enrolled("glance", Glance)
        board = Board(tmp_path)
        with pytest.raises(errors.LeakageError, match="called bind"):
            stage.describe(board)
        assert board.locked.binding is None
        assert board.locked.opened is False
        assert board.partition.split.test is board.locked
        assert [e["kind"] for e in board.journal.read()] == ["refused"]

    def test_the_product_of_an_enrolled_stage_cannot_open_the_set(
        self, enrolled, tmp_path
    ):
        stage = enrolled("carry", Carry)
        board = Board(tmp_path)
        made = stage.execute(board)
        assert isinstance(made, stage.makes)
        assert isinstance(made, Haul)
        with pytest.raises(errors.LeakageError, match="called bind"):
            made.apply(board)
        assert board.locked.binding is None
        assert board.locked.opened is False
        assert board.partition.split.test is board.locked
        assert [e["kind"] for e in board.journal.read()] == ["refused"]

    def test_a_restored_product_of_an_enrolled_stage_cannot_open_the_set(
        self, enrolled, tmp_path
    ):
        stage = enrolled("carry", Carry)
        board = Board(tmp_path)
        restored = stage.makes.load(tmp_path / "kept", "digest")
        assert isinstance(restored, Haul)
        assert restored.label == "restored"
        with pytest.raises(errors.LeakageError, match="called bind"):
            restored.apply(board)
        assert board.locked.opened is False
        assert [e["kind"] for e in board.journal.read()] == ["refused"]

    def test_the_product_of_an_enrolled_stage_is_held_under_its_own_type(
        self, enrolled, tmp_path
    ):
        stage = enrolled("count", Count)
        board = Board(tmp_path)
        made = stage.execute(board)
        made.apply(board)
        assert type(made).__name__ == "Tally"
        assert board.made == {Tally: made}
        assert board.made[Tally].count == 3
        assert board.journal.read() == []
