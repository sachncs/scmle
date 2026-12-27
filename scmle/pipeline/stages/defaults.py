"""The standard stage sequence.

Stages enrolled in the plugin registry run with the run's board, which
holds the locked test set (`profiling.Partition.split.test`). Only the final
evaluation (`assessment.Assessment`) may open it, so an enrolled stage runs
`Confined`: whenever the engine hands it the board (`describe` and
`execute`), and whenever a product it made, or one restored for it, is
applied to the board (`sealing`), the board's split holds a `Seal` in
place of the locked set. The seal gives the number and ids of the test rows
and whether they were released, and refuses `mint`, `bind` and `open`,
recording each refusal in the run's custody journal (`journal.Journal`)
before it raises. The locked set itself is put back when the call ends,
untouched.
"""

import abc
from collections.abc import Iterator
import contextlib
import types
from typing import Any
from typing import ClassVar
from typing import NoReturn

import pandas

from scmle.assurance.custody import journal
from scmle.contracts import errors
from scmle.data.splitting import splitters
from scmle.pipeline import products
import scmle.pipeline.engine
from scmle.pipeline.stages import assessment
from scmle.pipeline.stages import ingestion
from scmle.pipeline.stages import interface
from scmle.pipeline.stages import packaging
from scmle.pipeline.stages import planning
from scmle.pipeline.stages import profiling
from scmle.pipeline.stages import reservation
from scmle.pipeline.stages import selecting
from scmle.pipeline.stages import training
from scmle.runtime import engine
from scmle.runtime import plugins


class Seal(splitters.Lockbox):
    """The locked test set as an enrolled stage sees it: never released.

    It keeps no reference to the locked set, so the rows cannot be reached
    through it.

    Attributes:
        ids: Row ids of the test rows.
        opened: Whether the locked set was released (by the final
            evaluation).
        journal: The run's custody journal, where each refusal is recorded.
        stage: The recorded name of the enrolled stage it was given to.
    """

    def __init__(
        self, inner: splitters.Lockbox, record: journal.Journal, stage: str
    ) -> None:
        """Seals a locked set for one enrolled stage.

        Args:
            inner: The locked set; only its ids and state are copied.
            record: The run's custody journal.
            stage: The enrolled stage's recorded name.
        """
        self.ids = tuple(inner.ids)
        self.opened = bool(inner.opened)
        self.journal = record
        self.stage = stage

    def mint(self) -> str:
        """Refuses the release token to an enrolled stage.

        Returns:
            Never returns.
        """
        self.refuse("mint")

    def bind(self, binding: str) -> None:
        """Refuses to bind the locked set for an enrolled stage.

        Args:
            binding: The binding the stage asked for; not used.
        """
        del binding
        self.refuse("bind")

    def open(
        self, token: str, binding: str | None = None
    ) -> tuple[pandas.DataFrame, pandas.Series]:
        """Refuses to release the locked rows to an enrolled stage.

        Args:
            token: The token the stage presented; not used.
            binding: The binding the stage presented; not used.

        Returns:
            Never returns.
        """
        del token, binding
        self.refuse("open")

    def close(self) -> None:
        """Nothing to release: the seal holds no rows."""

    def refuse(self, action: str) -> NoReturn:
        """Records the refused request in the custody journal, then raises.

        The record comes first, so the attempt is kept even if the run
        stops on the error.

        Args:
            action: The refused call: `mint`, `bind` or `open`.

        Raises:
            LeakageError: Always.
        """
        reason = (
            f"enrolled stage {self.stage} called {action} on the locked "
            "test set; only the final evaluation may open it"
        )
        self.journal.append(journal.Entry(kind="refused", reason=reason))
        raise errors.LeakageError(
            f"test set is locked: {reason}",
            {"stage": self.stage, "action": action},
        )


@contextlib.contextmanager
def seal(board: Any, stage: str) -> Iterator[None]:
    """Puts a `Seal` in place of the locked set while an enrolled stage runs.

    A board with no partition yet holds no locked set, so nothing is
    sealed. The locked set is put back however the stage ends.

    Args:
        board: The run's board.
        stage: The enrolled stage's recorded name.

    Yields:
        Nothing; the seal is in place until the block ends.
    """
    find = getattr(board, "find", None)
    partition = None if find is None else find(profiling.Partition)
    if partition is None:
        yield
        return
    split = partition.split
    locked = split.test
    record = journal.Journal.locate(board.services.workspace.directory)
    split.test = Seal(locked, record, stage)
    try:
        yield
    finally:
        split.test = locked


SEALED: dict[tuple[type[products.Product], str], type[products.Product]] = {}
"""The sealed class of each product class, by the enrolled stage making it.

Kept so that a stage's declared product (`makes`) and the products it
returns or restores are of one class."""


def sealing(kind: type[products.Product], stage: str) -> type[products.Product]:
    """The subclass of a product class whose `apply` runs sealed (`seal`).

    The subclass has the product's class as its only base and adds no
    slots, so a product made as that class can be turned into it
    (`enclose`) and keeps its fields, name and digest. Its `apply` runs
    with the locked set sealed, and holds the product on the board under
    the class it was made as, where dependents look it up; its `load`
    returns a restored product sealed the same way.

    Args:
        kind: The product class.
        stage: The recorded name of the enrolled stage that makes it.

    Returns:
        The sealed class, named as `kind` is.
    """
    if kind in SEALED.values():
        return kind
    found = SEALED.get((kind, stage))
    if found is not None:
        return found

    def apply(self: products.Product, board: object) -> None:
        with seal(board, stage):
            kind.apply(self, board)
        made = getattr(board, "made", None)
        if isinstance(made, dict) and made.get(sealed) is self:
            del made[sealed]
            made[kind] = self

    def load(
        cls: type[products.Product], path: Any, expected: str
    ) -> products.Product | None:
        restored = super(sealed, cls).load(path, expected)  # type: ignore[misc]
        return None if restored is None else enclose(restored, stage, kind)

    namespace = {
        "__module__": kind.__module__,
        "__qualname__": kind.__qualname__,
        "__doc__": kind.__doc__,
        "__slots__": (),
        "apply": apply,
        "load": classmethod(load),
    }
    sealed: type[products.Product] = types.new_class(
        kind.__name__, (kind,), {}, lambda body: body.update(namespace)
    )
    SEALED[(kind, stage)] = sealed
    return sealed


def enclose(
    made: products.Product,
    stage: str,
    declared: type[products.Product] | None,
) -> products.Product:
    """The product, turned into its sealed class (`sealing`).

    Args:
        made: A product an enrolled stage made or restored.
        stage: The stage's recorded name.
        declared: The product class the stage declares (`makes`), or None.
            A product of a subclass of it is registered as an instance of
            the declared sealed class too.

    Returns:
        The same object, now of the sealed class.

    Raises:
        KindError: If the product's layout does not allow it.
    """
    kind = type(made)
    if kind in SEALED.values():
        return made
    sealed = sealing(kind, stage)
    if declared is not None and kind is not declared:
        under = sealing(declared, stage)
        if issubclass(kind, declared) and isinstance(under, abc.ABCMeta):
            under.register(sealed)
    try:
        object.__setattr__(made, "__class__", sealed)
    except TypeError as error:
        raise errors.KindError(
            f"{kind.__name__} cannot be sealed: {error}"
        ) from error
    return made


class Confined:
    """Runs an enrolled stage with the locked test set sealed (`seal`).

    `confine` puts it first in the bases of a subclass of the enrolled
    stage's class, so the stage keeps its state, needs, recorded name and
    dependents; `describe` and `execute`, the calls the engine passes the
    board to, are wrapped, and the product the stage makes is sealed
    (`sealing`).

    Attributes:
        declared: The product class the enrolled stage declares, before
            sealing, or None.
    """

    __slots__ = ()
    declared: ClassVar[type[products.Product] | None] = None

    def describe(self, board: scmle.pipeline.engine.Board) -> str:
        """Describes the enrolled stage with the locked set sealed.

        Args:
            board: The run's board.

        Returns:
            The enrolled stage's reason.
        """
        with seal(board, engine.CLASSES.recorded(type(self))):
            reason: str = super().describe(board)  # type: ignore[misc]
        return reason

    def execute(
        self, board: scmle.pipeline.engine.Board
    ) -> products.Product | None:
        """Executes the enrolled stage with the locked set sealed.

        Args:
            board: The run's board.

        Returns:
            What the enrolled stage made, of its sealed class, so that
            applying it is sealed too.
        """
        name = engine.CLASSES.recorded(type(self))
        with seal(board, name):
            made: products.Product | None = super().execute(board)  # type: ignore[misc]
        if made is None:
            return None
        return enclose(made, name, self.declared)


def confine(item: Any) -> interface.Stage:
    """The enrolled stage, built so that it runs `Confined`.

    Args:
        item: An enrolled stage, or a stage class built here.

    Returns:
        A stage of a subclass of the item's class with `Confined` first in
        its bases, whose declared product (`makes`) is sealed: a class is
        instantiated, an instance is copied (the registry's instance is
        left as it is).
    """
    kind: type[interface.Stage] = item if isinstance(item, type) else type(item)
    if issubclass(kind, Confined):
        return kind() if isinstance(item, type) else item
    name = engine.CLASSES.recorded(kind)
    # The declared product and its sealed class (`sealing`), when declared.
    declared = (
        {}
        if kind.makes is None
        else {"declared": kind.makes, "makes": sealing(kind.makes, name)}
    )
    namespace = {
        "__module__": kind.__module__,
        "__qualname__": kind.__qualname__,
        "__doc__": kind.__doc__,
        "recorded": name,
        **declared,
    }
    confined: type[interface.Stage] = types.new_class(
        kind.__name__, (Confined, kind), {}, lambda body: body.update(namespace)
    )
    if isinstance(item, type):
        return confined()
    stage: interface.Stage = object.__new__(confined)
    transfer(item, stage)
    return stage


def transfer(item: object, stage: object) -> None:
    """Copies the attributes an enrolled stage instance holds onto another.

    Args:
        item: The instance.
        stage: The confined copy; it receives the item's instance
            dictionary and every slot the item has set, by name.
    """
    for field, value in getattr(item, "__dict__", {}).items():
        setattr(stage, field, value)
    for kind in type(item).__mro__:
        slots = kind.__dict__.get("__slots__", ())
        for name in (slots,) if isinstance(slots, str) else slots:
            if name not in ("__dict__", "__weakref__") and hasattr(item, name):
                setattr(stage, name, getattr(item, name))


def sequence() -> tuple[interface.Stage, ...]:
    """Returns the standard stage sequence, in lifecycle order.

    Several stages may share a lifecycle state: the reservation runs in the
    validating state, right after ingestion. Stages enrolled in the plugin
    registry (kind `stages`; a stage, or a stage class built here) join the
    sequence where their `requires` and state place them, each `Confined`
    so that it cannot mint, bind or open the locked test set.

    Returns:
        The stages, ordered by `engine.CLASSES.order`.
    """
    enrolled = tuple(
        confine(item)
        for item in plugins.REGISTRY.entries(plugins.Kind.STAGES).values()
    )
    return engine.CLASSES.order(
        (
            ingestion.Ingest(),
            reservation.Reservation(),
            profiling.Profiling(),
            planning.Planning(),
            training.Training(),
            selecting.Selection(),
            assessment.Assessment(),
            packaging.Packaging(),
            *enrolled,
        )
    )
