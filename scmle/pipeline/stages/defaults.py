"""The standard stage sequence.

Stages enrolled in the plugin registry run with the run's board, which
holds the locked test set (`profiling.Partition.split.test`). Only the final
evaluation (`assessment.Assessment`) may open it, so an enrolled stage runs
`Confined`: whenever the engine hands it the board (`describe` and
`execute`), and whenever a product it made, or one restored for it, is
applied to the board (`Enclosed`), the board's split holds a `Seal` in
place of the locked set. The seal gives the number and ids of the test rows
and whether they were released, and refuses `mint`, `bind` and `open`,
recording each refusal in the run's custody journal (`journal.Journal`)
before it raises. The locked set itself is put back when the call ends,
untouched.
"""

import abc
from collections.abc import Generator
import contextlib
import dataclasses
import logging
import types
from typing import Any
from typing import cast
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

logger = logging.getLogger(__name__)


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
        logger.debug("an enrolled stage asked for the locked test set")
        reason = (
            f"enrolled stage {self.stage} called {action} on the locked "
            "test set; only the final evaluation may open it"
        )
        self.journal.append(journal.Entry(kind="refused", reason=reason))
        raise errors.LeakageError(
            f"test set is locked: {reason}",
            {"stage": self.stage, "action": action},
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Sealer:
    """Seals the locked set, and the products, of one enrolled stage.

    Attributes:
        stage: The enrolled stage's recorded name.
    """

    stage: str

    @contextlib.contextmanager
    def guard(self, board: Any) -> Generator[None, None, None]:
        """Puts a `Seal` in place of the locked set while the stage runs.

        A board with no partition yet holds no locked set, so nothing is
        sealed. The locked set is put back however the stage ends.

        Args:
            board: The run's board.

        Yields:
            Nothing; the seal is in place until the block ends.
        """
        partition = board.find(profiling.Partition)
        if partition is None:
            yield
            return
        split = partition.split
        locked = split.test
        record = journal.Journal.locate(board.services.workspace.directory)
        split.test = Seal(locked, record, self.stage)
        logger.debug("locked test set sealed for an enrolled stage")
        try:
            yield
        finally:
            split.test = locked

    def kind(self, kind: type[products.Product]) -> type[products.Product]:
        """The subclass of a product class whose `apply` runs sealed.

        The subclass has the product's class as its only base and adds no
        slots, so a product made as that class can be turned into it
        (`enclose`) and keeps its fields, name and digest. It takes `apply`
        and `load` from `Enclosed`: its `apply` runs with the locked set
        sealed (`guard`), and holds the product on the board under the class
        it was made as, where dependents look it up; its `load` returns a
        restored product sealed the same way.

        Args:
            kind: The product class.

        Returns:
            The sealed class, named as `kind` is.
        """
        if Enclosed.sealed(kind):
            return kind
        found = Enclosed.made.get((kind, self.stage))
        if found is not None:
            return found
        namespace = {
            "__module__": kind.__module__,
            "__qualname__": kind.__qualname__,
            "__doc__": kind.__doc__,
            "__slots__": (),
            "origin": kind,
            "stage": self.stage,
            "apply": Enclosed.apply,
            "load": Enclosed.__dict__["load"],
        }
        sealed: type[products.Product] = types.new_class(
            kind.__name__,
            (kind,),
            {},
            lambda body: body.update(namespace),
        )
        Enclosed.made[(kind, self.stage)] = sealed
        return sealed

    def enclose(
        self,
        made: products.Product,
        declared: type[products.Product] | None,
    ) -> products.Product:
        """The product, turned into its sealed class (`kind`).

        Args:
            made: A product the enrolled stage made or restored.
            declared: The product class the stage declares (`makes`), or
                None. A product of a subclass of it is registered as an
                instance of the declared sealed class too.

        Returns:
            The same object, now of the sealed class.

        Raises:
            KindError: If the product's layout does not allow it.
        """
        kind = type(made)
        if Enclosed.sealed(kind):
            return made
        sealed = self.kind(kind)
        if declared is not None and kind is not declared:
            under = self.kind(declared)
            if issubclass(kind, declared) and isinstance(under, abc.ABCMeta):
                under.register(sealed)
        try:
            object.__setattr__(made, "__class__", sealed)
        except TypeError as error:
            logger.debug("a product of an enrolled stage cannot be sealed")
            raise errors.KindError(
                f"{kind.__name__} cannot be sealed: {error}"
            ) from error
        return made


class Enclosed:
    """A product of an enrolled stage, applied with the locked set sealed.

    `Sealer.kind` gives `apply` and `load` to a subclass of the product's
    class, naming that class (`origin`) and the stage (`stage`); it is not
    a base of that subclass, which keeps the product's layout so that a
    made product can be turned into it.

    Attributes:
        made: The sealed class of each product class, by the enrolled stage
            making it; kept so that a stage's declared product (`makes`)
            and the products it returns or restores are of one class.
        origin: The product class the sealed class was made from.
        stage: The recorded name of the enrolled stage that makes it.
    """

    __slots__ = ()
    made: ClassVar[
        dict[tuple[type[products.Product], str], type[products.Product]]
    ] = {}
    origin: ClassVar[type[products.Product]]
    stage: ClassVar[str]

    @classmethod
    def sealed(cls, kind: type) -> bool:
        """Whether a product class is one `Sealer.kind` made.

        Args:
            kind: The product class.

        Returns:
            True if it is a sealed class.
        """
        return kind in cls.made.values()

    def apply(self, board: object) -> None:
        """Applies the product with the locked set sealed.

        The product is then held on the board under the class it was made
        as, where dependents look it up.

        Args:
            board: The run's board.
        """
        product = cast("products.Product", self)
        with Sealer(stage=self.stage).guard(board):
            self.origin.apply(product, board)
        made = getattr(board, "made", None)
        if isinstance(made, dict) and made.get(type(self)) is self:
            del made[type(self)]
            made[self.origin] = self

    @classmethod
    def load(cls, path: Any, expected: str) -> products.Product | None:
        """Restores the product, sealed as the stage made it.

        Args:
            path: Where the kept product was written.
            expected: The digest the stage record names.

        Returns:
            The restored product, of the sealed class, or None when it is
            not restored.
        """
        restored = cls.origin.load(path, expected)
        if restored is None:
            return None
        return Sealer(stage=cls.stage).enclose(restored, cls.origin)


class Confined:
    """Runs an enrolled stage with the locked test set sealed (`Sealer`).

    `derive` puts it first in the bases of a subclass of the enrolled
    stage's class, so the stage keeps its state, needs, recorded name and
    dependents; `describe` and `execute`, the calls the engine passes the
    board to, are wrapped, and the product the stage makes is sealed
    (`Sealer.kind`).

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
        sealer = Sealer(stage=engine.CLASSES.recorded(type(self)))
        with sealer.guard(board):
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
        sealer = Sealer(stage=engine.CLASSES.recorded(type(self)))
        with sealer.guard(board):
            made: products.Product | None = super().execute(board)  # type: ignore[misc]
        if made is None:
            return None
        return sealer.enclose(made, self.declared)

    def absorb(self, item: object) -> None:
        """Copies the attributes an enrolled stage instance holds onto this.

        Args:
            item: The instance; its instance dictionary and every slot it
                has set are copied, by name.
        """
        for field, value in getattr(item, "__dict__", {}).items():
            setattr(self, field, value)
        for kind in type(item).__mro__:
            slots = kind.__dict__.get("__slots__", ())
            for name in (slots,) if isinstance(slots, str) else slots:
                if name not in ("__dict__", "__weakref__") and hasattr(
                    item, name
                ):
                    setattr(self, name, getattr(item, name))

    @classmethod
    def derive(cls, kind: type[interface.Stage]) -> type[interface.Stage]:
        """The subclass of a stage class that runs `Confined`.

        Args:
            kind: The enrolled stage's class.

        Returns:
            `kind` itself when it is confined already, else a subclass with
            `Confined` first in its bases, named and recorded as `kind`,
            whose declared product (`makes`) is sealed.
        """
        if issubclass(kind, Confined):
            return kind
        name = engine.CLASSES.recorded(kind)
        # The declared product and its sealed class, when declared.
        declared = (
            {}
            if kind.makes is None
            else {
                "declared": kind.makes,
                "makes": Sealer(stage=name).kind(kind.makes),
            }
        )
        namespace = {
            "__module__": kind.__module__,
            "__qualname__": kind.__qualname__,
            "__doc__": kind.__doc__,
            "recorded": name,
            **declared,
        }
        return types.new_class(
            kind.__name__,
            (cls, kind),
            {},
            lambda body: body.update(namespace),
        )

    @classmethod
    def adopt(cls, item: interface.Stage) -> interface.Stage:
        """The enrolled stage instance, copied so that it runs `Confined`.

        Args:
            item: An enrolled stage; the registry's instance is left as it
                is.

        Returns:
            `item` itself when it is confined already, else a stage of
            `derive(type(item))` holding the item's attributes.

        Raises:
            ScmleError: If the derived class does not run `Confined`, which
                `derive` always makes it do.
        """
        if isinstance(item, Confined):
            return item
        stage = object.__new__(cls.derive(type(item)))
        if not isinstance(stage, Confined):
            logger.error("a derived stage class does not run confined")
            raise errors.ScmleError("a derived stage class is not confined")
        stage.absorb(item)
        return stage

    @classmethod
    def enrol(cls, item: Any) -> interface.Stage:
        """The enrolled stage, built so that it runs `Confined`.

        The plugin registry holds a stage or a stage class built here, so
        this boundary tells the two apart once.

        Args:
            item: An enrolled stage, or a stage class built here.

        Returns:
            A confined stage: a class is instantiated (`derive`), an
            instance is copied (`adopt`).
        """
        if isinstance(item, type):
            return cls.derive(item)()
        return cls.adopt(item)

    @classmethod
    def sequence(cls) -> tuple[interface.Stage, ...]:
        """Returns the standard stage sequence, in lifecycle order.

        Several stages may share a lifecycle state: the reservation runs in
        the validating state, right after ingestion. Stages enrolled in the
        plugin registry (kind `stages`; a stage, or a stage class built
        here) join the sequence where their `requires` and state place
        them, each `Confined` so that it cannot mint, bind or open the
        locked test set.

        Returns:
            The stages, ordered by `engine.CLASSES.order`.
        """
        enrolled = tuple(
            cls.enrol(item)
            for item in plugins.REGISTRY.entries(plugins.Kind.STAGES).values()
        )
        logger.debug("%d enrolled stages join the sequence", len(enrolled))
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
