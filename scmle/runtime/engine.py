"""The engine's ordering: which stage or step runs after which.

Each stage or workflow step names what it needs. How a need is met and how
ties are broken is a `Dependency` subclass: `CLASSES` for the tabular stages
(a need is a stage class, met by an instance of it or of a subclass; earlier
lifecycle states first, then the order the stages were given) and `NAMES`
for workflow steps (a need is a step name; ties by name). `Dependency.ready`
lists the items whose needs are done, which is what a parallel dispatcher
starts next. `Dependency.order` checks that every dependency is present,
rejects duplicates and cycles, and returns a deterministic topological
order; `Dependency.layers` groups the same items into waves that may run
side by side.

This module imports only the run states and the error types, so the
workflow executor, which runs on it, stays free of the pipeline's imports.
"""

import abc
from collections.abc import Hashable
from collections.abc import Iterable
from collections.abc import Sequence
import logging
from typing import Any
from typing import Generic
from typing import NoReturn
from typing import TypeVar

from scmle.contracts import errors
from scmle.runtime import state

logger = logging.getLogger(__name__)

ItemT = TypeVar("ItemT")

LIFECYCLE = tuple(state.Progress)
"""The lifecycle states in order; `order` runs earlier states first."""


class Dependency(abc.ABC, Generic[ItemT]):
    """How items name their needs, how a need is met and how ties break.

    A subclass says how its items name and meet needs (`needs`, `meets`),
    how ties break (`rank`) and how an item or a need is named (`title`);
    the ordering methods are shared.
    """

    @abc.abstractmethod
    def needs(self, item: ItemT) -> Iterable[Hashable]:
        """Returns the needs of an item.

        Args:
            item: A stage or step.

        Returns:
            What the item needs.
        """

    @abc.abstractmethod
    def meets(self, done: ItemT, need: Hashable) -> bool:
        """Returns whether a done item meets a need.

        Args:
            done: A finished item.
            need: One need of another item.

        Returns:
            True if `done` meets `need`.
        """

    @abc.abstractmethod
    def rank(self, item: ItemT) -> tuple[int, str]:
        """Returns the tie-break key of an item.

        Among ready items, the smallest runs first; equal keys keep the
        order the items were given.

        Args:
            item: A stage or step.

        Returns:
            The key.
        """

    @abc.abstractmethod
    def title(self, item: Any) -> str:
        """Returns the name of an item or of a need, for records and messages.

        Args:
            item: An item or a need.

        Returns:
            Its name.
        """

    def ready(
        self, done: Iterable[ItemT], remaining: Iterable[ItemT]
    ) -> tuple[ItemT, ...]:
        """Lists the remaining items whose every need a done item meets.

        Args:
            done: The items that finished.
            remaining: The items not started.

        Returns:
            The items that may start now, in the order given.
        """
        finished = tuple(done)
        return tuple(
            item
            for item in remaining
            if all(
                any(self.meets(other, need) for other in finished)
                for need in self.needs(item)
            )
        )

    def vet(self, stages: Sequence[ItemT]) -> None:
        """Checks that every need is present and no item appears twice.

        Args:
            stages: The stages or steps.

        Raises:
            ConfigError: If a needed item is missing or an item appears twice.
        """
        titles = [self.title(stage) for stage in stages]
        if len(set(titles)) != len(titles):
            logger.debug("a stage appears more than once in %s", titles)
            raise errors.ConfigError("a stage appears more than once")
        for stage in stages:
            missing = [
                self.title(need)
                for need in self.needs(stage)
                if not any(self.meets(other, need) for other in stages)
            ]
            if missing:
                logger.debug(
                    "%s requires %s, which are missing",
                    self.title(stage),
                    missing,
                )
                raise errors.ConfigError(
                    f"{self.title(stage)} requires {missing}, which are not "
                    "in the workflow"
                )

    def stuck(self, remaining: Sequence[ItemT]) -> NoReturn:
        """Refuses items none of which can start: their needs form a cycle.

        Args:
            remaining: The items left when nothing is ready.

        Raises:
            ConfigError: Always, naming the items.
        """
        cycle = [self.title(stage) for stage in remaining]
        logger.debug("stage dependencies contain a cycle among %s", cycle)
        raise errors.ConfigError(
            f"stage dependencies contain a cycle among {cycle}"
        )

    def order(self, stages: Sequence[ItemT]) -> tuple[ItemT, ...]:
        """Orders items so that every item runs after the items it needs.

        Among the items whose needs have run, the one with the smallest
        `rank` runs first, and ties keep the order the items were given.

        Args:
            stages: The stages or steps.

        Returns:
            The items in execution order. `vet` and `stuck` raise
            `ConfigError` when a needed item is missing, an item appears
            twice, or the dependencies contain a cycle.
        """
        self.vet(stages)
        remaining = list(stages)
        ordered: list[ItemT] = []
        while remaining:
            candidates = self.ready(ordered, remaining)
            if not candidates:
                self.stuck(remaining)
            first = min(candidates, key=self.rank)
            ordered.append(first)
            remaining.remove(first)
        return tuple(ordered)

    def layers(self, stages: Sequence[ItemT]) -> tuple[tuple[ItemT, ...], ...]:
        """Groups items into waves; each wave needs only earlier waves.

        A wave holds every item whose needs the earlier waves meet, smallest
        `rank` first, so its items may run side by side. Flattened, the
        waves are a topological order.

        Args:
            stages: The stages or steps.

        Returns:
            The waves in order. `vet` and `stuck` raise `ConfigError` when a
            needed item is missing, an item appears twice, or the
            dependencies contain a cycle.
        """
        self.vet(stages)
        remaining = list(stages)
        done: list[ItemT] = []
        waves: list[tuple[ItemT, ...]] = []
        while remaining:
            wave = self.ready(done, remaining)
            if not wave:
                self.stuck(remaining)
            waves.append(tuple(sorted(wave, key=self.rank)))
            done.extend(wave)
            remaining = [item for item in remaining if item not in wave]
        return tuple(waves)


class Classes(Dependency[Any]):
    """Tabular stages: a need is a stage class.

    A need is met by an instance of the class or of a subclass (so a
    replacement stage satisfies its predecessor's dependents); earlier
    lifecycle states run first, so the state machine only moves forward. A
    stage is named by `recorded`.
    """

    def needs(self, item: Any) -> Iterable[Hashable]:
        """Returns the stage classes a stage requires.

        Args:
            item: A stage.

        Returns:
            Its `requires`.
        """
        return item.requires

    def meets(self, done: Any, need: Hashable) -> bool:
        """Returns whether a done stage is an instance of the needed class.

        Args:
            done: A finished stage.
            need: A stage class.

        Returns:
            True if `done` is an instance of `need` or of a subclass.
        """
        return isinstance(need, type) and isinstance(done, need)

    def rank(self, item: Any) -> tuple[int, str]:
        """Returns the stage's lifecycle position, earlier first.

        Args:
            item: A stage.

        Returns:
            The index of its state in `LIFECYCLE`, and an empty name.
        """
        return (LIFECYCLE.index(item.state), "")

    def title(self, item: Any) -> str:
        """Returns the recorded name of a stage or of a stage class.

        Args:
            item: A stage or a stage class.

        Returns:
            The class's `recorded` name.
        """
        return self.recorded(item if isinstance(item, type) else type(item))

    @staticmethod
    def recorded(kind: type) -> str:
        """The name a stage class goes by in run records, events and messages.

        A class may declare `recorded` in its own body: the stages renamed
        in phase 6 keep the names their records were written under, so a run
        directory keeps its layout (`stages/00-ingeststage.json`). A
        subclass that does not declare its own goes by its class name.

        Args:
            kind: The stage class.

        Returns:
            The declared name, or the class name.
        """
        return str(kind.__dict__.get("recorded", kind.__name__))


class Names(Dependency[Any]):
    """Workflow steps (`name`, `depends_on`): a need is a step name.

    Ties are broken by name.
    """

    def needs(self, item: Any) -> Iterable[Hashable]:
        """Returns the step names a step needs.

        Args:
            item: A step.

        Returns:
            Its `needs`.
        """
        return item.needs

    def meets(self, done: Any, need: Hashable) -> bool:
        """Returns whether a done step carries the needed name.

        Args:
            done: A finished step.
            need: A step name.

        Returns:
            True if the names match.
        """
        return bool(done.name == need)

    def rank(self, item: Any) -> tuple[int, str]:
        """Returns the step's name as its tie-break.

        Args:
            item: A step.

        Returns:
            Zero and the step's name.
        """
        return (0, item.name)

    def title(self, item: Any) -> str:
        """Returns the name of a step, or a need (already a name).

        Args:
            item: A step or a step name.

        Returns:
            The name.
        """
        return item if isinstance(item, str) else item.name


CLASSES = Classes()
"""The dependency of the tabular stages."""

NAMES = Names()
"""The dependency of workflow steps."""
