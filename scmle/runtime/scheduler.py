"""Execution backends: where independent trials run.

The control plane only ever calls `Executor.map`, so moving from a
single process to a pool (or a Ray cluster) never touches orchestration.
"""

import abc
from collections.abc import Callable
from collections.abc import Sequence
import importlib
import logging
from typing import Any
from typing import ClassVar

import joblib

from scmle.contracts import errors

logger = logging.getLogger(__name__)
# Fewest worker processes a pool runs; one worker is the serial backend.
MINIMUM = 2
# Backends of optional extras, by name: the module whose import registers
# the backend, imported only when the backend is asked for.
OPTIONAL = {"ray": "scmle.runtime.ray_backend"}


class Executor(abc.ABC):
    """Runs a function over independent work items.

    Each subclass registers under its `name` as it is defined, and
    `select` builds the backend registered under the executor asked for.

    Attributes:
        name: Backend name.
        registry: The backend class registered under each name.
        workers: Number of items that can run concurrently.
    """

    name: ClassVar[str]
    registry: ClassVar[dict[str, type["Executor"]]] = {}
    workers: int

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Registers the subclass under its name.

        Args:
            **kwargs: Passed on to `object.__init_subclass__`.
        """
        super().__init_subclass__(**kwargs)
        Executor.registry[cls.name] = cls

    @classmethod
    def build(cls, workers: int, address: str | None) -> "Executor":
        """Builds this backend for a worker count.

        Args:
            workers: Requested concurrency.
            address: The cluster to join, for backends that join one.

        Returns:
            The backend.
        """
        return cls(workers, address)  # type: ignore[call-arg]  # subclasses taking other arguments override build

    @classmethod
    def select(
        cls,
        workers: int,
        executor: str = "process",
        address: str | None = None,
    ) -> "Executor":
        """Chooses the backend for a worker count and executor.

        Args:
            workers: Requested concurrency.
            executor: `process` (loky pool), `ray` or `sequential`.
            address: With `ray`, the cluster to join (local runtime if
                None).

        Returns:
            Sequential for one worker with the process executor, otherwise
            a process pool or a Ray backend.

        Raises:
            ConfigError: For an unknown executor.
        """
        module = OPTIONAL.get(executor)
        if module is not None and executor not in cls.registry:
            importlib.import_module(module)
        found = cls.registry.get(executor)
        if found is None:
            logger.debug("unknown executor %s", executor)
            raise errors.ConfigError(f"unknown executor '{executor}'")
        logger.info("executor %s with %d workers", executor, workers)
        return found.build(workers, address)

    @abc.abstractmethod
    def map(
        self,
        function: Callable[[Any], Any],
        items: Sequence[Any],
        on_failure: Callable[[Any, Exception], Any] | None = None,
    ) -> list[Any]:
        """Applies `function` to every item.

        Args:
            function: Picklable function of one argument.
            items: Independent work items.
            on_failure: Turns an item whose worker was lost into a result,
                so one lost worker never ends the run (backends that can
                lose a worker use it; the others ignore it).

        Returns:
            Results in the order of `items`.
        """


class Serial(Executor):
    """Runs everything in the calling process, one item at a time."""

    name = "sequential"

    def __init__(self) -> None:
        """Initializes a single-worker backend."""
        self.workers = 1

    @classmethod
    def build(cls, workers: int, address: str | None) -> "Executor":  # noqa: ARG003 -- Executor.build interface
        """Builds the serial backend, whatever the worker count.

        Args:
            workers: Not used: this backend runs one item at a time.
            address: Not used: this backend joins no cluster.

        Returns:
            The serial backend.
        """
        return cls()

    def map(
        self,
        function: Callable[[Any], Any],
        items: Sequence[Any],
        on_failure: Callable[[Any, Exception], Any] | None = None,  # noqa: ARG002 -- Executor.map interface
    ) -> list[Any]:
        """Applies `function` in order, in this process.

        Args:
            function: Called once per item.
            items: The inputs, in order.
            on_failure: Not used by this backend; an exception raised by
                `function` propagates to the caller.

        Returns:
            The results of `function`, in the order of `items`.
        """
        return [function(item) for item in items]


class Pool(Executor):
    """Runs items in a pool of worker processes (loky)."""

    name = "process"

    def __init__(self, workers: int) -> None:
        """Initializes the pool size.

        Args:
            workers: Number of worker processes (>= 2).

        Raises:
            ConfigError: If fewer than two workers are requested.
        """
        if workers < MINIMUM:
            logger.debug("a pool of %d workers is too small", workers)
            raise errors.ConfigError("Pool needs at least 2 workers")
        self.workers = workers

    @classmethod
    def build(cls, workers: int, address: str | None) -> "Executor":  # noqa: ARG003 -- Executor.build interface
        """Builds a pool, or the serial backend for one worker.

        Args:
            workers: Requested concurrency.
            address: Not used: this backend joins no cluster.

        Returns:
            The serial backend for at most one worker, otherwise a pool.
        """
        return Serial() if workers < MINIMUM else cls(workers)

    def map(
        self,
        function: Callable[[Any], Any],
        items: Sequence[Any],
        on_failure: Callable[[Any, Exception], Any] | None = None,  # noqa: ARG002 -- Executor.map interface
    ) -> list[Any]:
        """Applies `function` across worker processes, preserving order.

        Zero or one items run in this process without a pool; otherwise the
        pool uses at most the configured number of workers, and no more
        workers than items.

        Args:
            function: Called once per item; must be picklable.
            items: The inputs.
            on_failure: Not used by this backend; an exception raised by
                `function` propagates to the caller.

        Returns:
            The results of `function`, in the order of `items`.
        """
        if len(items) <= 1:
            return [function(item) for item in items]
        parallel = joblib.Parallel(
            n_jobs=min(self.workers, len(items)), backend="loky"
        )
        return list(parallel(joblib.delayed(function)(item) for item in items))
