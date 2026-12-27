"""A dedicated process that runs every PyTorch computation.

PyTorch ships its own OpenMP runtime. Loaded into a process that has already
run scikit-learn, XGBoost or LightGBM threads, it can crash or deadlock. So
the framework process never imports torch: training and prediction happen
here, and only plain numpy arrays and dictionaries cross the pipe.
"""

import abc
import atexit
import collections
import importlib
import logging
from multiprocessing import connection
import os
import threading
from typing import Any
from typing import ClassVar
from typing import TYPE_CHECKING

from scmle.contracts import errors
from scmle.runtime import ipc

if TYPE_CHECKING:
    import subprocess  # nosec B404

logger = logging.getLogger(__name__)
# Fitted engines a worker keeps, least recently used dropped first.
CAPACITY = 8
# The reply to a call whose engine is not cached and whose state was not sent.
MISSING = "need_state"


class WorkerError(errors.ScmleError):
    """The worker could not complete a request."""

    category = "model"


class Worker:
    """The worker process's side of the channel, with its fitted engines.

    Attributes:
        channel: Connection to the parent process, or None when requests are
            handled in this process.
        cache: Fitted engines already held, by state id (least recent
            first).
    """

    def __init__(self, channel: connection.Connection | None = None) -> None:
        """Starts a worker with no fitted engine.

        Args:
            channel: Connection to the parent process.
        """
        self.channel = channel
        self.cache: collections.OrderedDict[str, Any] = (
            collections.OrderedDict()
        )

    @classmethod
    def main(cls) -> None:
        """Entry point of the worker process.

        The parent passes the channel address as the first argument and the
        key on standard input, so only the parent can talk to this process.
        """
        cls(ipc.Helper.attach()).serve()

    @staticmethod
    def resolve(path: str) -> Any:
        """Imports an engine class from its dotted path.

        Args:
            path: Dotted `module.ClassName` path.

        Returns:
            The class object found at `path`.
        """
        module, name = path.rsplit(".", 1)
        return getattr(importlib.import_module(module), name)

    @classmethod
    def rebuild(cls, path: str, state: dict[str, Any]) -> Any:
        """Recreates a fitted engine from its numpy state.

        Args:
            path: Dotted `module.ClassName` path of the engine class.
            state: State mapping produced by the engine's `__getstate__`.

        Returns:
            The engine instance, restored through `__setstate__` without
            calling its constructor.
        """
        kind = cls.resolve(path)
        engine = kind.__new__(kind)
        engine.__setstate__(state)
        return engine

    def engine(self, path: str, key: str, state: dict[str, Any] | None) -> Any:
        """Returns a fitted engine, from the cache or rebuilt from its state.

        Args:
            path: Dotted `module.ClassName` path of the engine class.
            key: The state id the engine is cached under.
            state: The engine's state, or None when the parent expects it
                cached.

        Returns:
            The engine, now the most recently used one, or None when it is
            not cached and no state was sent.
        """
        if key not in self.cache:
            if state is None:
                logger.debug("engine %s is not cached", key)
                return None
            self.cache[key] = self.rebuild(path, state)
            while len(self.cache) > CAPACITY:
                self.cache.popitem(last=False)
        self.cache.move_to_end(key)
        return self.cache[key]

    def handle(self, operation: str, payload: tuple[Any, ...]) -> Any:
        """Executes one request inside the worker.

        Args:
            operation: `fit`, `call`, `probe` or `embed`.
            payload: Operation arguments.

        Returns:
            The reply value of the operation (`Operation.run`).

        Raises:
            WorkerError: For an unknown operation.
        """
        found = Operation.registry.get(operation)
        if found is None:
            logger.error("unknown worker operation %s", operation)
            raise WorkerError(f"unknown worker operation '{operation}'")
        return found().run(self, payload)

    def serve(self) -> None:
        """Answers requests on the channel until the parent goes away.

        Raises:
            WorkerError: If the worker has no channel.
        """
        channel = self.channel
        if channel is None:
            logger.error("a worker without a channel cannot serve")
            raise WorkerError("a worker without a channel cannot serve")
        while True:
            try:
                operation, payload = channel.recv()
            except EOFError:
                # handled: parent closed channel; worker exits
                logger.info("parent closed the channel; worker exits")
                return
            try:
                channel.send(("ok", self.handle(operation, payload)))
            except Exception as error:  # noqa: BLE001 -- isolation: report, keep serving
                # handled: sent back to the parent with its traceback (Failure)
                logger.warning("worker operation %s failed", operation)
                channel.send(("error", dict(errors.Failure.of(error).encode())))


class Operation(abc.ABC):
    """One kind of request the worker answers.

    Each subclass registers under its `name` as it is defined.

    Attributes:
        name: The operation name a request carries.
        registry: The operation class registered under each name.
    """

    name: ClassVar[str]
    registry: ClassVar[dict[str, type["Operation"]]] = {}

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Registers the subclass under its name.

        Args:
            **kwargs: Passed on to `object.__init_subclass__`.
        """
        super().__init_subclass__(**kwargs)
        Operation.registry[cls.name] = cls

    @abc.abstractmethod
    def run(self, worker: Worker, payload: tuple[Any, ...]) -> Any:
        """Answers one request.

        Args:
            worker: The worker answering, with its cache.
            payload: Operation arguments.

        Returns:
            The reply value.
        """


class Probe(Operation):
    """Whether CUDA is available to the worker."""

    name = "probe"

    def run(self, worker: Worker, payload: tuple[Any, ...]) -> Any:  # noqa: ARG002 -- Operation.run interface
        """Probes CUDA.

        Args:
            worker: Not used: the probe reads no cache.
            payload: Not used: the probe takes no arguments.

        Returns:
            Whether CUDA is available.
        """
        return bool(importlib.import_module("torch").cuda.is_available())


class Embed(Operation):
    """Embeds texts with a named sentence model."""

    name = "embed"

    def run(self, worker: Worker, payload: tuple[Any, ...]) -> Any:  # noqa: ARG002 -- Operation.run interface
        """Embeds texts.

        Args:
            worker: Not used: embedding reads no cache.
            payload: The model name and the texts.

        Returns:
            The embedding matrix and encoded count.
        """
        name, texts = payload
        module = importlib.import_module("scmle.models.deeplearning.embeddings")
        return module.Embedder.shared(name).embed(texts)


class Fit(Operation):
    """Fits an engine and returns its state."""

    name = "fit"

    def run(self, worker: Worker, payload: tuple[Any, ...]) -> Any:
        """Fits an engine.

        Args:
            worker: The worker, whose `resolve` finds the engine class.
            payload: The engine path, its parameters, features, target and
                weights.

        Returns:
            The fitted engine's state.
        """
        path, params, features, target, weights = payload
        engine = worker.resolve(path)(**params)
        engine.fit(features, target, weights)
        return engine.__getstate__()


class Call(Operation):
    """Calls a method of a fitted engine, cached or rebuilt from its state."""

    name = "call"

    def run(self, worker: Worker, payload: tuple[Any, ...]) -> Any:
        """Calls the engine's method.

        Args:
            worker: The worker holding the fitted engines.
            payload: The engine path, state id, state (or None), method
                name and features.

        Returns:
            The result of the called method, or the `MISSING` marker when
            the engine is not cached and no state was sent.
        """
        path, key, state, method, features = payload
        engine = worker.engine(path, key, state)
        if engine is None:
            return MISSING
        return getattr(engine, method)(features)


class Client:
    """Owns the worker process and serializes requests to it.

    Attributes:
        instances: The client of each process, by process id.
        guard: Serializes creating a process's client.
        lock: Serializes requests to the worker.
        process: The worker process, or None before it starts.
        channel: Connection to the worker, or None before it starts.
    """

    instances: ClassVar[dict[int, "Client"]] = {}
    guard: ClassVar[threading.Lock] = threading.Lock()

    def __init__(self) -> None:
        """Creates a client; the process starts on first use."""
        self.lock = threading.Lock()
        self.process: subprocess.Popen[bytes] | None = None
        self.channel: connection.Connection | None = None

    def start(self) -> connection.Connection:
        """Starts (or restarts) the worker process.

        Returns:
            The connection to the live worker process.
        """
        if (
            self.process is not None
            and self.process.poll() is None
            and self.channel is not None
        ):
            return self.channel
        self.shutdown()
        logger.info("starting the PyTorch worker process")
        helper = ipc.Helper.launch("scmle.models.deeplearning")
        self.process, parent = helper.process, helper.channel
        self.channel = parent
        return parent

    def request(self, operation: str, payload: tuple[Any, ...]) -> Any:
        """Sends one request and returns the reply.

        Args:
            operation: `fit`, `call`, `probe` or `embed`.
            payload: Operation arguments.

        Returns:
            The value the worker replied with.

        Raises:
            WorkerError: If the worker reports an error or dies.
        """
        with self.lock:
            channel = self.start()
            try:
                channel.send((operation, payload))
                status, value = channel.recv()
            except (EOFError, OSError) as error:
                self.shutdown()
                logger.exception("the PyTorch worker process died")
                raise WorkerError("the PyTorch worker process died") from error
        if status == "error":
            logger.error("the PyTorch worker failed on %s", operation)
            raise WorkerError(
                f"{value.get('kind')}: {value.get('message')}",
                {"failure": dict(value)},
            )
        return value

    def shutdown(self) -> None:
        """Stops the worker process if it is running."""
        if self.channel is not None:
            self.channel.close()
            self.channel = None
        if self.process is not None:
            if self.process.poll() is None:
                self.process.kill()
            self.process.wait(timeout=5)
            self.process = None

    @classmethod
    def shared(cls) -> "Client":
        """Returns this process's worker client (one worker per process).

        Safe to call from several threads: the first creates the client, and
        every other caller gets that same one.

        Returns:
            The worker client registered for the current process id.
        """
        pid = os.getpid()
        found = cls.instances.get(pid)
        if found is not None:
            return found
        with cls.guard:
            found = cls.instances.get(pid)
            if found is None:
                found = cls.instances[pid] = cls()
                atexit.register(found.shutdown)
            return found
