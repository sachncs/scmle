"""What every fault scenario shares: the fleet, the service and its probes.

`Golden` reads the hand-written reference model, `Folder` is a signed
service folder, `Instance` a running service with its probes and `Verdict`
what the probes of a failing service saw. A `Fleet` owns every process a
scenario starts and a `Stage` gives a scenario its fleet, scratch folder and
result. `Scenario` is the base of every scenario: a subclass names its fault
and registers itself under it when it is defined, and `Scenario.rehearse`
runs the registered scenarios through `recovery.Runner`.
"""

import abc
from collections.abc import Mapping
import contextlib
import copy
import dataclasses
import http
import inspect
import json
import logging
import os
import pathlib
import shutil
import subprocess  # nosec B404 - runs our own interpreter and serve.py
import sys
import tempfile
import time
import types
from typing import Any
from typing import ClassVar
from typing import Self

from scmle.artifacts import bundle
from scmle.contracts import errors
from scmle.deploy import mocks
from scmle.deploy import packaging
from scmle.deploy import parity
from scmle.deploy import provenance
from scmle.operations import recovery
from scmle.rehearsal import demo
from scmle.rehearsal.demo import client
from scmle.serving import runtime

logger = logging.getLogger(__name__)

ROTATED_KEY = "scmle-rotated-signing-key-local-recovery-run"
WRONG_KEY = "scmle-wrong-signing-key-local-recovery-run"
MODEL = "recovery-model"
ENVIRONMENT = "production"
GOLDEN = pathlib.Path("deploy/local/golden")
READY_SECONDS = 60.0  # before `recovery.Scale.stretch`
METHOD_CLOCK = "time.monotonic() in the runner"
SPOOLED_SAMPLES = 50  # samples the outage scenario writes to the spool
FULL_TRAFFIC_PERCENT = 100  # a single revision takes all the traffic
LABEL_NOISE_RATE = 0.05  # share of delayed labels that disagree with the truth
INTERRUPTED_STEP_RUNS = 2  # the killed step runs once before and once after


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Golden:
    """The hand-written reference model and its ordinary records.

    Attributes:
        root: The folder of the golden files, relative to the working folder.
    """

    root: pathlib.Path = GOLDEN

    def records(self, count: int = 3) -> list[dict[str, Any]]:
        """The first ordinary golden records.

        Args:
            count: Number of records to return.

        Returns:
            The first `count` records of the golden record file.
        """
        text = (self.root / "records.json").read_text(encoding="utf-8")
        return list(json.loads(text)["records"][:count])

    def specify(self) -> dict[str, Any]:
        """The hand-written reference model's specification.

        Returns:
            The specification of the hand-written reference model.
        """
        return parity.Goldens.load(self.root).spec

    def invert(self) -> dict[str, Any]:
        """The same model with every coefficient negated: a wrong model.

        Returns:
            A copy of the golden specification with negated coefficients and
            intercept, versioned ``golden-inverted``.
        """
        spec = copy.deepcopy(self.specify())
        spec["coefficients"] = {k: -v for k, v in spec["coefficients"].items()}
        spec["intercept"] = -spec["intercept"]
        spec["model_version"] = "golden-inverted"
        return dict(spec)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Folder:
    """A service folder on disk.

    Attributes:
        path: The folder.
    """

    path: pathlib.Path

    @classmethod
    def export(
        cls,
        path: pathlib.Path,
        spec: dict[str, Any],
        key: str = demo.DEMO_SIGNING_KEY,
    ) -> Self:
        """Writes a signed service folder for a specification.

        Args:
            path: The folder to write.
            spec: The reference model's specification.
            key: The signing key.

        Returns:
            The folder written at `path`.
        """
        packaging.Service.scaffold(
            parity.Model(spec=spec).handwrite(), path, key=key
        )
        return cls(path=path)

    def corrupt(self, target: pathlib.Path) -> "Folder":
        """A copy of this folder whose model file had bytes appended.

        Args:
            target: The folder to create; it must not exist yet.

        Returns:
            The copy at `target`.
        """
        shutil.copytree(self.path, target)
        with (target / "model" / bundle.MODEL_FILE).open("ab") as handle:
            handle.write(b"tampered")
        return Folder(path=target)

    def digest(self) -> str:
        """SHA-256 of the model file's bytes (what tampering changes).

        Returns:
            The digest of the folder's model file.
        """
        model = self.path / "model" / bundle.MODEL_FILE
        return provenance.Digest.of(model.read_bytes())


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Verdict:
    """What the probes of a service saw while it was expected to fail.

    Attributes:
        readyz: The last ``/readyz`` status; 0 if it never answered.
        phase: The last ``/readyz`` phase, or None.
        reason: The last ``/readyz`` reason, or None.
        livez: The ``/livez`` status taken afterwards; 0 if unreachable.
        predict: The ``/predict`` status taken afterwards; 0 if unreachable.
    """

    readyz: int = 0
    phase: str | None = None
    reason: str | None = None
    livez: int = 0
    predict: int = 0

    @classmethod
    def decode(cls, data: Mapping[str, Any]) -> Self:
        """Reads a verdict back from `encode`'s dict.

        Args:
            data: The encoded verdict; missing fields take their defaults.

        Returns:
            The verdict.
        """
        names = [field.name for field in dataclasses.fields(cls)]
        return cls(**{name: data[name] for name in names if name in data})

    def encode(self) -> dict[str, Any]:
        """The verdict as a JSON-ready dict.

        Returns:
            The fields ``readyz``, ``phase``, ``reason``, ``livez`` and
            ``predict``, in that order.
        """
        return dataclasses.asdict(self)

    def unready(self) -> bool:
        """Whether the service stayed alive but unready.

        Returns:
            True if ``/livez`` answered 200 while ``/readyz`` and ``/predict``
            answered 503.
        """
        return bool(
            self.livez == http.HTTPStatus.OK
            and self.readyz == http.HTTPStatus.SERVICE_UNAVAILABLE
            and self.predict == http.HTTPStatus.SERVICE_UNAVAILABLE
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Instance:
    """One running service process.

    Attributes:
        process: The service process.
        port: The port it listens on.
        folder: Its service folder.
    """

    process: subprocess.Popen[bytes]
    port: int
    folder: pathlib.Path

    @property
    def base(self) -> str:
        """Base URL of the instance."""
        return f"http://127.0.0.1:{self.port}"

    def endpoint(self) -> demo.Endpoint:
        """The HTTP endpoint of the instance.

        Returns:
            An endpoint at `base`.
        """
        return demo.Endpoint(base=self.base)

    def alive(self) -> bool:
        """Whether the process is still running.

        Returns:
            True while the process has not exited.
        """
        return self.process.poll() is None

    def predict(self, count: int = 3) -> tuple[int, dict[str, Any]]:
        """POSTs the golden records to ``/predict``; unreachable is ``(0, {})``.

        Args:
            count: Number of golden records to send.

        Returns:
            The HTTP status (also for HTTP errors) and the JSON body;
            ``(0, {})`` if the connection fails or times out.
        """
        try:
            return self.endpoint().post(
                "/predict",
                {"records": Golden().records(count)},
                timeout=recovery.Scale.read().stretch(5.0),
            )
        except OSError:
            # handled: documented (0, {}) for unreachable
            logger.debug("the service on port %d is unreachable", self.port)
            return 0, {}

    def boot(self, timeout: float | None = None) -> float | None:
        """Seconds until ``/readyz`` is 200, or None (time-scaled default).

        Args:
            timeout: Seconds to wait; the time-scaled default if None.

        Returns:
            The seconds it took to become ready, or None if it did not within
            the timeout or the process exited first.
        """
        limit = (
            recovery.Scale.read().stretch(READY_SECONDS)
            if timeout is None
            else timeout
        )
        return self.endpoint().settle(demo.Child(process=self.process), limit)

    def ensure(
        self, message: str = "the service did not become ready"
    ) -> float:
        """Boots the instance and refuses to go on if it never became ready.

        Args:
            message: What the error says if it did not.

        Returns:
            The seconds it took to become ready.

        Raises:
            ScmleError: If it did not become ready in the time-scaled wait.
        """
        seconds = self.boot()
        if seconds is None:
            logger.error(
                "a scenario's service on port %d never readied", self.port
            )
            raise errors.ScmleError(message)
        return seconds

    def failing(self, timeout: float | None = None) -> Verdict:
        """Polls ``/readyz`` until the service reports phase ``failed``.

        Polling stops at the first ``failed`` phase or when the wait ends. The
        default wait is 20 s, multiplied by the run's time scale.

        Args:
            timeout: Seconds to wait; the time-scaled default if None.

        Returns:
            The last ``/readyz`` status, phase and reason observed (0, None
            and None if it never answered), then the ``/livez`` and the
            ``/predict`` status taken afterwards; 0 where the service cannot
            be reached.
        """
        wait = (
            recovery.Scale.read().stretch(20.0) if timeout is None else timeout
        )
        deadline = time.monotonic() + wait
        readyz, phase, reason = 0, None, None
        while time.monotonic() < deadline:
            try:
                readyz, body = self.endpoint().get("/readyz", timeout=2.0)
            except OSError:
                # handled: expected while starting; retried until deadline
                time.sleep(0.2)
                continue
            phase, reason = body.get("phase"), body.get("reason")
            if phase == "failed":
                break
            time.sleep(0.2)
        try:
            livez = self.endpoint().get("/livez", timeout=2.0)[0]
        except OSError:
            # handled: recorded livez status 0
            livez = 0
        return Verdict(
            readyz=readyz,
            phase=phase,
            reason=reason,
            livez=livez,
            predict=self.predict()[0],
        )


class Fleet:
    """Owns every process and emulator a scenario starts.

    Attributes:
        instances: The service instances started.
        servers: The emulators started.
        children: The Python child processes started.
    """

    def __init__(self) -> None:
        """Starts with nothing."""
        self.instances: list[Instance] = []
        self.servers: list[mocks.Stub] = []
        self.children: list[subprocess.Popen[str]] = []

    def start(
        self,
        folder: Folder,
        key: str = demo.DEMO_SIGNING_KEY,
        port: int | None = None,
    ) -> Instance:
        """Starts ``serve.py`` of a folder in a subprocess, in production mode.

        The service runs with ``SCMLE_ENV=production`` on 127.0.0.1, with the
        published-key allowance set, a linger of 0 and ``SCMLE_TRUSTED``
        removed from its environment, importing this process's ``scmle``
        (`client.Child.anchor`). The scenarios route their own clients and drain
        an instance before stopping it, so no readiness router needs the
        default linger (`runtime.WINDOW`, 36 s), which would outlast their
        15 s stop waits. Its output is discarded.

        Args:
            folder: A service folder.
            key: The signing key given to the service.
            port: The port to listen on; a free one if None or 0.

        Returns:
            The running instance, which the fleet remembers.
        """
        chosen = port or demo.Child.unused()
        env = {
            **client.Child.anchor(os.environ),
            "HOST": "127.0.0.1",
            "PORT": str(chosen),
            "SCMLE_ENV": "production",
            "SCMLE_SIGNING_KEY": key,
            "SCMLE_ALLOW_PUBLISHED_KEY": "1",
            runtime.LINGER: "0",
        }
        env.pop("SCMLE_TRUSTED", None)
        path = folder.path.resolve()
        process = subprocess.Popen(  # noqa: S603 -- our interpreter, our file  # nosec B603
            [sys.executable, str(path / "serve.py")],
            cwd=path,
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        instance = Instance(process=process, port=chosen, folder=path)
        self.instances.append(instance)
        logger.debug("started a service on port %d", chosen)
        return instance

    def serve(self, server: mocks.Stub) -> mocks.Stub:
        """Starts an emulator and remembers it.

        Args:
            server: The emulator to start.

        Returns:
            `server`, started.
        """
        server.start()
        self.servers.append(server)
        return server

    def child(self, code: str, *arguments: str) -> subprocess.Popen[str]:
        """Starts a Python child process whose standard output is piped.

        Args:
            code: The Python source to run with ``python -c``.
            *arguments: Command-line arguments for the code.

        The child imports this process's ``scmle`` (`client.Child.anchor`).

        Returns:
            The child process (standard output piped as text, standard error
            discarded), which the fleet remembers.
        """
        process = subprocess.Popen(  # noqa: S603 -- our interpreter, our code  # nosec B603
            [sys.executable, "-c", code, *arguments],
            env=client.Child.anchor(os.environ),
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        self.children.append(process)
        return process

    def interrupt(
        self, code: str, path: pathlib.Path, acknowledged: int
    ) -> int:
        """Kills a writer after some acknowledged units.

        Runs the writer, SIGKILLs it after ``acknowledged`` lines and returns
        the highest unit it acknowledged on stdout.

        Args:
            code: The Python source of the writer.
            path: The file the writer works on.
            acknowledged: Number of acknowledged units after which to kill it.

        Returns:
            The highest unit the writer acknowledged, or -1 if none.

        Raises:
            ScmleError: If the writer process has no stdout.
        """
        process = self.child(code, str(path))
        last = -1
        stream = process.stdout
        if stream is None:
            logger.error("a writer process was started without a stdout pipe")
            raise errors.ScmleError("the writer has no stdout")
        for line in stream:
            last = int(line)
            if last + 1 >= acknowledged:
                break
        process.kill()
        process.wait(timeout=15)
        return last

    def close(self) -> int:
        """Stops the emulators, kills every process and closes their pipes.

        Returns:
            The number of service and child processes that had not exited 15
            seconds after being killed. Errors from stopping an emulator are
            ignored.
        """
        for server in self.servers:
            with contextlib.suppress(OSError, errors.ScmleError):
                server.stop()
        for instance in self.instances:
            if instance.alive():
                instance.process.kill()
        for process in self.children:
            if process.poll() is None:
                process.kill()
        stray = 0
        for handle in [i.process for i in self.instances] + self.children:
            try:
                handle.wait(timeout=15)
            except subprocess.TimeoutExpired:
                # handled: counted as stray process, returned
                stray += 1
            for stream in (getattr(handle, "stdout", None), handle.stderr):
                if stream is not None:
                    stream.close()
        return stray


class Stage(contextlib.AbstractContextManager["Stage"]):
    """A scenario's fleet, scratch folder and result, cleaned up on leaving.

    On leaving, the fleet is closed (the processes still alive afterwards are
    recorded in the result's detail) and the folder is removed, whether the
    scenario returned or raised.

    Attributes:
        fleet: The fleet that owns what the scenario starts.
        folder: A fresh scratch folder named after the prefix.
        result: The result the scenario fills in.
    """

    def __init__(self, prefix: str, fault: str, environment: str) -> None:
        """Makes the fleet, the scratch folder and the result.

        Args:
            prefix: Name part to tell the scratch folder apart.
            fault: The fault id of the result.
            environment: Where the scenario runs, as the result reports it.
        """
        self.fleet = Fleet()
        self.folder = pathlib.Path(
            tempfile.mkdtemp(prefix=f"scmle-recovery-{prefix}-")
        )
        self.result = recovery.Outcome(fault=fault, environment=environment)

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: types.TracebackType | None,
    ) -> None:
        """Closes the fleet and removes the scratch folder.

        Args:
            kind: The type of the exception that left the block, if any.
            error: The exception that left the block, if any; it propagates.
            trace: Its traceback, if any.
        """
        self.result.detail["processes_still_alive_after_close"] = (
            self.fleet.close()
        )
        shutil.rmtree(self.folder, ignore_errors=True)


class Scenario(abc.ABC):
    """One local fault scenario, registered under its fault id.

    A concrete subclass names its fault, its folder prefix and its
    environment; defining it registers it in `registry`.

    Attributes:
        fault: The catalogue id of the fault the scenario plays.
        prefix: Name part of the scenario's scratch folder.
        environment: Where the scenario runs, as its result reports it.
        registry: Every concrete scenario class by fault id.
    """

    fault: ClassVar[str]
    prefix: ClassVar[str]
    environment: ClassVar[str]
    registry: ClassVar[dict[str, type["Scenario"]]] = {}

    def __init_subclass__(cls, **options: Any) -> None:
        """Registers a concrete subclass under its fault id.

        Args:
            **options: Passed on to the parent class.
        """
        super().__init_subclass__(**options)
        if not inspect.isabstract(cls):
            Scenario.registry[cls.fault] = cls

    @classmethod
    def rehearse(cls, only: list[str] | None = None) -> dict[str, Any]:
        """Runs the registered scenarios and builds the report.

        Args:
            only: Fault ids to run; all if None. Faults that are not selected
                or have no local scenario are reported as not run, and ids
                outside the catalogue are ignored.

        Returns:
            The report built by `Runner.run`. A scenario that raises is
            recorded in it as a failed fault rather than propagated.
        """
        logger.info("rehearsing the local fault scenarios")
        scenarios = {fault: kind().run for fault, kind in cls.registry.items()}
        return recovery.Runner(scenarios).run(only)

    def run(self) -> recovery.Outcome:
        """Plays the fault on a fresh stage.

        Returns:
            The recovery result of this fault: its checks, its RTO and RPO
            measurements and the details observed.
        """
        logger.info("playing the %s scenario", self.fault)
        with Stage(self.prefix, self.fault, self.environment) as stage:
            self.play(stage.fleet, stage.folder, stage.result)
        return stage.result

    @abc.abstractmethod
    def play(
        self, fleet: Fleet, base: pathlib.Path, result: recovery.Outcome
    ) -> None:
        """Breaks what the fault breaks and fills in the result.

        Args:
            fleet: The fleet that owns what the scenario starts.
            base: The scenario's scratch folder.
            result: The result to fill in.
        """
