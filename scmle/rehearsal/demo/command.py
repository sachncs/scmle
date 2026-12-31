"""The local demo: train, evaluate, package, predict, monitor, roll back.

The command line (`run`, `prepare` or `verify`) and the two ways through the
demo: `run` natively, and `verify` against the services of the compose file.
"""

import abc
import argparse
import dataclasses
import json
import logging
import os
import pathlib
import time
from typing import IO
from typing import Any
from typing import ClassVar

from scmle.deploy import mocks
from scmle.deploy import parity
from scmle.rehearsal.demo import client
from scmle.rehearsal.demo import fixture
from scmle.rehearsal.demo import journal
from scmle.rehearsal.demo import stages

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Action(abc.ABC):
    """One action of the demo's command line, holding its arguments.

    Each subclass names its action, declares its own arguments and performs
    it; defining a subclass registers it.

    Attributes:
        workdir: Working directory; created as needed.
        data: Directory holding the demo datasets.
        stream: Where each step and the verdict are written, or None to
            write nothing; the command line passes its standard output.
    """

    name: ClassVar[str] = ""
    actions: ClassVar[dict[str, type["Action"]]] = {}

    workdir: pathlib.Path
    data: pathlib.Path = fixture.DATA_DIRECTORY
    stream: IO[str] | None = None

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Registers a named subclass as an action of the command line.

        Args:
            **kwargs: Passed on to `object.__init_subclass__`.
        """
        # Named, not bare: the slotted dataclass is a new class, so the bare
        # form's implicit class cell is not a base of `cls` before 3.14.
        super(Action, cls).__init_subclass__(**kwargs)
        if cls.name:
            Action.actions[cls.name] = cls

    @classmethod
    def declare(cls, parser: argparse.ArgumentParser) -> None:
        """Adds the action's arguments to its subcommand parser.

        Args:
            parser: The subcommand's parser.
        """
        parser.add_argument("--workdir", type=pathlib.Path, required=True)
        parser.add_argument(
            "--data", type=pathlib.Path, default=fixture.DATA_DIRECTORY
        )

    @abc.abstractmethod
    def perform(self) -> journal.Transcript:
        """Performs the action.

        Returns:
            The transcript of what the action did.
        """

    def transcript(self) -> journal.Transcript:
        """Starts the transcript the action records its steps in.

        Returns:
            An empty transcript writing to `stream`.
        """
        return journal.Transcript(stream=self.stream)

    @classmethod
    def main(
        cls, stream: IO[str] | None, arguments: list[str] | None = None
    ) -> int:
        """Runs the command line (`run`, `prepare` or `verify`).

        Writes `transcript-<action>.json` into the working directory, and
        each step and the verdict (`DEMO PASSED` or `DEMO FAILED`) to
        `stream`.

        Args:
            stream: The command's output, or None to write nothing there.
            arguments: Command-line arguments; None reads `sys.argv`.

        Returns:
            0 if every recorded step held, otherwise 1.
        """
        parser = argparse.ArgumentParser(
            description=__doc__.split("\n\n")[0]  # pyright: ignore[reportOptionalMemberAccess]  # the module docstring is always present
        )
        subparsers = parser.add_subparsers(dest="action", required=True)
        for name, action in Action.actions.items():
            action.declare(subparsers.add_parser(name))
        options = vars(parser.parse_args(arguments))
        chosen = Action.actions[options.pop("action")](
            stream=stream, **options
        )
        logger.info("demo action %s starting", chosen.name)
        transcript = chosen.perform()
        chosen.workdir.mkdir(parents=True, exist_ok=True)
        (chosen.workdir / f"transcript-{chosen.name}.json").write_text(
            json.dumps(
                transcript.encode(), indent=2, sort_keys=True, default=str
            ),
            encoding="utf-8",
            newline="\n",
        )
        if stream is not None:
            stream.write(
                "DEMO PASSED\n" if transcript.passed else "DEMO FAILED\n"
            )
            stream.flush()
        return 0 if transcript.passed else 1


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Run(Action):
    """Runs the whole demo natively.

    Attributes:
        store: Base URL of an object store; a local mock is started if None.
        metrics: Base URL of a metrics sink; a local mock is started if None.
    """

    name: ClassVar[str] = "run"

    store: str | None = None
    metrics: str | None = None

    @classmethod
    def declare(cls, parser: argparse.ArgumentParser) -> None:
        """Adds the working directory, data, store and sink arguments.

        Args:
            parser: The subcommand's parser.
        """
        # Named, not bare: the slotted dataclass is a new class, so the bare
        # form's implicit class cell is not a base of `cls` before 3.14.
        super(Run, cls).declare(parser)
        parser.add_argument("--store-url", dest="store")
        parser.add_argument("--metrics-url", dest="metrics")

    def perform(self) -> journal.Transcript:
        """Runs every step of the demo against local services.

        Returns:
            The transcript. An exception in any step is recorded as a failed
            final step instead of being raised.
        """
        live = stages.Live(
            workdir=self.workdir, data=self.data, transcript=self.transcript()
        )
        transcript = live.transcript
        depot = collector = None
        try:
            store, metrics = self.store, self.metrics
            if store is None:
                depot = mocks.Depot(self.workdir / "object-store")
                depot.start()
                store = depot.address
            if metrics is None:
                collector = mocks.Collector(self.workdir / "metrics.jsonl")
                collector.start()
                metrics = collector.address
            paths = live.prepare()
            fetched = live.mirror(client.Endpoint(base=store), paths["service"])
            endpoint, child, startup = live.serve(fetched)
            live.score(endpoint, fetched)
            live.corroborate(paths["golden_service"])
            live.reject(paths["service"])
            started = time.monotonic()
            drill = live.rollback()
            transcript.record(
                "monitor and rollback drill",
                started,
                ok=drill["rolled_back"]
                and drill["champion_before_rollback"]
                == fixture.PROMOTED_VERSION
                and drill["champion_after_rollback"] == 1
                and drill["serves_restored_model"]
                and drill["audit_has_rollback_check"],
                **drill,
            )
            live.instrument(
                endpoint=endpoint,
                child=child,
                sink=client.Endpoint(base=metrics),
                rolled=drill["rolled_back"],
                startup=startup,
            )
        except Exception as error:  # noqa: BLE001 -- the transcript must show why it stopped
            # handled: returned as a failed final step with the error text
            logger.warning("demo stopped: %s", type(error).__name__)
            transcript.record(
                "demo stopped",
                time.monotonic(),
                ok=False,
                error=repr(error)[:500],
            )
        finally:
            for item in live.children:
                item.halt()
            for mock in (depot, collector):
                if mock is not None:
                    mock.stop()
        return transcript


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Prepare(Action):
    """Trains, evaluates, registers and packages for the compose file."""

    name: ClassVar[str] = "prepare"

    def perform(self) -> journal.Transcript:
        """Prepares the working directory the compose services read.

        Returns:
            The transcript of the training and packaging steps.
        """
        rehearsal = stages.Rehearsal(
            workdir=self.workdir, data=self.data, transcript=self.transcript()
        )
        rehearsal.prepare()
        return rehearsal.transcript


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Verify(Action):
    """Makes the checks the compose test runner makes against containers.

    Attributes:
        api: Base URL of the running service.
        golden: Base URL of the service running the golden reference model.
        metrics: Base URL of the metrics sink.
    """

    name: ClassVar[str] = "verify"

    api: str
    golden: str
    metrics: str

    @classmethod
    def declare(cls, parser: argparse.ArgumentParser) -> None:
        """Adds the working directory, data and service URL arguments.

        Args:
            parser: The subcommand's parser.
        """
        # Named, not bare: the slotted dataclass is a new class, so the bare
        # form's implicit class cell is not a base of `cls` before 3.14.
        super(Verify, cls).declare(parser)
        parser.add_argument("--api-url", dest="api", required=True)
        parser.add_argument("--golden-api-url", dest="golden", required=True)
        parser.add_argument("--metrics-url", dest="metrics", required=True)

    def perform(self) -> journal.Transcript:
        """Checks the compose services, prepared by `prepare`.

        `data` holds `fresh.csv`.

        Returns:
            The transcript; it stops after the first step if the services do
            not become ready.
        """
        rehearsal = stages.Rehearsal(
            workdir=self.workdir, data=self.data, transcript=self.transcript()
        )
        transcript = rehearsal.transcript
        api = client.Endpoint(base=self.api)
        golden = client.Endpoint(base=self.golden)
        client.Authenticator.install(os.environ, (self.api, self.golden))
        started = time.monotonic()
        ready = api.settle() is not None and golden.settle() is not None
        transcript.record("services ready", started, ok=ready)
        if not ready:
            return transcript
        started = time.monotonic()
        checks = rehearsal.compare(api, self.workdir / "service" / "model")
        transcript.record(
            "predict (online and batch)",
            started,
            ok=checks["online_matches_bundle"]
            and checks["batch_matches_bundle"]
            and checks["same_digest"],
            **checks,
        )
        started = time.monotonic()
        report = parity.Goldens.crosscheck(
            self.golden, fixture.GOLDEN_DIRECTORY, "cross_environment", 30.0
        )
        transcript.record(
            "golden-record parity", started, ok=bool(report["passed"])
        )
        started = time.monotonic()
        drill = rehearsal.rollback()
        transcript.record(
            "monitor and rollback drill",
            started,
            ok=drill["rolled_back"] and drill["champion_after_rollback"] == 1,
            **drill,
        )
        started = time.monotonic()
        accepted = client.Endpoint(base=self.metrics).push(
            {"drift_rollback_drill": (1.0, "bool")}, "v1"
        )
        transcript.record("ship metrics", started, ok=accepted == 1)
        return transcript
