r"""Runners on this machine: inline, and the command line for the others.

`Runner` runs the workload, a callable that receives a `Context`, inline in
this process. The workload saves progress with `context.step(n, state)`, and
on a restart asks `context.resume()` for the last good checkpoint. `step` is
also where this runner checks the cost budget and the timeout, and where an
injected interruption (a stand-in for a preemption) strikes, right after the
checkpoint is saved.

`Command` runs a job spec with a runner of `scmle.runners.spawn` (a child
process, or a container through the Docker CLI):

    python -m scmle.runners.local --store store --spec job.json \
        --serving svc --runner container --image scmle:1.0 \
        --put data/train.csv=train.csv
"""

import argparse
from collections.abc import Callable
from collections.abc import Mapping
import dataclasses
import functools
import json
import logging
import os
import pathlib
import sys
from typing import Any

from scmle.contracts import errors
from scmle.runners import base
from scmle.runners import checkpoint
from scmle.runners import roles
from scmle.runners import spawn
from scmle.runtime import retry
from scmle.storage import objectstore
from scmle.storage import tenancy

logger = logging.getLogger(__name__)


class PreemptedError(errors.ScmleError):
    """The platform took the job away (preemption); retry from a checkpoint."""


class StoppedError(errors.ScmleError):
    """The supervisor stopped the job (budget or timeout)."""


@dataclasses.dataclass(slots=True, kw_only=True)
class Context:
    """What a workload sees.

    Attributes:
        store: Durable storage, limited to the training role.
        run: The run.
        attempt: Attempt number, from 1.
        spec: The job spec.
        checkpoints: This run's checkpoints.
        hook: Called by `step` after saving (interruption, budget).
    """

    store: roles.Store
    run: str
    attempt: int
    spec: base.Job
    checkpoints: checkpoint.Store
    hook: Callable[[int], None] = lambda step: None  # noqa: ARG005 -- hook signature

    def resume(self) -> checkpoint.Checkpoint | None:
        """Finds where to resume.

        Corrupt checkpoints passed over on the way are recorded in durable
        storage (`checkpoint.Store.record`), so a restart from an older step
        or from zero is on file (ERR-10).

        Returns:
            The newest checkpoint that verifies, or None at a fresh start.
        """
        found = self.checkpoints.latest()
        self.checkpoints.record(self.attempt, found)
        return found

    def step(self, number: int, state: Any) -> None:
        """Saves a checkpoint, then lets the supervisor act.

        The hook may then raise `PreemptedError` (the platform interrupts
        after this step) or `StoppedError` (the budget or timeout stops the
        job).

        Args:
            number: Step number.
            state: JSON-serializable state to save.
        """
        self.checkpoints.save(number, state)
        self.hook(number)

    def finish(self, result: Mapping[str, Any]) -> None:
        """Records the job's result (metrics, trial results, evidence).

        Args:
            result: JSON-serializable mapping, stored as the run's result.
        """
        body = json.dumps(dict(result), indent=2, sort_keys=True).encode()
        self.store.put(f"runs/{self.run}/result.json", body)


Workload = Callable[[Context], None]
Interruption = Callable[[int, int], bool]


class Runner(base.Runner):
    """Runs the workload inline, as the job.

    Attributes:
        workload: The training function.
        interruptions: Decides which steps are interrupted, or None.
        jobs: Outcome of each submitted attempt, by job id.
    """

    kind = "local"

    def __init__(
        self,
        store: Any,
        workload: Workload,
        *,
        identity: str,
        interruptions: Interruption | None = None,
        **options: Any,
    ) -> None:
        """Initializes the runner.

        Args:
            store: Durable storage (any `Depot`).
            workload: The training function.
            identity: The serving identity (see `Runner`).
            interruptions: `(attempt, step) -> bool`; true makes the job
                interrupted right after that step's checkpoint.
            **options: `clock` and `interval` (see `Runner`).
        """
        super().__init__(store, identity=identity, **options)
        self.workload = workload
        self.interruptions = interruptions
        self.jobs: dict[str, base.Status] = {}

    def submit(self, spec: base.Job, attempt: int) -> base.Ticket:
        """Runs the workload to completion and remembers how it ended.

        An interruption becomes `INTERRUPTED`, a supervisor stop `CANCELLED`, a
        transient error a retryable `FAILED`, and any other exception a
        non-retryable `FAILED` carrying its type and message (cut to 300
        characters).

        Args:
            spec: The job.
            attempt: Attempt number, from 1.

        Returns:
            The handle of the finished attempt.
        """
        handle = base.Ticket(
            identifier=f"local-{spec.identifier}-{attempt}", attempt=attempt
        )
        context = Context(
            store=roles.Store(self.store, roles.TRAINING_ROLE),
            run=spec.identifier,
            attempt=attempt,
            spec=spec,
            checkpoints=checkpoint.Store(self.store, spec.identifier),
            hook=functools.partial(self.hook, attempt),
        )
        try:
            self.workload(context)
            status = base.Status(state=base.State.SUCCEEDED)
        except PreemptedError:
            # handled: interruption recorded as INTERRUPTED job status
            status = base.Status(
                state=base.State.INTERRUPTED, reason="interrupted"
            )
        except StoppedError:
            # handled: supervisor stop recorded as CANCELLED job status
            status = base.Status(state=base.State.CANCELLED, reason="stopped")
        except retry.TransientError as error:
            # handled: transient error recorded as retryable FAILED status
            status = base.Status(
                state=base.State.FAILED,
                reason=f"transient: {error}",
                retryable=True,
            )
        except Exception as error:
            logger.exception("job %s failed", handle.identifier)
            reason = errors.Failure.of(error).text[: spawn.TAIL]
            status = base.Status(state=base.State.FAILED, reason=reason)
        self.jobs[handle.identifier] = status
        return handle

    def hook(self, attempt: int, step: int) -> None:
        """Lets the supervisor act after a checkpoint.

        Args:
            attempt: The running attempt.
            step: The step just saved.

        Raises:
            StoppedError: If the supervisor wants the job stopped.
            PreemptedError: If the injected interruption strikes at this
                attempt and step.
        """
        if self.watch() is not None:
            raise StoppedError
        if self.interruptions and self.interruptions(attempt, step):
            raise PreemptedError

    def poll(self, handle: base.Ticket) -> base.Status:
        """Reports the remembered outcome.

        Args:
            handle: The attempt.

        Returns:
            The status the attempt ended with.
        """
        return self.jobs[handle.identifier]

    def cancel(self, handle: base.Ticket, reason: str) -> None:
        """Does nothing: the attempt already ended.

        Args:
            handle: The attempt. Unused.
            reason: Why it is stopped. Unused.
        """


class Command:
    """The command line: runs a job spec on this machine.

    Attributes:
        options: The parsed command line.
    """

    def __init__(self, arguments: list[str] | None = None) -> None:
        """Parses the command line.

        Args:
            arguments: Command-line arguments; None reads `sys.argv`.
        """
        parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])  # pyright: ignore[reportOptionalMemberAccess]  # the module docstring is always present
        parser.add_argument("--store", required=True, help="store directory")
        parser.add_argument("--spec", required=True, help="job spec JSON file")
        parser.add_argument("--serving", required=True, help="serving identity")
        parser.add_argument(
            "--runner", choices=sorted(spawn.Process.kinds()), default="process"
        )
        parser.add_argument(
            "--image", default="", help="for --runner container"
        )
        parser.add_argument("--workload", default=spawn.DEFAULT_WORKLOAD)
        parser.add_argument("--poll", type=float, default=1.0, help="seconds")
        parser.add_argument(
            "--put", action="append", default=[], help="KEY=PATH, stored first"
        )
        self.options = parser.parse_args(arguments)

    def execute(self) -> base.Manifest:
        """Stores the `--put` files and runs the spec to a final state.

        Returns:
            The final manifest.

        Raises:
            ConfigError: If a `--put` item is not `KEY=PATH`.
        """
        options = self.options
        store = tenancy.Tenancy.confine(
            objectstore.Disk(options.store), os.environ
        )
        for item in options.put:
            key, separator, path = item.partition("=")
            if not separator:
                logger.debug("refused a --put item without '='")
                raise errors.ConfigError(f"--put needs KEY=PATH, got {item!r}")
            store.put(key, pathlib.Path(path).read_bytes())
        record = json.loads(pathlib.Path(options.spec).read_text("utf-8"))
        kind = spawn.Process.kinds()[options.runner]
        runner = kind(
            store,
            identity=options.serving,
            workload=options.workload,
            interval=options.poll,
            **kind.extras(options),
        )
        return runner.run(base.Job.read(record))

    def run(self) -> int:
        """Runs the command.

        Returns:
            0 if the run succeeded, otherwise 1 (the final state or the error
            goes to stderr).
        """
        try:
            manifest = self.execute()
        except (errors.ScmleError, OSError, json.JSONDecodeError) as error:
            # handled: a refused or unreadable job is reported, exit status 1
            sys.stderr.write(f"error: {error}\n")
            return 1
        sys.stdout.write(f"{manifest.identifier}: {manifest.state}\n")
        return 0 if manifest.state == base.Progress.SUCCEEDED.value else 1


if __name__ == "__main__":
    sys.exit(Command().run())
