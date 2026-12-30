r"""Runners that start each attempt as a child process or in a container.

`Process` starts each attempt as ``python -m scmle.runners.entrypoint`` in a
child process, and `Container` starts the same entrypoint in a container
image through the Docker CLI (a local daemon, or a remote one named by
``DOCKER_HOST``). Both hand the job the store by URI, read the attempt's end
from its exit status (`base.Exit`), stop it with SIGTERM and then SIGKILL
after a grace period, and keep its output at ``runs/<id>/logs/<n>.txt``.
`scmle.runners.local` runs them from the command line.
"""

import argparse
from collections.abc import Mapping
import dataclasses
import logging
import os
import pathlib
import subprocess  # nosec B404 -- runs the job's own entrypoint and the Docker CLI, never a shell
import sys
import tempfile
from typing import Any
from typing import IO
from typing import Self

from scmle.contracts import errors
from scmle.runners import base
from scmle.storage import objectstore
from scmle.storage import tenancy

logger = logging.getLogger(__name__)

# Seconds between SIGTERM and SIGKILL when a job is stopped: the default of
# `docker stop`, long enough for a workload to finish writing the checkpoint
# it is on (a checkpoint is one atomic object write).
GRACE = 10.0
# Characters of a job's last output line kept as the attempt's reason, the
# same cut the inline runner applies to an exception's text.
TAIL = 300
ENTRYPOINT = ("-m", "scmle.runners.entrypoint")
WORKLOAD = "scmle.runners.project:project"
# The directory holding this `scmle` package: spawn.py sits in scmle/runners,
# two levels below it.
SOURCE = pathlib.Path(__file__).resolve().parents[2]


@dataclasses.dataclass(slots=True, kw_only=True)
class Child:
    """A started job process.

    Attributes:
        process: The child process (the entrypoint, or the Docker client).
        log: Temporary file that receives its stdout and stderr.
        run: The run the attempt belongs to.
        cancelled: Whether the supervisor stopped it.
        status: Its terminal status, once read.
    """

    process: "subprocess.Popen[bytes]"
    log: IO[bytes]
    run: str
    cancelled: bool = False
    status: base.Status | None = None


class Process(base.Runner):
    """Runs each attempt as a child process of the entrypoint.

    Attributes:
        root: The shared store's directory on this machine (a tenant's store
            lies under it; the job confines itself by `SCMLE_TENANT`).
        workload: The workload the entrypoint runs, as `module:function`.
        grace: Seconds between SIGTERM and SIGKILL on a stop.
        directory: Working directory of the job process; None keeps ours.
        jobs: The started attempts, by job id.
    """

    kind = "process"

    def __init__(
        self,
        store: objectstore.Depot,
        *,
        identity: str,
        workload: str = WORKLOAD,
        grace: float = GRACE,
        directory: str | pathlib.Path | None = None,
        **options: Any,
    ) -> None:
        """Initializes the runner.

        Args:
            store: Durable storage; a `LocalObjectStore`, or a tenant's
                `Tenancy` over one, so the job can open it by its `file://`
                URI and the tenant (`environment`).
            identity: The serving identity (see `base.Runner`).
            workload: The workload as `module:function`, importable in the
                job's environment.
            grace: Seconds between SIGTERM and SIGKILL on a stop.
            directory: Working directory of the job process.
            **options: `clock` and `interval` (see `base.Runner`).

        Raises:
            ConfigError: If the store is not a local object store, or a
                tenancy over one, the workload is not `module:function` or the
                grace is negative.
        """
        inner = store.inner if isinstance(store, tenancy.Tenancy) else store
        if not isinstance(inner, objectstore.Disk):
            logger.debug(
                "refused %s store for %s", type(inner).__name__, self.kind
            )
            raise errors.ConfigError(
                f"the {self.kind} runner needs a Disk the job "
                f"can open by URI, not {type(inner).__name__}"
            )
        if ":" not in workload or grace < 0:
            logger.debug("refused workload name or negative grace")
            raise errors.ConfigError(
                "workload must be module:function and grace not negative"
            )
        super().__init__(store, identity=identity, **options)
        self.root = inner.root
        self.workload = workload
        self.grace = grace
        self.directory = directory
        self.jobs: dict[str, Child] = {}

    def uri(self) -> str:
        """Names the store as the job opens it.

        Returns:
            The `file://` URI of the store.
        """
        return self.root.as_uri()

    def environment(self, spec: base.Job, attempt: int) -> dict[str, str]:
        """Builds the variables the entrypoint reads, after the spec's own.

        Args:
            spec: The job.
            attempt: Attempt number, from 1.

        Returns:
            The job's environment. `SCMLE_TENANT` names the runner's tenant,
            or is empty when its store is not confined, whatever the spec
            sets, so a job opens the namespace its runner was given.
        """
        tenant = (
            self.store.tenant if isinstance(self.store, tenancy.Tenancy) else ""
        )
        return {
            **spec.environment,
            tenancy.VARIABLE: tenant,
            "SCMLE_RUN_ID": spec.identifier,
            "SCMLE_ATTEMPT": str(attempt),
            "SCMLE_STORE_URI": self.uri(),
            "SCMLE_SPEC_DIGEST": spec.digest(),
            "SCMLE_WORKLOAD": self.workload,
        }

    def command(self, spec: base.Job, attempt: int) -> list[str]:  # noqa: ARG002 -- the container runner uses them
        """Builds the command that runs one attempt.

        Args:
            spec: The job.
            attempt: Attempt number, from 1.

        Returns:
            The argument vector.
        """
        return [sys.executable, *ENTRYPOINT]

    @staticmethod
    def anchor(environ: Mapping[str, str]) -> dict[str, str]:
        """Copies an environment so a child imports this process's `scmle`.

        A job process starts in its own working directory and resolves
        `scmle` through its own path: an installed copy, or an inherited
        `PYTHONPATH` that may hold different code from the supervisor.
        Putting `SOURCE` first on `PYTHONPATH` makes the job run the
        supervisor's code.

        Args:
            environ: The environment to copy.

        Returns:
            A copy of `environ` whose `PYTHONPATH` starts with `SOURCE`;
            empty entries of the inherited path are dropped.
        """
        inherited = environ.get("PYTHONPATH", "")
        paths = [str(SOURCE), *(p for p in inherited.split(os.pathsep) if p)]
        return {**environ, "PYTHONPATH": os.pathsep.join(paths)}

    @classmethod
    def kinds(cls) -> dict[str, type[Self]]:
        """Lists this runner and every subclass by kind.

        Returns:
            The runner classes, by `kind`.
        """
        found = {cls.kind: cls}
        for subclass in cls.__subclasses__():
            found.update(subclass.kinds())
        return found

    @classmethod
    def extras(cls, options: argparse.Namespace) -> dict[str, Any]:  # noqa: ARG003  # handled: no extra options; the container runner overrides it
        """Picks the command-line options this kind of runner takes.

        Args:
            options: The parsed command line.

        Returns:
            Keyword arguments beyond those every runner takes; none here.
        """
        return {}

    def label(self, spec: base.Job, attempt: int) -> str:
        """Names an attempt (its job id).

        Args:
            spec: The job.
            attempt: Attempt number, from 1.

        Returns:
            `scmle-<kind>-<run_id>-<attempt>`, also the container name.
        """
        return f"scmle-{self.kind}-{spec.identifier}-{attempt}"

    def prepare(self, name: str) -> None:
        """Clears what an earlier supervisor left under `name` (nothing here).

        Args:
            name: The attempt's job id.
        """

    def submit(self, spec: base.Job, attempt: int) -> base.Ticket:
        """Starts the attempt's process.

        Args:
            spec: The job.
            attempt: Attempt number, from 1.

        Returns:
            The handle of the started attempt.

        Raises:
            ConfigError: If the command cannot be started (for example, the
                Docker CLI is not installed).
        """
        name = self.label(spec, attempt)
        self.prepare(name)
        command = self.command(spec, attempt)
        log = tempfile.TemporaryFile()  # noqa: SIM115 -- closed when the attempt is settled
        try:
            process = subprocess.Popen(  # noqa: S603 -- a fixed argument vector, no shell  # nosec B603
                command,
                stdout=log,
                stderr=subprocess.STDOUT,
                env=self.anchor(
                    {**os.environ, **self.environment(spec, attempt)}
                ),
                cwd=self.directory,
            )
        except OSError as error:
            log.close()
            logger.debug("refused to start %s: %s", name, error)
            raise errors.ConfigError(
                f"cannot start {command[0]}: {error}"
            ) from error
        self.jobs[name] = Child(process=process, log=log, run=spec.identifier)
        logger.info("started %s", name)
        return base.Ticket(identifier=name, attempt=attempt)

    def poll(self, handle: base.Ticket) -> base.Status:
        """Reports the attempt's state from its process.

        Args:
            handle: The attempt.

        Returns:
            `RUNNING` while the process runs, then its terminal status.
        """
        child = self.jobs[handle.identifier]
        if child.status is None:
            code = child.process.poll()
            if code is None:
                return base.Status(state=base.State.RUNNING)
            child.status = self.settle(handle, child, code)
        return child.status

    def settle(
        self, handle: base.Ticket, child: Child, code: int
    ) -> base.Status:
        """Reads how an ended attempt went and keeps its output.

        Args:
            handle: The attempt.
            child: Its process.
            code: Its exit status.

        Returns:
            `CANCELLED` if the supervisor stopped it, otherwise what the exit
            status means (`base.Exit.status`).
        """
        child.log.seek(0)
        output = child.log.read()
        child.log.close()
        key = f"runs/{child.run}/logs/{handle.attempt}.txt"
        self.store.put(key, output)
        if child.cancelled:
            return base.Status(state=base.State.CANCELLED, reason="stopped")
        lines = output.decode("utf-8", "replace").strip().splitlines()
        return base.Exit.status(code, lines[-1][-TAIL:] if lines else "")

    def cancel(self, handle: base.Ticket, reason: str) -> None:
        """Stops the attempt: SIGTERM, then SIGKILL after the grace period.

        Args:
            handle: The attempt.
            reason: Why it is stopped.
        """
        child = self.jobs[handle.identifier]
        if child.process.poll() is not None:
            return
        logger.info("stopping %s: %s", handle.identifier, reason)
        child.cancelled = True
        self.stop(handle.identifier, child)

    def stop(self, name: str, child: Child) -> None:  # noqa: ARG002 -- the container runner uses the name
        """Ends a running attempt.

        Args:
            name: The attempt's job id.
            child: Its process.
        """
        child.process.terminate()
        try:
            child.process.wait(self.grace)
        except subprocess.TimeoutExpired:
            # handled: past the grace period the process is killed
            child.process.kill()
            child.process.wait()


class Container(Process):
    """Runs each attempt in a container image, through the Docker CLI.

    The store's directory is bind-mounted at `MOUNT`; the root file system is
    read-only, with a `/tmp` in memory, every capability dropped and the
    job's resources applied as limits. The container keeps its name until its
    end is read, so an out-of-memory kill is told apart from a preemption,
    and is then removed.

    Attributes:
        image: The image reference, ideally pinned by digest.
        client: The Docker CLI.
        user: `uid:gid` the job runs as.
    """

    kind = "container"
    MOUNT = "/store"

    def __init__(
        self,
        store: objectstore.Depot,
        *,
        identity: str,
        image: str,
        client: str = "docker",
        user: str | None = None,
        **options: Any,
    ) -> None:
        """Initializes the runner.

        Args:
            store: Durable storage, a `LocalObjectStore` on a path the Docker
                daemon can mount.
            identity: The serving identity (see `base.Runner`).
            image: The image that holds scmle.
            client: The Docker CLI.
            user: `uid:gid` for the job; defaults to ours, so the files it
                writes are ours, or to the image's 10001 when we are root.
            **options: `workload`, `grace`, `clock` and `interval` (see
                `Process`).

        Raises:
            ConfigError: If `image` is empty.
        """
        if not image.strip():
            logger.debug("refused container runner without an image")
            raise errors.ConfigError("the container runner needs an image")
        super().__init__(store, identity=identity, **options)
        self.image = image
        self.client = client
        owner = getattr(os, "getuid", lambda: 0)()
        group = getattr(os, "getgid", lambda: 0)()
        self.user = user or (f"{owner}:{group}" if owner else "10001:10001")

    def uri(self) -> str:
        """Names the store as the job opens it, inside the container.

        Returns:
            The `file://` URI of the mount.
        """
        return f"file://{self.MOUNT}"

    @classmethod
    def extras(cls, options: argparse.Namespace) -> dict[str, Any]:
        """Picks the image from the command line.

        Args:
            options: The parsed command line.

        Returns:
            The `image` keyword.
        """
        return {"image": options.image}

    def command(self, spec: base.Job, attempt: int) -> list[str]:
        """Builds the `docker run` command of one attempt.

        Values travel in the client's environment (`--env NAME`), not on the
        command line; the job's home is the in-memory `/tmp`.

        Args:
            spec: The job.
            attempt: Attempt number, from 1.

        Returns:
            The argument vector.
        """
        resources = spec.resources
        names = sorted(self.environment(spec, attempt))
        gpus = ["--gpus", str(resources.gpu)] if resources.gpu else []
        return [
            self.client,
            "run",
            "--name",
            self.label(spec, attempt),
            "--init",
            "--read-only",
            "--tmpfs",
            "/tmp",  # noqa: S108 -- the container's in-memory /tmp  # nosec B108
            "--workdir",
            "/tmp",  # noqa: S108 -- the container's in-memory /tmp  # nosec B108
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges",
            "--user",
            self.user,
            "--cpus",
            f"{resources.cpu:g}",
            "--memory",
            f"{resources.memory_mb}m",
            *gpus,
            "--mount",
            f"type=bind,source={self.root},target={self.MOUNT}",
            "--env",
            "HOME=/tmp",
            *[part for name in names for part in ("--env", name)],
            self.image,
            "python",
            *ENTRYPOINT,
        ]

    def call(self, *arguments: str) -> subprocess.CompletedProcess[str]:
        """Runs a Docker CLI command and returns its result.

        Args:
            *arguments: The command after `docker`.

        Returns:
            The finished command, its output captured as text.

        Raises:
            ConfigError: If the Docker CLI cannot be started.
        """
        try:
            return subprocess.run(  # noqa: S603 -- a fixed argument vector, no shell  # nosec B603
                [self.client, *arguments],
                capture_output=True,
                text=True,
                check=False,
            )
        except OSError as error:
            logger.debug("refused to run %s: %s", self.client, error)
            raise errors.ConfigError(
                f"cannot start {self.client}: {error}"
            ) from error

    def prepare(self, name: str) -> None:
        """Removes a container an earlier supervisor left under `name`.

        Args:
            name: The attempt's job id.
        """
        self.call("rm", "--force", name)

    def settle(
        self, handle: base.Ticket, child: Child, code: int
    ) -> base.Status:
        """Reads the end, tells an out-of-memory kill apart, then removes it.

        Args:
            handle: The attempt.
            child: Its Docker client.
            code: The container's exit status.

        Returns:
            A final `FAILED` for an out-of-memory kill; otherwise the status
            `Process.settle` reads.
        """
        found = self.call(
            "inspect", "--format", "{{.State.OOMKilled}}", handle.identifier
        )
        self.call("rm", "--force", handle.identifier)
        status = super().settle(handle, child, code)
        if found.stdout.strip() == "true" and not child.cancelled:
            return base.Status(
                state=base.State.FAILED, reason=f"out of memory (exit {code})"
            )
        return status

    def stop(self, name: str, child: Child) -> None:
        """Stops the container: `docker stop` with the grace period.

        Args:
            name: The attempt's job id (the container's name).
            child: Its Docker client.
        """
        self.call("stop", "--time", f"{int(self.grace)}", name)
        super().stop(name, child)
