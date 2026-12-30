"""What a job process runs: ``python -m scmle.runners.entrypoint``.

Reads ``SCMLE_RUN_ID``, ``SCMLE_ATTEMPT``, ``SCMLE_STORE_URI`` and
``SCMLE_SPEC_DIGEST`` from the environment (set by the runner that started
the process or container), opens the store (confined to the namespace of
``SCMLE_TENANT`` when it is set), loads ``runs/<id>/spec.json``,
refuses a spec whose digest differs from the one the runner started, and runs
the workload named by ``SCMLE_WORKLOAD`` (default
`scmle.runners.project:project`) under the training role (`Entrypoint`).

The exit status is a `base.Exit`: 0 when the workload returned, 75 for a
transient error (a retry may pass), 143 when SIGTERM interrupted it (a
preemption or a stop: the workload is interrupted at once and again at its
next checkpoint, should it swallow the first), and 1 for anything else, with
the traceback on stderr.
"""

from collections.abc import Callable
from collections.abc import Iterator
from collections.abc import Mapping
import contextlib
import importlib
import json
import logging
import os
import signal
import sys
import threading
from types import FrameType
from typing import Any
from urllib.parse import urlsplit
from urllib.request import url2pathname

from scmle.contracts import errors
from scmle.runners import base
from scmle.runners import checkpoint
from scmle.runners import local
from scmle.runners import roles
from scmle.runners import spawn
from scmle.runtime import retry
from scmle.storage import objectstore
from scmle.storage import tenancy

logger = logging.getLogger(__name__)


class Alarm:
    """Turns SIGTERM into `local.PreemptedError` for the running workload.

    The first signal raises in the workload at once; `check`, called after
    every checkpoint, raises again in case the workload caught the first.

    Attributes:
        raised: Whether SIGTERM arrived.
    """

    def __init__(self) -> None:
        """Initializes an alarm that has not gone off."""
        self.raised = False

    def ring(self, number: int, frame: FrameType | None) -> None:  # noqa: ARG002 -- signal handler signature
        """Handles SIGTERM.

        Args:
            number: The signal.
            frame: The interrupted frame. Unused.

        Raises:
            PreemptedError: Always, so the workload stops now.
        """
        self.raised = True
        raise local.PreemptedError(f"signal {number}")

    def check(self, step: int) -> None:  # noqa: ARG002 -- hook signature
        """Raises if SIGTERM arrived (the checkpoint hook).

        Args:
            step: The step just saved. Unused.

        Raises:
            PreemptedError: If SIGTERM arrived.
        """
        if self.raised:
            raise local.PreemptedError("signal after checkpoint")

    @contextlib.contextmanager
    def armed(self) -> Iterator[None]:
        """Handles SIGTERM inside the block, restoring the old handler after.

        Outside the main thread (a test calling `main` from a worker) no
        handler can be installed and the block runs without one.

        Yields:
            Nothing.
        """
        if threading.current_thread() is not threading.main_thread():
            yield
            return
        previous = signal.signal(signal.SIGTERM, self.ring)
        try:
            yield
        finally:
            signal.signal(signal.SIGTERM, previous)


class Entrypoint:
    """Runs the job a job process's environment describes.

    Attributes:
        environ: The environment (`SCMLE_RUN_ID`, `SCMLE_ATTEMPT`,
            `SCMLE_STORE_URI`, `SCMLE_SPEC_DIGEST`, `SCMLE_WORKLOAD`,
            `SCMLE_TENANT`).
        store: The training store, or None to open it from
            `SCMLE_STORE_URI`.
        alarm: Turns SIGTERM into `local.PreemptedError`.
    """

    def __init__(self, environ: Mapping[str, str], store: Any = None) -> None:
        """Initializes the entrypoint.

        Args:
            environ: The job's environment.
            store: The training store; opened from `SCMLE_STORE_URI`
                (confined to the tenant of `environ`) if None.
        """
        self.environ = environ
        self.store = store
        self.alarm = Alarm()

    def mount(self, uri: str) -> objectstore.Depot:
        """Opens a `file://` store, confined to the tenant `SCMLE_TENANT` names.

        The confinement follows `environ`, the job's environment: a runner
        started with `SCMLE_TENANT` registers its specs in the tenant's
        namespace and its jobs inherit the variable, so both open the store
        the same way (`tenancy.Tenancy.confine`).

        Args:
            uri: Store URI.

        Returns:
            A local object store at the path of the URI; with `SCMLE_TENANT`
            set, that store confined to the tenant's namespace (`tenancy`).

        Raises:
            ConfigError: If the scheme is not supported.
            TenantError: If `SCMLE_TENANT` is not a valid tenant name.
        """
        parts = urlsplit(uri)
        if parts.scheme == "file":
            # url2pathname turns /C:/dir into C:\\dir on Windows
            store = objectstore.Disk(url2pathname(parts.path))
            return tenancy.Tenancy.confine(store, self.environ)
        logger.debug("refused store URI scheme %s", parts.scheme)
        raise errors.ConfigError(
            f"unsupported store URI scheme {parts.scheme!r}; only file:// is "
            "built in, so open any other store in your own workload"
        )

    def resolve(self) -> Callable[[local.Context], None]:
        """Imports the workload `SCMLE_WORKLOAD` names as ``module:name``.

        An unimportable module raises ImportError and a missing name raises
        AttributeError.

        Returns:
            The workload (`spawn.DEFAULT_WORKLOAD` when the variable is
            unset).

        Raises:
            ConfigError: If the name has no `:`.
        """
        name = self.environ.get("SCMLE_WORKLOAD", spawn.DEFAULT_WORKLOAD)
        module, separator, function = name.partition(":")
        if not separator:
            logger.debug("refused workload name without a colon")
            raise errors.ConfigError("SCMLE_WORKLOAD must be module:function")
        found = getattr(importlib.import_module(module), function)
        workload: Callable[[local.Context], None] = found
        return workload

    def respec(self, store: objectstore.Depot) -> base.Job:
        """Rebuilds the spec stored for the run `SCMLE_RUN_ID` names.

        Args:
            store: Durable storage.

        Returns:
            The job spec stored at `runs/<run_id>/spec.json` (see
            `base.Job.read`).
        """
        run = self.environ["SCMLE_RUN_ID"]
        data = store.get(f"runs/{run}/spec.json")[0]
        return base.Job.read(json.loads(data))

    def launch(self) -> None:
        """Loads and verifies the spec, then runs the workload on it.

        Raises:
            ConfigError: If the stored spec is not the one started.
        """
        run = self.environ["SCMLE_RUN_ID"]
        attempt = int(self.environ.get("SCMLE_ATTEMPT", "1"))
        training = self.store or self.mount(self.environ["SCMLE_STORE_URI"])
        spec = self.respec(training)
        spec.verify(self.environ.get("SCMLE_SPEC_DIGEST"))
        context = local.Context(
            store=roles.Store(training, roles.TRAINING_ROLE),
            run=run,
            attempt=attempt,
            spec=spec,
            checkpoints=checkpoint.Store(training, run),
            hook=self.alarm.check,
        )
        logger.info("attempt %d of run %s starts", attempt, run)
        self.resolve()(context)

    def main(self) -> int:
        """Runs the job described by `environ`.

        Any exception from loading the spec or running the workload is
        written to stderr with its traceback instead of being raised.

        Returns:
            A `base.Exit`: `SUCCEEDED` if the workload returned,
            `INTERRUPTED` after SIGTERM or a `PreemptedError`, `TRANSIENT`
            for a transient error, otherwise `FAILED`. That includes a stored
            spec whose digest differs from `SCMLE_SPEC_DIGEST`.
        """
        try:
            with self.alarm.armed():
                self.launch()
        except local.PreemptedError as error:
            # handled: reported as the interrupted exit status
            sys.stderr.write(f"interrupted: {error}\n")
            return base.Exit.INTERRUPTED
        except retry.TransientError as error:
            # handled: the traceback goes to stderr, a retryable exit status
            sys.stderr.write(errors.Failure.of(error).trace)
            return base.Exit.TRANSIENT
        except Exception as error:  # noqa: BLE001 -- process boundary
            # handled: the full traceback is written to stderr, exit code 1
            sys.stderr.write(errors.Failure.of(error).trace)
            return base.Exit.FAILED
        return base.Exit.SUCCEEDED


if __name__ == "__main__":
    sys.exit(Entrypoint(os.environ).main())
