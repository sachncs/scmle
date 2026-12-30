"""The `Runner` template: one place to run a job, with shared supervision."""

import abc
import json
import logging

from scmle.runners import roles
from scmle.runners.base import job
from scmle.runners.base import ledger
from scmle.storage import objectstore

logger = logging.getLogger(__name__)


class Runner(abc.ABC):
    """Runs a `Job` in one place, with the shared supervision.

    Attributes:
        kind: Name of the kind of runner, recorded in the manifest.
        store: Durable storage.
        identity: The identity a job may not run as.
        clock: Time source.
        interval: Seconds between status polls.
        reason: Why the supervisor stopped the current attempt, if it did.
        started: Monotonic start of the current attempt.
        meter: The cost meter of the current run, once it runs.
    """

    kind = "runner"

    def __init__(
        self,
        store: objectstore.Depot,
        *,
        identity: str,
        clock: job.Clock | None = None,
        interval: float = 5.0,
    ) -> None:
        """Initializes the runner.

        Args:
            store: Durable storage for the spec, manifest, checkpoints and
                result. It must outlive the job.
            identity: The identity the serving side uses; a job may
                not run as it.
            clock: Time source (tests inject one).
            interval: Seconds between status polls.
        """
        self.store = store
        self.identity = identity
        self.clock = clock or job.Clock()
        self.interval = interval
        self.reason: job.Progress | None = None
        self.started = 0.0
        self.meter: job.Meter | None = None

    @abc.abstractmethod
    def submit(self, spec: job.Job, attempt: int) -> job.Ticket:
        """Starts one attempt.

        Args:
            spec: The job.
            attempt: Attempt number, from 1.

        Returns:
            The handle of the started attempt.
        """

    @abc.abstractmethod
    def poll(self, handle: job.Ticket) -> job.Status:
        """Reports the attempt's state.

        Args:
            handle: The attempt.

        Returns:
            The state the platform reports.
        """

    @abc.abstractmethod
    def cancel(self, handle: job.Ticket, reason: str) -> None:
        """Asks the platform to stop the attempt.

        Args:
            handle: The attempt.
            reason: Why it is stopped.
        """

    def key(self, run_id: str, name: str) -> str:
        """Builds the key of one of a run's records.

        Args:
            run_id: The run.
            name: `manifest`, `spec` or `result` (where the workload leaves
                its result).

        Returns:
            The object key.
        """
        return f"runs/{run_id}/{name}.json"

    def save(self, manifest: ledger.Manifest) -> None:
        """Writes the manifest atomically.

        Args:
            manifest: The manifest to store.
        """
        body = json.dumps(manifest.encode(), indent=2, sort_keys=True)
        self.store.put(self.key(manifest.identifier, "manifest"), body.encode())

    def load(self, run_id: str) -> ledger.Manifest | None:
        """Reads a run's manifest.

        Args:
            run_id: The run.

        Returns:
            The stored manifest, or None if the run has none.
        """
        try:
            data = self.store.get(self.key(run_id, "manifest"))[0]
        except objectstore.AbsentError:
            # handled: documented None when run has no manifest
            return None
        return ledger.Manifest.decode(json.loads(data))

    def register(self, spec: job.Job) -> ledger.Manifest:
        """Stores the spec, or recognises the same run, or refuses a clash.

        The job's identity is first checked against the serving identity, which
        refuses a job that would run as the serving side with a `ConfigError`.

        Args:
            spec: The job.

        Returns:
            The run's stored manifest, or a new one if the run is new.

        Raises:
            ConflictError: If the id exists with a different spec.
        """
        roles.Identities(training=spec.identity, serving=self.identity).check()
        body = json.dumps(spec.encode(), indent=2, sort_keys=True).encode()
        key = self.key(spec.identifier, "spec")
        try:
            self.store.put(key, body, exclusive=True)
        except objectstore.ExistsError:
            stored = self.store.get(key)[0]
            if stored != body:
                logger.debug("refused run %s: spec differs", spec.identifier)
                raise job.ConflictError(
                    f"run {spec.identifier} exists with a different spec"
                ) from None
        existing = self.load(spec.identifier)
        if existing is not None:
            return existing
        manifest = ledger.Manifest.begin(spec, self.kind)
        self.save(manifest)
        logger.info("registered run %s on %s", spec.identifier, self.kind)
        return manifest

    def run(self, spec: job.Job) -> ledger.Manifest:
        """Runs the spec to a final state, resuming and retrying as declared.

        Calling it again with the same spec after the run finished returns the
        recorded manifest and starts nothing; after an interruption of the
        caller itself it continues the numbering and resumes from the run's
        checkpoints. A spec that clashes with the stored one is refused with
        `ConflictError`, and a job that would run as the serving identity
        with `ConfigError`.

        Args:
            spec: The job.

        Returns:
            The final manifest.
        """
        manifest = self.register(spec)
        if manifest.state in {s.value for s in job.FINAL}:
            return manifest
        meter = job.Meter(spec, manifest.cost)
        policy = spec.retries
        while len(manifest.attempts) < policy.attempts:
            number = len(manifest.attempts) + 1
            ended = self.attempt(spec, manifest, meter, number)
            if ended is not None:
                return self.finish(spec, manifest, ended)
            if len(manifest.attempts) < policy.attempts:
                self.clock.sleep(policy.delay(number))
        return self.finish(spec, manifest, job.Progress.RETRIES_EXHAUSTED)

    def attempt(
        self,
        spec: job.Job,
        manifest: ledger.Manifest,
        meter: job.Meter,
        number: int,
    ) -> job.Progress | None:
        """Runs one attempt.

        Args:
            spec: The job.
            manifest: The run's manifest, updated in place.
            meter: The run's cost meter, updated in place.
            number: Attempt number, from 1.

        Returns:
            The final state of the run if the attempt ended it (success,
            failure, timeout or budget stop), or None if the attempt was
            interrupted or failed retryably and another attempt may follow.
        """
        self.started = self.clock.now()
        self.meter = meter
        self.reason = None
        handle = self.submit(spec, number)
        record = ledger.Attempt(
            attempt=number,
            job_id=handle.identifier,
            state=job.State.RUNNING.value,
            started_at=job.Clock.stamp(),
        )
        manifest.attempts.append(record)
        self.save(manifest)
        stopped: job.Progress | None = None
        while True:
            status = self.poll(handle)
            if status.state in job.TERMINAL:
                stopped = self.reason
                break
            stopped = self.watch()
            if stopped is not None:
                self.cancel(handle, stopped.value)
                status = self.confirm(handle)
                break
            self.clock.sleep(self.interval)
        elapsed = self.clock.now() - self.started
        record.seconds = round(elapsed, 3)
        record.ended_at = job.Clock.stamp()
        record.state = status.state.value
        record.reason = stopped.value if stopped else status.reason
        before = meter.spent
        manifest.cost = round(meter.close(elapsed), 6)
        record.cost = round(manifest.cost - before, 6)
        self.save(manifest)
        return stopped if stopped is not None else status.outcome()

    def watch(self) -> job.Progress | None:
        """Checks the budget and the timeout of the running attempt.

        Returns:
            The reason the attempt must stop (`BUDGET_STOPPED` or
            `TIMED_OUT`), or None if it may continue (or no run is metered);
            the reason is also kept as `reason`.
        """
        if self.meter is not None:
            elapsed = self.clock.now() - self.started
            self.reason = self.meter.verdict(elapsed) or self.reason
        return self.reason

    def confirm(self, handle: job.Ticket) -> job.Status:
        """Polls a cancelled attempt a few times for its terminal state.

        Args:
            handle: The cancelled attempt.

        Returns:
            The terminal status if it appears within about six polls; otherwise
            a `CANCELLED` status with the reason `cancel requested`.
        """
        status = self.poll(handle)
        remaining = 5
        while remaining > 0:
            remaining -= 1
            if status.state in job.TERMINAL:
                return status
            self.clock.sleep(self.interval)
            status = self.poll(handle)
        return job.Status(state=job.State.CANCELLED, reason="cancel requested")

    def finish(
        self, spec: job.Job, manifest: ledger.Manifest, state: job.Progress
    ) -> ledger.Manifest:
        """Seals the manifest with checkpoints, the result and the state.

        A run that succeeded but left no result is recorded as failed.

        Args:
            spec: The job.
            manifest: The run's manifest, updated in place.
            state: The final state of the run.

        Returns:
            The saved manifest.
        """
        manifest.seal(
            self.store,
            state,
            result=self.key(spec.identifier, "result"),
            own=self.key(spec.identifier, "manifest"),
        )
        self.save(manifest)
        logger.info("run %s ended %s", spec.identifier, manifest.state)
        return manifest
