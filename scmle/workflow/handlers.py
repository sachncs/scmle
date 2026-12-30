"""Handlers that connect workflow steps to the rest of the framework."""

from collections.abc import Callable
from collections.abc import Mapping
import dataclasses
import logging
from typing import Any

from scmle.contracts import errors
from scmle.runners import base
from scmle.workflow import executor

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Delegate:
    """A handler that runs a training job through a `Runner`.

    The job's run id should come from the step's idempotency key, so a retry
    or a repeated invocation of the step is the same job and resumes from its
    checkpoints instead of starting over. The job's estimated cost is charged
    to the step.

    Attributes:
        runner: Where the job runs.
        build: Builds the `Job` for a step execution.
    """

    runner: base.Runner
    build: Callable[[executor.Context], base.Job]

    def __call__(self, context: executor.Context) -> Mapping[str, Any]:
        """Runs the training job built for this step execution.

        Args:
            context: The step execution context.

        Returns:
            The run id, result digest, number of attempts and cost of the
            succeeded job.

        Raises:
            PreemptedError: If the job was interrupted on every attempt, so
                the step retries it.
            ScmleError: If the job ended in any other final state.
        """
        manifest = self.runner.run(self.build(context))
        context.spend(manifest.cost)
        if manifest.state == base.Progress.SUCCEEDED:
            return {
                "run_id": manifest.identifier,
                "result_sha256": manifest.digests["result"],
                "attempts": len(manifest.attempts),
                "cost": manifest.cost,
            }
        logger.info("job %s ended %s", manifest.identifier, manifest.state)
        if manifest.state == base.Progress.RETRIES_EXHAUSTED:
            raise executor.PreemptedError(
                f"job {manifest.identifier} was interrupted on every attempt"
            )
        raise errors.ScmleError(
            f"job {manifest.identifier} ended {manifest.state}"
        )
