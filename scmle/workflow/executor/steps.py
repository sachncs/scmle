"""One step: its key, its record, its retries and what earlier runs saved."""

from collections.abc import Mapping
import functools
import logging
from typing import Any
from typing import TypeGuard

from scmle.contracts import errors
from scmle.runtime import retry
from scmle.workflow import definition
from scmle.workflow.executor import context
from scmle.workflow.executor import heartbeat
from scmle.workflow.executor import status

logger = logging.getLogger(__name__)

# Retries for writing a step's success record after the handler succeeded:
# store writes only, never the handler (ERR-7). Policy: three attempts over
# about three seconds ride out a throttled or briefly unreachable store.
WRITES = retry.Retries(
    attempts=3, base_delay_seconds=1.0, factor=2.0, max_delay_seconds=4.0
)

# Characters a failed attempt keeps of a non-framework error's text: enough
# for the exception line and a short message, short enough that a record
# never carries a library's multi-kilobyte dump or a row echoed in it.
CUT = 300


class Steps(heartbeat.Heartbeat):
    """Runs one step with its retries and records what it did."""

    @staticmethod
    def ledger(saved: Mapping[str, Any] | None) -> list[float]:
        """The spend of a step's earlier attempts in this run, one per attempt.

        The record's `spend` list only grows: a re-run step starts from it, so
        what a failed attempt spent stays in the run's tally even when the
        drive dies before it writes the run record (STG-12). A record that
        never ran an attempt (skipped, waiting) has no list and no spend.

        Args:
            saved: The step's stored record, or None.

        Returns:
            A new list of the spend of every earlier attempt.
        """
        if saved is None:
            return []
        return [float(amount) for amount in saved.get("spend", ())]

    @staticmethod
    def done(
        saved: Mapping[str, Any] | None, key: str
    ) -> TypeGuard[Mapping[str, Any]]:
        """Whether a step already succeeded under the same idempotency key.

        Args:
            saved: The step's stored record, or None.
            key: The idempotency key of this attempt.

        Returns:
            True when the record is a success under `key`.
        """
        return (
            saved is not None
            and saved["state"] == status.Phase.SUCCEEDED
            and saved["idempotency_key"] == key
        )

    def key(
        self,
        run_id: str,
        step: definition.Step,
        upstream: Mapping[str, Mapping[str, Any]],
    ) -> str:
        """Computes the step's key from its run, parameters and upstream.

        Args:
            run_id: The run.
            step: The step.
            upstream: Outputs of the steps it depends on, by step name.

        Returns:
            The hex digest of the run id, step name, parameters and the digests
            of the upstream outputs.
        """
        return self.distill(
            [
                run_id,
                step.name,
                dict(step.parameters),
                {k: self.distill(v) for k, v in sorted(upstream.items())},
            ]
        )

    def stash(
        self,
        run_id: str,
        step: definition.Step,
        state: status.Phase,
        **fields: Any,
    ) -> None:
        """Writes a step record through the run's archive (`Bucket.record`).

        Args:
            run_id: The run.
            step: The step.
            state: The step's new state.
            **fields: Further fields stored in the record; `outputs` is the
                step's product.
        """
        made = fields.pop("outputs", None)
        index = self.workflow.steps.index(step)
        with self.guard:
            self.bucket(run_id).record(
                index, step.name, state, 0.0, made, None, **fields
            )

    def note(
        self,
        attempts: list[Mapping[str, Any]],
        attempt: int,
        error: Exception,
        state: str,
    ) -> str:
        """Records a failed attempt.

        A framework error keeps its whole text in a failed attempt; any other
        is cut to `CUT` characters. ERR-20: an InputError was a bare ValueError
        (or TypeError, RuntimeError) and is still cut like one. A retryable
        attempt keeps its whole text.

        Args:
            attempts: The step's attempts so far, appended to in place.
            attempt: The attempt number.
            error: What the handler raised.
            state: `retryable` or `failed`.

        Returns:
            The error text recorded.
        """
        failure = errors.Failure.of(error)
        text = failure.text
        if state == "failed" and (
            not isinstance(error, errors.ScmleError)
            or isinstance(error, errors.InputError)
        ):
            text = text[:CUT]
        attempts.append(
            {
                "attempt": attempt,
                "state": state,
                "error": text,
                "failure": dict(failure.encode()),
            }
        )
        return text

    def begin(
        self,
        run_id: str,
        step: definition.Step,
        attempt: int,
        key: str,
        upstream: Mapping[str, Mapping[str, Any]],
        accrued: float,
    ) -> context.Context:
        """Builds what the handler sees for one attempt, timed from now.

        Args:
            run_id: The run.
            step: The step.
            attempt: The attempt number, from 1.
            key: The step's idempotency key.
            upstream: Outputs of the steps it depends on, by step name.
            accrued: Cost of the run before this attempt.

        Returns:
            The context of the attempt.
        """
        return context.Context(
            run=run_id,
            step=step,
            attempt=attempt,
            key=key,
            upstream=upstream,
            store=self.store,
            started=self.timer(),
            clock=self.timer,
            accrued=accrued,
            budget=self.workflow.budget,
        )

    def keep(
        self,
        run_id: str,
        step: definition.Step,
        key: str,
        attempts: list[Mapping[str, Any]],
        result: Mapping[str, Any],
        spend: list[float],
    ) -> None:
        """Writes the record of a step that succeeded.

        ERR-7: the success record is written outside the handler's retry,
        with its own retries for the store; a write that still fails
        propagates, so a handler that succeeded is neither run again nor
        recorded as failed.

        Args:
            run_id: The run.
            step: The step.
            key: The step's idempotency key.
            attempts: The step's attempts, the last one succeeded.
            result: The handler's outputs.
            spend: The spend of every attempt in the run, earlier drives'
                included; the record's cost is their sum.
        """
        save = functools.partial(
            self.stash,
            run_id,
            step,
            status.Phase.SUCCEEDED,
            idempotency_key=key,
            attempts=attempts,
            outputs=result,
            spend=spend,
            cost=round(sum(spend), 6),
        )
        WRITES.call(save, sleep=self.sleep)

    def process(
        self,
        run_id: str,
        step: definition.Step,
        upstream: Mapping[str, Mapping[str, Any]],
        accrued: float,
    ) -> context.Outcome:
        """Runs one step with its retries.

        A step that already succeeded with the same idempotency key is not run
        again. A transient error is retried after the policy's delay; any other
        error fails the step.

        Args:
            run_id: The run.
            step: The step.
            upstream: Outputs of the steps it depends on, by step name.
            accrued: Cost of the run before this step.

        Returns:
            The final step state value, the handler's outputs (empty on failure)
            and the cost this call incurred (the record keeps every attempt's
            spend, `ledger`).
        """
        key = self.key(run_id, step, upstream)
        saved = self.step(run_id, step.name)
        if self.done(saved, key):
            logger.info("step %s already succeeded under its key", step.name)
            return status.Phase.SUCCEEDED.value, saved["outputs"], 0.0
        handler = self.handlers[step.name]
        attempts: list[Mapping[str, Any]] = []
        earlier = len(spend := self.ledger(saved))
        reason = ""
        for attempt in range(1, step.retries.attempts + 1):
            spent = accrued + sum(spend[earlier:])
            current = self.begin(run_id, step, attempt, key, upstream, spent)
            self.stash(
                run_id,
                step,
                status.Phase.RUNNING,
                idempotency_key=key,
                attempts=attempts,
                spend=spend,
                cost=round(sum(spend), 6),
            )
            try:
                result = dict(handler(current) or {})
                current.check()
            except retry.TransientError as error:
                # handled: transient error saved in attempts and retried; FAILED
                # step record
                spend.append(round(current.spent, 6))
                reason = self.note(attempts, attempt, error, "retryable")
                logger.warning(
                    "step %s attempt %d failed transiently", step.name, attempt
                )
                if attempt < step.retries.attempts:
                    self.sleep(step.retries.delay(attempt))
            except Exception as error:  # noqa: BLE001 -- handler boundary
                # handled: handler exception saved in attempts; step recorded
                # FAILED with error, its text cut by `note`.
                spend.append(round(current.spent, 6))
                reason = self.note(attempts, attempt, error, "failed")
                break
            else:
                spend.append(round(current.spent, 6))
                attempts.append({"attempt": attempt, "state": "succeeded"})
                self.keep(run_id, step, key, attempts, result, spend)
                return (
                    status.Phase.SUCCEEDED.value,
                    result,
                    sum(spend[earlier:]),
                )
        logger.info(
            "step %s failed after %d attempts", step.name, len(attempts)
        )
        self.stash(
            run_id,
            step,
            status.Phase.FAILED,
            idempotency_key=key,
            attempts=attempts,
            error=reason,
            spend=spend,
            cost=round(sum(spend), 6),
        )
        return status.Phase.FAILED.value, {}, sum(spend[earlier:])
