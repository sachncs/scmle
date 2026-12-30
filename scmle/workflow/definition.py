"""The workflow definition: one type for every place it runs.

A `Workflow` is a set of named `Step`s with explicit dependencies. A step has
a kind (`ingest`, `train`, `evaluate`, `monitor`, `batch_predict`, or
`approval`), a timeout, a retry policy with backoff, an optional cost budget
and an optional concurrency group. The workflow has an optional schedule, a
cap on concurrent runs and a cost budget for the whole run.

**Automatic versus approved.** A step marked ``effect="approved"`` changes
something that people depend on (for example a batch prediction that is
published, or a model that is promoted). It may only run after an
``approval`` step that it depends on, directly or through other steps. The
definition refuses to exist otherwise, so no run can reach an approved
action without a person's decision.
"""

from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
import enum
import hashlib
import json
import logging
from typing import Any
from typing import ClassVar
from typing import Self

from scmle.contracts import errors
from scmle.contracts import records
from scmle.runtime import engine
from scmle.runtime import retry

logger = logging.getLogger(__name__)

NAME_CHARACTERS = frozenset(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_"
)
MAX_NAME_LENGTH = 64
AUTOMATIC = "automatic"
APPROVED = "approved"


class Kind(enum.StrEnum):
    """What a step does.

    Attributes:
        INGEST: Reads data in.
        TRAIN: Trains a model.
        EVALUATE: Evaluates a model.
        MONITOR: Monitors a model.
        BATCH_PREDICT: Scores a batch of records.
        APPROVAL: Waits for a person's decision.
    """

    INGEST = "ingest"
    TRAIN = "train"
    EVALUATE = "evaluate"
    MONITOR = "monitor"
    BATCH_PREDICT = "batch_predict"
    APPROVAL = "approval"


class Backfill(enum.StrEnum):
    """What to do about schedule slots that were missed.

    Attributes:
        RUN_ALL: Run every missed slot, up to a limit.
        LATEST_ONLY: Run only the newest due slot.
        SKIP: Run a due slot only if it is recent; miss the rest.
    """

    RUN_ALL = "run_all"
    LATEST_ONLY = "latest_only"
    SKIP = "skip"


class Name(str):
    """A validated step or workflow name: 1-64 letters, digits, `-` or `_`."""

    __slots__ = ()

    def __new__(cls, text: str, what: str) -> Self:
        """Checks a candidate name.

        Args:
            text: The candidate name.
            what: What the name is, for the error message.

        Returns:
            The name, unchanged in value.

        Raises:
            ConfigError: If the name is empty, longer than 64 characters or
                holds another character.
        """
        if (
            not text
            or len(text) > MAX_NAME_LENGTH
            or set(text) - NAME_CHARACTERS
        ):
            logger.debug("refused a %s: not a valid name", what)
            raise errors.ConfigError(
                f"{what} must be 1-64 characters of letters, digits, - and _"
            )
        return super().__new__(cls, text)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Step:
    """One unit of work.

    Attributes:
        name: Unique name within the workflow.
        kind: What it does.
        needs: Names of steps that must have succeeded first.
        timeout: Limit for one attempt.
        retries: Attempts and backoff.
        budget: Ceiling for this step's cost, if any.
        concurrency: Steps of one group never run at the same time
            beyond the group's limit (see `Workflow.limits`).
        effect: `automatic`, or `approved` (needs an approval upstream).
        parameters: JSON-ready parameters for the handler.
        approvers: For an approval step, the identities that may decide.
        expiry: For an approval step, how long it waits.
        spelling: Field names to the stored keys; `read` gives the field
            names back.
    """

    spelling: ClassVar[records.Spelling] = records.Spelling(
        renames={
            "depends_on": "needs",
            "timeout_seconds": "timeout",
            "cost_budget": "budget",
            "concurrency_group": "concurrency",
            "expires_seconds": "expiry",
        }
    )

    name: str
    kind: Kind
    needs: tuple[str, ...] = ()
    timeout: float = 3600.0
    retries: retry.Retries = dataclasses.field(
        default_factory=lambda: retry.Retries(
            attempts=3,
            base_delay_seconds=5.0,
            factor=2.0,
            max_delay_seconds=300.0,
        )
    )
    budget: float | None = None
    concurrency: str | None = None
    effect: str = AUTOMATIC
    parameters: Mapping[str, Any] = dataclasses.field(default_factory=dict)
    approvers: tuple[str, ...] = ()
    expiry: float = 86400.0

    def __post_init__(self) -> None:
        """Validates the step.

        Raises:
            ConfigError: If a value is out of range or an approval step has
                no approvers.
        """
        Name(self.name, "step name")
        if self.timeout <= 0 or self.expiry <= 0:
            raise errors.ConfigError("timeouts must be positive")
        if self.budget is not None and self.budget <= 0:
            raise errors.ConfigError("cost_budget must be positive")
        if self.effect not in (AUTOMATIC, APPROVED):
            raise errors.ConfigError("effect must be automatic or approved")
        if self.name in self.needs:
            raise errors.ConfigError(f"step {self.name} depends on itself")
        if self.kind is Kind.APPROVAL and not self.approvers:
            raise errors.ConfigError("an approval step needs approvers")
        if self.kind is Kind.APPROVAL and self.effect == APPROVED:
            raise errors.ConfigError("an approval step is itself automatic")

    def encode(self) -> dict[str, Any]:
        """Builds a JSON-ready form.

        Returns:
            A dict of all fields with the written keys, the kind as its
            value and the retry policy as a dict.
        """
        return self.spelling.write(self.layout(self.retries.encode()))

    def layout(self, retries: Mapping[str, Any]) -> records.Layout:
        """Builds the step's fields under their long names.

        Args:
            retries: The retry policy as it is to be written.

        Returns:
            The step's fields before `spelling` writes them.
        """
        return {
            "name": self.name,
            "kind": self.kind.value,
            "depends_on": list(self.needs),
            "timeout_seconds": self.timeout,
            "retries": dict(retries),
            "cost_budget": self.budget,
            "concurrency_group": self.concurrency,
            "effect": self.effect,
            "parameters": dict(self.parameters),
            "approvers": list(self.approvers),
            "expires_seconds": self.expiry,
        }


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Schedule:
    """When runs start.

    Attributes:
        interval: Time between slots.
        start: Epoch seconds of the first slot.
        backfill: What to do about missed slots.
        burst: Most slots `run_all` executes in one tick.
    """

    interval: float
    start: float = 0.0
    backfill: Backfill = Backfill.LATEST_ONLY
    burst: int = 10

    def __post_init__(self) -> None:
        """Validates the schedule.

        Raises:
            ConfigError: If the interval or `burst` is not positive.
        """
        if self.interval <= 0 or self.burst < 1:
            raise errors.ConfigError("interval and burst must be positive")


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Workflow:
    """The definition.

    Attributes:
        name: Workflow name.
        version: Version label; part of every run's identity.
        steps: The steps.
        schedule: When runs start, if scheduled.
        concurrency: Runs of this workflow allowed at once.
        budget: Ceiling for one run's total cost, if any.
        limits: Concurrency group name to the steps allowed at once (a
            group not listed allows one).
        parallel: Steps the local executor runs at once.
        spelling: Field names to the stored keys; `read` gives the field
            names back.
    """

    spelling: ClassVar[records.Spelling] = records.Spelling(
        {
            "max_concurrent_runs": "concurrency",
            "cost_budget": "budget",
            "group_limits": "limits",
            "max_parallel": "parallel",
        },
        parts={"steps": Step.spelling},
    )

    name: str
    version: str
    steps: tuple[Step, ...]
    schedule: Schedule | None = None
    concurrency: int = 1
    budget: float | None = None
    limits: Mapping[str, int] = dataclasses.field(default_factory=dict)
    parallel: int = 4

    def __post_init__(self) -> None:
        """Validates the whole definition.

        Raises:
            ConfigError: On duplicate names, unknown or cyclic dependencies,
                an approved step with no approval upstream, or bad limits.
        """
        Name(self.name, "workflow name")
        if not self.version or not self.steps:
            raise errors.ConfigError("a workflow needs a version and steps")
        if self.concurrency < 1 or self.parallel < 1:
            raise errors.ConfigError("concurrency limits must be positive")
        if self.budget is not None and self.budget <= 0:
            raise errors.ConfigError("cost_budget must be positive")
        names = [step.name for step in self.steps]
        if len(set(names)) != len(names):
            raise errors.ConfigError("step names must be unique")
        for step in self.steps:
            missing = [d for d in step.needs if d not in names]
            if missing:
                raise errors.ConfigError(
                    f"step {step.name} depends on unknown steps {missing}"
                )
        self.order()
        for step in self.steps:
            if step.effect == APPROVED and not self.gated(step.name):
                raise errors.ConfigError(
                    f"step {step.name} is an approved action but no approval "
                    "step precedes it"
                )

    def step(self, name: str) -> Step:
        """Looks up a step by name.

        Args:
            name: The step name.

        Returns:
            The step called `name`.

        Raises:
            ConfigError: If there is no such step.
        """
        for candidate in self.steps:
            if candidate.name == name:
                return candidate
        raise errors.ConfigError(f"no step {name!r}")

    def order(self) -> tuple[str, ...]:
        """Computes a deterministic topological order (ties broken by name).

        The engine's waves (`scmle.runtime.engine.Dependency.layers`),
        flattened.

        Returns:
            The step names, each after all of its dependencies.
        """
        return tuple(name for layer in self.layers() for name in layer)

    def layers(self) -> tuple[tuple[str, ...], ...]:
        """Groups steps by depth: each layer depends only on earlier ones.

        Returns:
            The layers in order, each a sorted tuple of step names. The
            engine raises `ConfigError` if the dependencies contain a cycle.
        """
        return tuple(
            tuple(step.name for step in layer)
            for layer in engine.NAMES.layers(self.steps)
        )

    def ancestors(self, name: str) -> frozenset[str]:
        """Finds every step `name` depends on, directly or not.

        Args:
            name: The step name.

        Returns:
            The names of all upstream steps.
        """
        found: set[str] = set()
        pending = list(self.step(name).needs)
        while pending:
            current = pending.pop()
            if current not in found:
                found.add(current)
                pending.extend(self.step(current).needs)
        return frozenset(found)

    def gated(self, name: str) -> bool:
        """Reports whether an approval step precedes `name`.

        Args:
            name: The step name.

        Returns:
            True if any upstream step is an approval step.
        """
        return any(
            self.step(a).kind is Kind.APPROVAL for a in self.ancestors(name)
        )

    def quota(self, group: str) -> int:
        """Looks up how many steps of a concurrency group may run at once.

        Args:
            group: The group name.

        Returns:
            The configured limit, or 1 for a group that is not listed.
        """
        return int(self.limits.get(group, 1))

    def encode(self) -> dict[str, Any]:
        """Builds a JSON-ready form.

        Returns:
            A dict of all fields with the written keys, the steps and
            schedule as dicts.
        """
        written = self.spelling.write(self.layout([]))
        written["steps"] = [step.encode() for step in self.steps]
        return written

    def layout(self, steps: Sequence[Mapping[str, Any]]) -> records.Layout:
        """Builds the definition's fields under their long names.

        Args:
            steps: The steps as they are to be written.

        Returns:
            The definition's fields before `spelling` writes them.
        """
        return {
            "name": self.name,
            "version": self.version,
            "steps": [dict(step) for step in steps],
            "schedule": None
            if self.schedule is None
            else {
                "interval_seconds": self.schedule.interval,
                "start_epoch": self.schedule.start,
                "catch_up": self.schedule.backfill.value,
                "max_catch_up": self.schedule.burst,
            },
            "max_concurrent_runs": self.concurrency,
            "cost_budget": self.budget,
            "group_limits": dict(self.limits),
            "max_parallel": self.parallel,
        }

    def digest(self) -> str:
        """Digests the definition.

        Returns:
            The hex SHA-256 of the key-sorted JSON of `encode()`.
        """
        text = json.dumps(self.encode(), sort_keys=True)
        return hashlib.sha256(text.encode()).hexdigest()

    def identify(self, trigger: str) -> str:
        """Derives the durable run id of a trigger.

        Args:
            trigger: Identifies the trigger (a schedule slot, a request).

        Returns:
            The workflow name and a 16-character digest of its name, version
            and the trigger, truncated to 64 characters.
        """
        text = json.dumps(
            [self.name, self.version, trigger], sort_keys=True, default=str
        )
        short = hashlib.sha256(text.encode()).hexdigest()[:16]
        return f"{self.name}-{short}"[:64]

    @classmethod
    def scaffold(
        cls,
        name: str = "scmle-pipeline",
        version: str = "1",
        schedule: Schedule | None = None,
        approvers: Sequence[str] = ("ml-owner",),
        budget: float | None = None,
    ) -> Self:
        """Builds the usual pipeline: ingest through approval to publication.

        Batch prediction publishes results to consumers, so it is an approved
        action behind the approval step; monitoring is automatic.

        Args:
            name: Workflow name.
            version: Version label.
            schedule: When runs start, if scheduled.
            approvers: Identities that may decide the approval step.
            budget: Ceiling for one run's total cost, if any.

        Returns:
            The workflow.
        """
        return cls(
            name=name,
            version=version,
            schedule=schedule,
            budget=budget,
            steps=(
                Step(name="ingest", kind=Kind.INGEST),
                Step(
                    name="train",
                    kind=Kind.TRAIN,
                    needs=("ingest",),
                    concurrency="train",
                ),
                Step(name="evaluate", kind=Kind.EVALUATE, needs=("train",)),
                Step(name="monitor", kind=Kind.MONITOR, needs=("evaluate",)),
                Step(
                    name="approve",
                    kind=Kind.APPROVAL,
                    needs=("evaluate",),
                    approvers=tuple(approvers),
                ),
                Step(
                    name="batch_predict",
                    kind=Kind.BATCH_PREDICT,
                    needs=("approve", "monitor"),
                    effect=APPROVED,
                ),
            ),
        )
