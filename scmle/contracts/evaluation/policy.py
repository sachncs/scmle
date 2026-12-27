"""The evaluation policy record and the registry that holds one per task."""

from collections.abc import Iterable
import json
import logging
from typing import Any
from typing import ClassVar
from typing import Self

import pydantic

from scmle.contracts import errors
from scmle.contracts import records
from scmle.contracts import tasks
from scmle.contracts.evaluation import parts
from scmle.contracts.evaluation import support

logger = logging.getLogger(__name__)


class Criteria(records.Spelled, records.Record):
    """Complete task-aware evaluation and release declaration.

    Version 2 stores single-word keys (`primary_metric` as `metric`,
    `small_groups` as `small`, and the renamed keys of each part); the
    fields take the stored names. A version-1 policy loads through
    `migrations`.

    Attributes:
        migrations: Version steps of the stored policy and its parts.
    """

    migrations: ClassVar[tuple[records.Migration, ...]] = (
        records.Nested(
            renames={"primary_metric": "metric", "small_groups": "small"},
            parts={
                "uncertainty": parts.Uncertainty.former,
                "calibration": parts.Calibration.former,
                "fairness": parts.Fairness.former,
                "small": parts.Subgroups.former,
                "explanations": parts.Explanations.former,
                "release": records.Nested(
                    renames=dict(parts.Gates.former.renames),
                    parts={
                        "diagnostics": parts.Requirement.former,
                        "fairness": parts.Equity.former,
                    },
                ),
            },
        ),
    )

    task: tasks.Task
    metric: str
    metrics: tuple[parts.Declaration, ...]
    uncertainty: parts.Uncertainty
    calibration: parts.Calibration
    fairness: parts.Fairness
    small: parts.Subgroups
    explanations: parts.Explanations
    release: parts.Gates

    @pydantic.model_validator(mode="after")
    def check(self) -> Self:
        """Validates task support and all cross-field policy references.

        Returns:
            The policy, unchanged.

        Raises:
            UnsupportedError: If a metric, uncertainty,
                calibration, fairness, explanation or diagnostic choice is not
                supported for the task.
            InputError: If the primary metric is blank, not among the metrics
                or not required, metrics are missing or repeated, a built-in
                metric has the wrong direction, or a release gate is
                inconsistent with the declarations.
        """
        parts.Canonical("policy.primary_metric").exact(self.metric)
        if not self.metrics:
            logger.debug("evaluation policy requires metrics")
            raise errors.InputError("evaluation policy requires metrics")
        names = [metric.name for metric in self.metrics]
        if len(names) != len(set(names)):
            logger.debug("evaluation metrics must be unique")
            raise errors.InputError("evaluation metrics must be unique")
        if self.metric not in names:
            logger.debug("primary_metric must be one of metrics")
            raise errors.InputError("primary_metric must be one of metrics")
        primary = next(
            metric for metric in self.metrics if metric.name == self.metric
        )
        if not primary.required:
            logger.debug("primary_metric must be required")
            raise errors.InputError("primary_metric must be required")
        supported = support.SUPPORTED_METRICS[self.task]
        for metric in self.metrics:
            if metric.custom:
                continue
            if metric.name not in supported:
                logger.debug(
                    "metric '%s' is unsupported for task '%s'",
                    metric.name,
                    self.task.value,
                )
                raise support.UnsupportedError(
                    f"metric '{metric.name}' is unsupported for task "
                    f"'{self.task.value}'"
                )
            expected = support.METRIC_DIRECTIONS[metric.name]
            if expected is not metric.direction:
                logger.debug(
                    "metric '%s' has direction %s, not %s",
                    metric.name,
                    expected.value,
                    metric.direction.value,
                )
                raise errors.InputError(
                    f"metric '{metric.name}' has direction "
                    f"{expected.value}, not {metric.direction.value}"
                )
        self.enforce()
        self.scope()
        self.audit()
        return self

    def enforce(self) -> None:
        """Rejects uncertainty, calibration and explanation choices.

        Raises:
            UnsupportedError: If the uncertainty method, the calibration
                method or the explanation level is not supported for the
                task.
        """
        for kind, choice, supported in (
            (
                "uncertainty method",
                self.uncertainty.method,
                support.SUPPORTED_UNCERTAINTY,
            ),
            (
                "calibration method",
                self.calibration.method,
                support.SUPPORTED_CALIBRATION,
            ),
            (
                "explanation level",
                self.explanations.availability,
                support.SUPPORTED_EXPLANATIONS,
            ),
        ):
            if choice not in supported[self.task]:
                logger.debug(
                    "%s '%s' is unsupported for task '%s'",
                    kind,
                    choice.value,
                    self.task.value,
                )
                raise support.UnsupportedError(
                    f"{kind} '{choice.value}' is unsupported for task "
                    f"'{self.task.value}'"
                )

    def scope(self) -> None:
        """Rejects fairness methods and metrics outside the task boundary.

        Raises:
            UnsupportedError: If the method or a metric is not
                supported.
        """
        method = self.fairness.method
        if method not in support.SUPPORTED_FAIRNESS[self.task]:
            logger.debug(
                "fairness method '%s' is unsupported for task '%s'",
                method.value,
                self.task.value,
            )
            raise support.UnsupportedError(
                f"fairness method '{method.value}' is unsupported for task "
                f"'{self.task.value}'"
            )
        allowed = support.FAIRNESS_METRICS.get(self.task, frozenset())
        for metric in self.fairness.metrics:
            if metric not in allowed:
                logger.debug(
                    "fairness metric '%s' is unsupported for task '%s'",
                    metric,
                    self.task.value,
                )
                raise support.UnsupportedError(
                    f"fairness metric '{metric}' is unsupported for task "
                    f"'{self.task.value}'"
                )

    def gatekeep(self) -> None:
        """Validates release metric gates against the declared metrics.

        Raises:
            UnsupportedError: If a gate names an undeclared
                metric that the task does not support.
            InputError: If a gate names an undeclared supported metric or has
                a direction that differs from the declaration.
        """
        declared = {metric.name: metric for metric in self.metrics}
        for gate in self.release.metrics:
            declaration = declared.get(gate.metric)
            if declaration is None:
                if gate.metric not in support.SUPPORTED_METRICS[self.task]:
                    logger.debug(
                        "metric '%s' is unsupported for task '%s'",
                        gate.metric,
                        self.task.value,
                    )
                    raise support.UnsupportedError(
                        f"metric '{gate.metric}' is unsupported for task "
                        f"'{self.task.value}'"
                    )
                logger.debug(
                    "release metric gate '%s' is undeclared", gate.metric
                )
                raise errors.InputError(
                    f"release metric gate '{gate.metric}' is undeclared"
                )
            if declaration.direction is not gate.direction:
                logger.debug(
                    "release metric gate '%s' has a mismatched direction",
                    gate.metric,
                )
                raise errors.InputError(
                    f"release metric gate '{gate.metric}' has a mismatched "
                    "direction"
                )

    def audit(self) -> None:
        """Validates release gates against declared metrics and diagnostics.

        Raises:
            UnsupportedError: If a metric gate names an
                undeclared metric that the task does not support, or a
                diagnostic gate names a diagnostic the task does not support.
            InputError: If a metric gate names an undeclared supported metric
                or has a direction that differs from the declaration, a
                fairness gate names a metric absent from the fairness
                declaration, or fairness gates exist without a fairness
                method or a fairness method has no gates.
        """
        self.gatekeep()
        for gate in self.release.fairness:
            if gate.metric not in self.fairness.metrics:
                logger.debug(
                    "release fairness gate '%s' is undeclared",
                    gate.metric,
                )
                raise errors.InputError(
                    f"release fairness gate '{gate.metric}' is undeclared"
                )
        diagnostics = support.SUPPORTED_DIAGNOSTICS[self.task]
        for gate in self.release.diagnostics:
            if gate.name not in diagnostics:
                logger.debug(
                    "diagnostic '%s' is unsupported for task '%s'",
                    gate.name,
                    self.task.value,
                )
                raise support.UnsupportedError(
                    f"diagnostic '{gate.name}' is unsupported for "
                    f"task '{self.task.value}'"
                )
        declared = self.fairness.method is not support.Technique.NONE
        if not declared and self.release.fairness:
            logger.debug("fairness release gates need a fairness declaration")
            raise errors.InputError(
                "fairness release gates need a fairness declaration"
            )
        if declared and not self.release.fairness:
            logger.debug("fairness declaration needs release fairness gates")
            raise errors.InputError(
                "fairness declaration needs release fairness gates"
            )

    def canonize(self) -> str:
        """Returns stable JSON suitable for hashing and evidence storage.

        The JSON is the policy at version 1 (`records.Record.anchor`), so a
        digest of it does not change when a stored key is renamed.

        Returns:
            The version-1 policy as sorted, compact JSON.
        """
        return json.dumps(
            self.anchor(),
            allow_nan=False,
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        )


class Registry:
    """Explicit registry that fails closed for undeclared task policies."""

    def __init__(self, policies: Iterable[Criteria] = ()) -> None:
        """Creates a registry from complete policy declarations.

        Args:
            policies: The policies to register.
        """
        self.records: dict[tasks.Task, Criteria] = {}
        for policy in policies:
            self.register(policy)

    def register(self, policy: Criteria) -> None:
        """Registers a policy without silently replacing another policy.

        The policy is stored under its task.

        Args:
            policy: The policy to register.

        Raises:
            ConfigError: If the task already has a policy.
        """
        if policy.task in self.records:
            logger.debug(
                "evaluation policy already registered for task '%s'",
                policy.task.value,
            )
            raise errors.ConfigError(
                f"evaluation policy already registered for task "
                f"'{policy.task.value}'"
            )
        self.records[policy.task] = policy
        logger.debug(
            "registered the evaluation policy of %s", policy.task.value
        )

    def require(self, task: tasks.Task) -> Criteria:
        """Returns a task policy or rejects an undeclared task explicitly.

        Args:
            task: The task.

        Returns:
            The task's policy.

        Raises:
            TypeError: If `task` is not a `Task`.
            UndeclaredError: If no policy is declared for the
                task.
        """
        if not isinstance(task, tasks.Task):
            logger.debug("task must be Task")
            raise errors.KindError("task must be Task")
        policy = self.records.get(task)
        if policy is None:
            logger.debug(
                "no evaluation policy declared for task '%s'", task.value
            )
            raise support.UndeclaredError(
                f"no evaluation policy declared for task '{task.value}'"
            )
        return policy

    def tabulate(self) -> tuple[Criteria, ...]:
        """Returns policies in deterministic task order.

        Returns:
            The registered policies, sorted by task value.
        """
        return tuple(
            self.records[task]
            for task in sorted(self.records, key=lambda item: item.value)
        )

    def encode(self) -> dict[str, Any]:
        """Returns a deterministic JSON-compatible registry record.

        Returns:
            The schema version and the policies in task order.
        """
        return {
            "schema_version": Criteria.latest(),
            "policies": [
                policy.model_dump(mode="json") for policy in self.tabulate()
            ],
        }

    def canonize(self) -> str:
        """Returns stable JSON for the complete policy registry.

        Returns:
            The encoded registry as sorted, compact JSON.
        """
        return json.dumps(
            self.encode(),
            allow_nan=False,
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        )
