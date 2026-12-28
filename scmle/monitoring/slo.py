"""Service-level objectives for measurable ML operations."""

from collections.abc import Sequence
import dataclasses
import datetime
import enum
import hashlib
import json
import logging
import math
from typing import Any
from typing import ClassVar

from scmle.contracts import errors
from scmle.contracts import observability
from scmle.contracts import records
import scmle.monitoring.observability

logger = logging.getLogger(__name__)


class Status(enum.StrEnum):
    """Outcome of evaluating one SLO window.

    Attributes:
        PASS: The worst in-window value is within the target.
        BREACHED: The worst in-window value exceeds the target.
        INSUFFICIENT_DATA: Fewer in-window samples than required.
        INVALID: Samples from the future make the window unusable.
    """

    PASS = "pass"  # noqa: S105 -- operational status, not a credential  # nosec B105
    BREACHED = "breached"
    INSUFFICIENT_DATA = "insufficient_data"
    INVALID = "invalid"


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Slo:
    """One upper-bound operational objective and its incident ownership.

    Attributes:
        name: Objective name.
        metric: Name of the metric samples to evaluate.
        kind: Kind of signal the samples carry.
        maximum: Largest acceptable value.
        window: Length of the evaluation window, in days.
        samples: Fewest in-window samples for a decision.
        owner: Who answers for the objective.
        runbook: Where the response procedure is described.
        route: Where alerts are sent.
        spelling: Field names to the stored keys; `read` gives the field
            names back.
    """

    spelling: ClassVar[records.Spelling] = records.Spelling(
        renames={
            "metric_name": "metric",
            "window_days": "window",
            "minimum_samples": "samples",
            "alert_route": "route",
        }
    )

    name: str
    metric: str
    kind: observability.Indicator
    maximum: float
    window: int
    samples: int
    owner: str
    runbook: str
    route: str

    def __post_init__(self) -> None:
        """Validates the measurable target and response path.

        Raises:
            ValueError: If a text field is blank, `maximum` is negative or not
                finite, or `window` or `samples` is below 1.
        """
        for attribute in (
            "name",
            "metric",
            "owner",
            "runbook",
            "route",
        ):
            self.require(getattr(self, attribute), attribute)
        kind: Any = self.kind  # may be text from a persisted record
        if not isinstance(kind, observability.Indicator):
            object.__setattr__(self, "kind", observability.Indicator(kind))
        if not math.isfinite(self.maximum) or self.maximum < 0:
            raise errors.InputError("maximum must be finite and non-negative")
        if self.window < 1:
            raise errors.InputError("window_days must be at least 1")
        if self.samples < 1:
            raise errors.InputError("minimum_samples must be at least 1")

    def encode(self) -> dict[str, Any]:
        """Returns deterministic SLO policy metadata.

        Returns:
            A dict of all fields, with the kind as its value.
        """
        return self.spelling.write(
            {
                "name": self.name,
                "metric_name": self.metric,
                "kind": self.kind.value,
                "maximum": self.maximum,
                "window_days": self.window,
                "minimum_samples": self.samples,
                "owner": self.owner,
                "runbook": self.runbook,
                "alert_route": self.route,
            }
        )

    @staticmethod
    def require(value: object, name: str) -> str:
        """Returns a non-empty SLO or incident field.

        Args:
            value: The field value.
            name: Name used in the error message.

        Returns:
            The value with surrounding whitespace removed.

        Raises:
            ValueError: If the value is not a string or is blank.
        """
        if not isinstance(value, str) or not value.strip():
            logger.debug("SLO field %s is empty", name)
            raise errors.InputError(f"{name} must not be empty")
        return value.strip()

    def identify(self, observed: str) -> str:
        """Returns an idempotent incident identity for one evaluation window.

        Args:
            observed: Evaluation time as given to the SLO monitor.

        Returns:
            The hex SHA-256 of the target name, evaluation time and alert route.
        """
        payload = json.dumps(
            {
                "target": self.name,
                "observed_at": observed,
                "route": self.route,
            },
            separators=(",", ":"),
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def partition(
        self,
        samples: Sequence[observability.Sample],
        observed: datetime.datetime,
    ) -> tuple[tuple[observability.Sample, ...], ...]:
        """Sorts this target's samples by where they fall against its window.

        Args:
            samples: Metric samples of any name and kind.
            observed: The evaluation time.

        Returns:
            The samples with the target's metric name and kind; those of them
            later than `observed`; and those inside the window ending at it.
        """
        start = observed - datetime.timedelta(days=self.window)
        matching = tuple(
            sample
            for sample in samples
            if sample.name == self.metric and sample.kind is self.kind
        )
        future = tuple(
            sample
            for sample in matching
            if scmle.monitoring.observability.Evaluation.parse(
                sample.timestamp, "metric.timestamp"
            )
            > observed
        )
        windowed = tuple(
            sample
            for sample in matching
            if start
            <= scmle.monitoring.observability.Evaluation.parse(
                sample.timestamp, "metric.timestamp"
            )
            <= observed
        )
        return matching, future, windowed


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Assessment:
    """Auditable result of one SLO evaluation window.

    Attributes:
        target: The objective evaluated.
        observed: Evaluation time as given.
        status: The outcome.
        samples: Samples matching the target's metric and kind.
        windowed: Matching samples inside the window.
        maximum: Largest in-window value, or None without a decision.
        remaining: Share of the allowed maximum not yet used, in
            [0, 1], or None without a decision.
        reason: One sentence explaining the status.
        spelling: Field names to the stored keys; `read` gives the field
            names back.
    """

    spelling: ClassVar[records.Spelling] = records.Spelling(
        renames={
            "observed_at": "observed",
            "sample_count": "samples",
            "in_window_count": "windowed",
            "observed_maximum": "maximum",
            "error_budget_remaining": "remaining",
            "incident_required": "escalate",
        }
    )

    target: Slo
    observed: str
    status: Status
    samples: int
    windowed: int
    maximum: float | None
    remaining: float | None
    reason: str

    def __post_init__(self) -> None:
        """Validates the result and its measurable bounds.

        Raises:
            TypeError: If `target` is not an `Slo`.
            ValueError: If a count is negative, the in-window count exceeds the
                sample count, the observed maximum is negative or not finite,
                the error budget is outside [0, 1], or the reason is blank.
        """
        if not isinstance(self.target, Slo):
            raise errors.KindError("target must be Slo")
        scmle.monitoring.observability.Evaluation.parse(
            self.observed, "observed_at"
        )
        status: Any = self.status  # may be text from a persisted record
        if not isinstance(status, Status):
            object.__setattr__(self, "status", Status(status))
        if self.samples < 0 or self.windowed < 0:
            raise errors.InputError("sample counts must not be negative")
        if self.windowed > self.samples:
            raise errors.InputError(
                "in_window_count cannot exceed sample_count"
            )
        if self.maximum is not None and (
            not math.isfinite(self.maximum) or self.maximum < 0
        ):
            raise errors.InputError(
                "observed_maximum must be finite and non-negative"
            )
        if self.remaining is not None and not 0 <= self.remaining <= 1:
            raise errors.InputError(
                "error_budget_remaining must be between 0 and 1"
            )
        Slo.require(self.reason, "reason")

    @property
    def required(self) -> bool:
        """Whether the operator must follow the target's incident path."""
        return self.status in {
            Status.BREACHED,
            Status.INSUFFICIENT_DATA,
            Status.INVALID,
        }

    def encode(self) -> dict[str, Any]:
        """Returns an operator-facing evaluation record.

        Returns:
            A dict with the target, status, counts, observed maximum, error
            budget, whether an incident is required, and the owner, runbook,
            alert route and reason.
        """
        return self.spelling.write(
            {
                "target": self.target.encode(),
                "observed_at": self.observed,
                "status": self.status.value,
                "sample_count": self.samples,
                "in_window_count": self.windowed,
                "observed_maximum": self.maximum,
                "error_budget_remaining": self.remaining,
                "incident_required": self.required,
                "owner": self.target.owner,
                "runbook": self.target.runbook,
                "alert_route": self.target.route,
                "reason": self.reason,
            }
        )

    @classmethod
    def evaluate(
        cls,
        target: Slo,
        samples: Sequence[observability.Sample],
        *,
        observed_at: str,
    ) -> "Assessment":
        """Evaluates one target over its declared time window.

        The maximum observed value is used deliberately: a single breach is not
        averaged away. Missing samples are an explicit operational state, not a
        passing result.

        Args:
            target: The objective.
            samples: Metric samples; only those with the target's metric name
                and kind count.
            observed_at: Evaluation time, an ISO-8601 timestamp with timezone.

        Returns:
            The evaluation: `invalid` if any matching sample is later than
            `observed_at`, `insufficient_data` if fewer than `minimum_samples`
            fall in the window, otherwise `pass` or `breached` by comparing the
            window maximum with the target.

        Raises:
            TypeError: If `target` is not an `Slo`.
        """
        if not isinstance(target, Slo):
            logger.debug("SLO evaluation refused: target is not an Slo")
            raise errors.KindError("target must be Slo")
        matching, future, windowed = target.partition(
            samples,
            scmle.monitoring.observability.Evaluation.parse(
                observed_at, "observed_at"
            ),
        )
        peak: float | None = None
        remaining: float | None = None
        if future:
            status = Status.INVALID
            reason = "future metric samples cannot support an SLO decision"
        elif len(windowed) < target.samples:
            status = Status.INSUFFICIENT_DATA
            reason = (
                f"{len(windowed)} in-window samples; {target.samples} required"
            )
        else:
            peak = max(sample.value for sample in windowed)
            remaining = max(0.0, 1.0 - peak / max(target.maximum, 1e-12))
            status = Status.PASS if peak <= target.maximum else Status.BREACHED
            reason = (
                f"maximum {peak:g} is within {target.maximum:g}"
                if status is Status.PASS
                else f"maximum {peak:g} exceeds {target.maximum:g}"
            )
        logger.info("SLO %s %s", target.name, status.value)
        return cls(
            target=target,
            observed=observed_at,
            status=status,
            samples=len(matching),
            windowed=len(windowed),
            maximum=peak,
            remaining=remaining,
            reason=reason,
        )


__all__ = [
    "Assessment",
    "Slo",
    "Status",
]
