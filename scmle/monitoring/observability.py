"""Evaluate operational metrics against an explicit observability policy."""

from collections.abc import Sequence
import dataclasses
import datetime
import logging
from typing import Any
from typing import ClassVar

from scmle.contracts import errors
from scmle.contracts import observability
from scmle.contracts import records

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Evaluation:
    """Fail-closed result of evaluating operational metric evidence.

    Attributes:
        passed: True only if nothing is missing, expired, from the future or
            over a threshold.
        observed: Evaluation time as given.
        signals: Required signal kinds with no metric, sorted.
        metrics: Names of metrics older than the retention window,
            sorted.
        future: Names of metrics timestamped after `observed`,
            sorted.
        breaches: Metrics over their alert threshold, each with the
            metric name, observed value, threshold and unit, sorted by name.
        spelling: Field names to the stored keys; `read` gives the field
            names back.
    """

    spelling: ClassVar[records.Spelling] = records.Spelling(
        renames={
            "observed_at": "observed",
            "missing_signals": "missing",
            "expired_metrics": "expired",
            "future_metrics": "future",
            "threshold_breaches": "breaches",
        }
    )

    passed: bool
    observed: str
    signals: tuple[str, ...]
    metrics: tuple[str, ...]
    future: tuple[str, ...]
    breaches: tuple[dict[str, Any], ...]

    def encode(self) -> dict[str, Any]:
        """Returns a deterministic JSON-compatible evaluation.

        Returns:
            A dict of all fields, with tuples as lists.
        """
        return self.spelling.write(
            {
                "passed": self.passed,
                "observed_at": self.observed,
                "missing_signals": list(self.signals),
                "expired_metrics": list(self.metrics),
                "future_metrics": list(self.future),
                "threshold_breaches": [
                    dict(breach) for breach in self.breaches
                ],
            }
        )

    @classmethod
    def evaluate(
        cls,
        metrics: Sequence[observability.Sample],
        policy: observability.Requirements,
        *,
        observed_at: str,
    ) -> "Evaluation":
        """Evaluates metric freshness, required signals and upper-bound alerts.

        Thresholds are intentionally interpreted as upper bounds. A service can
        define a metric such as ``latency_p95_ms`` or ``error_rate`` and make a
        breach release- or incident-visible without inventing a default.

        Args:
            metrics: The metric samples observed.
            policy: Required signals, retention window and alert thresholds.
            observed_at: Evaluation time, an ISO-8601 timestamp with timezone.

        Returns:
            The evaluation. It fails if a required signal has no sample, a
            sample is older than the retention window or later than
            `observed_at`, or a value exceeds its threshold.
        """
        observed_timestamp = cls.parse(observed_at, "observed_at")
        cutoff = observed_timestamp - datetime.timedelta(days=policy.retention)
        observed_signals = {metric.kind for metric in metrics}
        missing = tuple(
            sorted(
                signal.value
                for signal in policy.signals
                if signal not in observed_signals
            )
        )
        expired = []
        future = []
        breaches = []
        for metric in metrics:
            timestamp = cls.parse(metric.timestamp, "metric.timestamp")
            if timestamp < cutoff:
                expired.append(metric.name)
            if timestamp > observed_timestamp:
                future.append(metric.name)
            threshold = policy.thresholds.get(metric.name)
            if threshold is not None and metric.value > threshold:
                breaches.append(
                    {
                        "metric": metric.name,
                        "observed": metric.value,
                        "threshold": threshold,
                        "unit": metric.unit,
                    }
                )
        evaluation = cls(
            passed=not missing and not expired and not future and not breaches,
            observed=observed_at,
            signals=missing,
            metrics=tuple(sorted(expired)),
            future=tuple(sorted(future)),
            breaches=tuple(
                sorted(breaches, key=lambda breach: breach["metric"])
            ),
        )
        logger.info(
            "observability evaluation %s: %d missing, %d expired, %d future, "
            "%d breaches",
            "passed" if evaluation.passed else "failed",
            len(evaluation.signals),
            len(evaluation.metrics),
            len(evaluation.future),
            len(evaluation.breaches),
        )
        return evaluation

    @staticmethod
    def parse(value: str, name: str) -> datetime.datetime:
        """Parses a timezone-aware timestamp for temporal policy checks.

        Args:
            value: An ISO-8601 timestamp; a trailing `Z` means UTC.
            name: Name used in error messages.

        Returns:
            The timestamp as an aware datetime.

        Raises:
            ValueError: If the value is not ISO-8601 or has no timezone.
        """
        try:
            parsed = datetime.datetime.fromisoformat(value)
        except ValueError as error:
            logger.debug("%s is not ISO-8601", name)
            raise errors.InputError(f"{name} must be ISO-8601") from error
        if parsed.tzinfo is None or parsed.utcoffset() is None:
            logger.debug("%s has no timezone", name)
            raise errors.InputError(f"{name} must include timezone information")
        return parsed
