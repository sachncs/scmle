"""One release finding, its kinds and the counts over a set of findings."""

from collections.abc import Iterable
from collections.abc import Mapping
import dataclasses
import enum
import logging
import math
from numbers import Real
from typing import Any
from typing import ClassVar

from scmle.contracts import errors

logger = logging.getLogger(__name__)


class Kind(enum.StrEnum):
    """Category of one release finding."""

    DIAGNOSTIC = "diagnostic"
    EVIDENCE = "evidence"
    EXPLANATION = "explanation"
    FAIRNESS = "fairness"
    GATE = "gate"
    INPUT = "input"
    METRIC = "metric"
    RELIABILITY = "reliability"
    SECURITY = "security"


class Readiness(enum.StrEnum):
    """Machine-readable release readiness status."""

    READY = "ready"
    BLOCKED = "blocked"


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Finding:
    """One immutable pass or fail finding from release evaluation.

    Attributes:
        kind: Gate or input category that produced the finding.
        name: Stable metric, diagnostic, fairness metric, or evidence name.
        passed: Whether the supplied result satisfied this finding.
        blocking: Whether a failed finding blocks release. A passed finding
            may still have ``blocking=True`` because the declared gate is a
            blocking gate.
        reason: Human-readable, deterministic explanation of the outcome.
        observed: Value observed from the supplied report, when applicable.
        expected: Threshold or expected state, when applicable.
        evidence: Evidence-index references required for this finding.
        interval: The observed interval (lower, upper) a default release
            gate held to its variables, when applicable.
    """

    kind: Kind
    name: str
    passed: bool
    blocking: bool
    reason: str
    observed: float | str | None = None
    expected: float | str | None = None
    evidence: tuple[str, ...] = ()
    interval: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        """Validates the immutable finding shape.

        Numeric `observed` and `expected` values are converted to floats.

        Raises:
            TypeError: If `kind` is not a `Kind`, `passed` or
                `blocking` is not a bool, `evidence` is not a tuple,
                `observed` or `expected` is a bool, or is neither a number,
                text nor None.
            ValueError: If `name` or `reason` is not a string or is blank,
                an evidence item is not a string, is blank or is repeated,
                a numeric `observed` or `expected` is not finite, or
                `interval` is not two finite numbers in order.
        """
        if not isinstance(self.kind, Kind):
            raise errors.KindError("kind must be Kind")
        name: object = self.name  # may be a non-string at runtime
        if not isinstance(name, str) or not name.strip():
            raise errors.InputError("name must not be empty")
        if not isinstance(self.passed, bool):
            raise errors.KindError("passed must be bool")
        if not isinstance(self.blocking, bool):
            raise errors.KindError("blocking must be bool")
        reason: object = self.reason  # may be a non-string at runtime
        if not isinstance(reason, str) or not reason.strip():
            raise errors.InputError("reason must not be empty")
        if not isinstance(self.evidence, tuple):
            raise errors.KindError("evidence must be a tuple of strings")
        entries: Iterable[object] = self.evidence  # may hold non-strings
        if any(
            not isinstance(item, str) or not item.strip() for item in entries
        ):
            raise errors.InputError("evidence must contain non-empty strings")
        if len(self.evidence) != len(set(self.evidence)):
            raise errors.InputError("evidence must not contain duplicates")
        for field in ("observed", "expected"):
            object.__setattr__(
                self, field, self.quantify(field, getattr(self, field))
            )
        object.__setattr__(self, "interval", self.bound(self.interval))

    @classmethod
    def unreadable(cls, name: str, reason: str) -> "Finding":
        """Builds the blocking finding for an input the evaluator cannot read.

        Args:
            name: The input's name.
            reason: Why the input is unsupported.

        Returns:
            A failed, blocking input finding.
        """
        return cls(
            kind=Kind.INPUT,
            name=name,
            passed=False,
            blocking=True,
            reason=reason,
        )

    @staticmethod
    def parse(value: Any) -> float | None:
        """Reads a finite real number.

        Args:
            value: Any value.

        Returns:
            `value` as a float when it is a real number that is neither a
            bool nor infinite nor NaN, otherwise None.
        """
        if isinstance(value, bool) or not isinstance(value, Real):
            return None
        numeric = float(value)
        return numeric if math.isfinite(numeric) else None

    @staticmethod
    def quantify(field: str, value: Any) -> float | str | None:
        """Validates an observed or expected value of a finding.

        Args:
            field: Name of the field, used in error messages.
            value: The candidate value.

        Returns:
            A real number as a float, text or None unchanged.

        Raises:
            TypeError: If `value` is a bool, or is neither a number, text
                nor None.
            ValueError: If `value` is a number that is not finite.
        """
        if isinstance(value, bool):
            logger.debug("refused finding %s: a bool", field)
            raise errors.KindError(f"{field} must not be bool")
        if isinstance(value, Real):
            numeric = float(value)
            if not math.isfinite(numeric):
                logger.debug("refused finding %s: not finite", field)
                raise errors.InputError(f"{field} must be finite")
            return numeric
        if value is not None and not isinstance(value, str):
            logger.debug("refused finding %s: unsupported type", field)
            raise errors.KindError(f"{field} must be numeric, text, or None")
        return value

    @staticmethod
    def bound(interval: Any) -> tuple[float, float] | None:
        """Validates an observed interval.

        Args:
            interval: The candidate (lower, upper) pair, or None.

        Returns:
            The pair as floats, or None unchanged.

        Raises:
            ValueError: If it is not two finite numbers with the lower one
                not above the upper one.
        """
        if interval is None:
            return None
        values = tuple(interval) if isinstance(interval, tuple | list) else ()
        match [Finding.parse(value) for value in values]:
            case [float() as low, float() as high] if low <= high:
                return (low, high)
            case _:
                pass
        logger.debug("refused finding interval: not two ordered numbers")
        raise errors.InputError(
            "interval must be two finite numbers, the lower one first"
        )

    def encode(self) -> dict[str, Any]:
        """Returns a deterministic JSON-compatible finding.

        Returns:
            A mapping of the finding's fields. `observed`, `expected` and
            `interval` appear only when they are not None.
        """
        record: dict[str, Any] = {
            "kind": self.kind.value,
            "name": self.name,
            "passed": self.passed,
            "blocking": self.blocking,
            "reason": self.reason,
            "evidence": list(self.evidence),
        }
        if self.observed is not None:
            record["observed"] = self.observed
        if self.expected is not None:
            record["expected"] = self.expected
        if self.interval is not None:
            record["interval"] = list(self.interval)
        return record


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Tally:
    """Validated aggregate counts for a set of release findings.

    Attributes:
        total: Number of findings.
        passed: Number of passed findings.
        failed: Number of failed findings.
        blocking: Number of findings that are blocking gates.
        failures: Number of failed blocking findings.
        current: The one schema version the kind reads and writes.
    """

    current: ClassVar[int] = 2

    total: int
    passed: int
    failed: int
    blocking: int
    failures: int

    def __post_init__(self) -> None:
        """Validates count relationships before exposing the aggregate.

        Raises:
            TypeError: If a count is not an integer (bools are rejected).
            ValueError: If a count is negative, `total` differs from
                `passed` plus `failed`, `blocking` exceeds `total`, or
                `failures` exceeds `failed` or `blocking`.
        """
        values = {
            "total": self.total,
            "passed": self.passed,
            "failed": self.failed,
            "blocking": self.blocking,
            "blocking_failures": self.failures,
        }
        self.check(values)
        if self.total != self.passed + self.failed:
            raise errors.InputError("total must equal passed plus failed")
        if self.blocking > self.total:
            raise errors.InputError("blocking must not exceed total")
        if self.failures > self.failed:
            raise errors.InputError("blocking_failures must not exceed failed")
        if self.failures > self.blocking:
            raise errors.InputError(
                "blocking_failures must not exceed blocking"
            )

    def encode(self) -> dict[str, int]:
        """Returns deterministic JSON-compatible aggregate counts.

        Returns:
            A mapping from each count's name to its value, in the current
            layout.
        """
        return {
            "total": self.total,
            "passed": self.passed,
            "failed": self.failed,
            "blocking": self.blocking,
            "blockers": self.failures,
        }

    @staticmethod
    def check(values: Mapping[str, Any]) -> None:
        """Checks that every named count is a non-negative integer.

        Args:
            values: The counts, keyed by field name.

        Raises:
            TypeError: If a count is a bool or not an integer.
            ValueError: If a count is negative.
        """
        for name, value in values.items():
            if isinstance(value, bool) or not isinstance(value, int):
                logger.debug("refused count %s: not an integer", name)
                raise errors.KindError(f"{name} must be a non-negative integer")
            if value < 0:
                logger.debug("refused count %s: negative", name)
                raise errors.InputError(
                    f"{name} must be a non-negative integer"
                )
