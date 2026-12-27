"""Explicit release budgets for the resource cost of lifecycle operations."""

from collections.abc import Mapping
import dataclasses
import logging
import math
from typing import Any
from typing import ClassVar

from scmle.contracts import errors
from scmle.contracts import performance
from scmle.contracts import records

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True)
class Budget:
    """Explicit time and optional memory ceilings for lifecycle operations.

    Version 2 of the stored budget writes `seconds` and `memory` (in
    gigabytes); the fields keep their names.

    Attributes:
        migrations: Version steps of the stored budget.
    """

    migrations: ClassVar[tuple[records.Migration, ...]] = (
        records.Migration(
            renames={
                "max_seconds": "seconds",
                "max_peak_memory_gb": "memory",
            }
        ),
    )

    seconds: Mapping[performance.Operation, float]
    memory: float | None = None

    def __post_init__(self) -> None:
        """Validates positive ceilings and normalizes operation names.

        Raises:
            ValueError: If an operation name is unknown, a time limit or the
                memory limit is not positive and finite, or there are no time
                limits.
        """
        normalized: dict[performance.Operation, float] = {}
        for operation, limit in self.seconds.items():
            named: Any = operation  # keys may be raw values at runtime
            resolved = (
                named
                if isinstance(named, performance.Operation)
                else performance.Operation(named)
            )
            if not math.isfinite(limit) or limit <= 0:
                logger.debug(
                    "performance limit must be positive: %s", resolved.value
                )
                raise errors.InputError(
                    f"performance limit must be positive: {resolved.value}"
                )
            normalized[resolved] = float(limit)
        if not normalized:
            logger.debug("max_seconds must not be empty")
            raise errors.InputError("max_seconds must not be empty")
        if self.memory is not None and (
            not math.isfinite(self.memory) or self.memory <= 0
        ):
            logger.debug("max_peak_memory_gb must be positive when present")
            raise errors.InputError(
                "max_peak_memory_gb must be positive when present"
            )
        object.__setattr__(self, "seconds", normalized)

    def evaluate(
        self, observations: tuple[performance.Observation, ...]
    ) -> "Verdict":
        """Evaluates observations without treating missing data as pass.

        Args:
            observations: The observations, at most one for each operation.

        Returns:
            The result: whether no violation was found, the observations as
            given, and the violations. Only operations with a time limit are
            checked (extra observations are ignored). Each is checked for a
            missing observation, an exceeded time limit and, when
            `memory` is set, an exceeded or missing peak memory.

        Raises:
            ValueError: If an operation is observed more than once.
        """
        by_operation: dict[performance.Operation, performance.Observation] = {}
        violations: list[str] = []
        for observation in observations:
            if observation.operation in by_operation:
                logger.debug(
                    "performance observations must be unique per operation"
                )
                raise errors.InputError(
                    "performance observations must be unique per operation"
                )
            by_operation[observation.operation] = observation
        for operation, limit in sorted(
            self.seconds.items(), key=lambda item: item[0].value
        ):
            measurement = by_operation.get(operation)
            if measurement is None:
                violations.append(
                    f"missing performance observation: {operation.value}"
                )
                continue
            if measurement.elapsed > limit:
                violations.append(
                    f"{operation.value} took "
                    f"{measurement.elapsed:.6g}s "
                    f"> {limit:.6g}s budget"
                )
            memory = measurement.memory
            if self.memory is not None and memory is None:
                violations.append(
                    f"missing peak memory observation: {operation.value}"
                )
            elif (
                self.memory is not None
                and memory is not None
                and memory > self.memory
            ):
                violations.append(
                    f"{operation.value} used "
                    f"{memory:.6g} GB "
                    f"> {self.memory:.6g} GB budget"
                )
        return Verdict(
            passed=not violations,
            observations=observations,
            violations=tuple(violations),
        )

    def encode(self) -> dict[str, Any]:
        """Returns JSON-native budget policy."""
        return {
            "seconds": {
                operation.value: limit
                for operation, limit in sorted(
                    self.seconds.items(), key=lambda item: item[0].value
                )
            },
            "memory": self.memory,
        }


@dataclasses.dataclass(frozen=True, slots=True)
class Verdict:
    """Budget decision with the observations that justify it."""

    passed: bool
    observations: tuple[performance.Observation, ...]
    violations: tuple[str, ...]

    def encode(self) -> dict[str, Any]:
        """Returns JSON-native performance decision evidence."""
        return {
            "passed": self.passed,
            "observations": [
                observation.encode() for observation in self.observations
            ],
            "violations": list(self.violations),
        }


__all__ = [
    "Budget",
    "Verdict",
]
