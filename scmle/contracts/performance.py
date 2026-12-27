"""Measured performance evidence and explicit release budgets."""

from collections.abc import Mapping
import dataclasses
import enum
import logging
import math
import statistics
from typing import Any
from typing import ClassVar
from typing import Self

from scmle.contracts import errors
from scmle.contracts import qualification
from scmle.contracts import records

logger = logging.getLogger(__name__)

MIN_REFERENCE_RUNS = 2


class Operation(enum.StrEnum):
    """Lifecycle operation whose resource cost can be released."""

    INGEST = "ingest"
    FIT = "fit"
    PACKAGE = "package"
    LOAD = "load"
    INFERENCE = "inference"


@dataclasses.dataclass(frozen=True, slots=True)
class Observation:
    """One measured operation with the machine context for its result.

    Attributes:
        operation: The lifecycle operation measured.
        elapsed: Wall-clock time of the operation, in seconds.
        memory: Peak resident memory during the operation, in gigabytes, or
            None when it was not measured.
        samples: Number of samples the operation processed.
        machine: Machine the measurement ran on.
        observed: Time of the measurement, as an offset-aware ISO-8601
            timestamp.
        software: Software environment of the measurement.
        migrations: Version steps of the stored observation, which is
            versioned by the run that holds it.
    """

    migrations: ClassVar[tuple[records.Migration, ...]] = (
        records.Migration(
            renames={
                "elapsed_seconds": "elapsed",
                "peak_memory_gb": "memory",
                "sample_count": "samples",
                "observed_at": "observed",
            }
        ),
    )

    operation: Operation
    elapsed: float
    memory: float | None
    samples: int
    machine: str
    observed: str
    software: str

    def __post_init__(self) -> None:
        """Rejects measurements that cannot support a budget decision.

        Raises:
            ValueError: If the operation is not a known operation, the elapsed
                time or peak memory is not finite and non-negative, the sample
                count is negative (or a bool), the machine or software is
                blank, or the timestamp is malformed or not offset-aware.
        """
        operation: Any = self.operation  # may be a raw value at runtime
        if not isinstance(operation, Operation):
            object.__setattr__(self, "operation", Operation(operation))
        if not math.isfinite(self.elapsed) or self.elapsed < 0:
            logger.debug("elapsed must be finite and non-negative")
            raise errors.InputError("elapsed must be finite and non-negative")
        if self.memory is not None and (
            not math.isfinite(self.memory) or self.memory < 0
        ):
            logger.debug("memory must be finite and non-negative when present")
            raise errors.InputError(
                "memory must be finite and non-negative when present"
            )
        if isinstance(self.samples, bool) or self.samples < 0:
            logger.debug("samples must be non-negative")
            raise errors.InputError("samples must be non-negative")
        machine: object = self.machine  # may be a non-string at runtime
        if not isinstance(machine, str) or not machine.strip():
            logger.debug("machine must not be empty")
            raise errors.InputError("machine must not be empty")
        software: object = self.software  # may be a non-string at runtime
        if not isinstance(software, str) or not software.strip():
            logger.debug("software must not be empty")
            raise errors.InputError("software must not be empty")
        qualification.Field("observed").moment(self.observed)

    def encode(self) -> dict[str, Any]:
        """Returns JSON-native performance evidence."""
        return {
            "operation": self.operation.value,
            "elapsed": self.elapsed,
            "memory": self.memory,
            "samples": self.samples,
            "machine": self.machine,
            "observed": self.observed,
            "software": self.software,
        }

    @classmethod
    def decode(cls, record: Mapping[str, Any]) -> Self:
        """Rebuilds an observation from JSON-native evidence.

        Args:
            record: A mapping as produced by `encode`.

        Returns:
            The observation.
        """
        return cls(
            operation=Operation(record["operation"]),
            elapsed=float(record["elapsed"]),
            memory=(
                float(record["memory"])
                if record.get("memory") is not None
                else None
            ),
            samples=int(record["samples"]),
            machine=str(record["machine"]),
            observed=str(record["observed"]),
            software=str(record["software"]),
        )


@dataclasses.dataclass(frozen=True, slots=True)
class Run:
    """One complete performance measurement run.

    Attributes:
        identifier: The run's own id.
        observations: One observation per measured operation.
        migrations: Version steps of the stored run and its observations.
    """

    migrations: ClassVar[tuple[records.Migration, ...]] = (
        records.Nested(
            renames={"run_id": "identifier"},
            parts={"observations": Observation.migrations[0]},
        ),
    )

    identifier: str
    observations: tuple[Observation, ...]

    def __post_init__(self) -> None:
        """Rejects empty or ambiguous run evidence.

        Raises:
            ValueError: If the run id is blank, there are no observations, an
                operation repeats, or the observations come from more than one
                environment.
        """
        identifier: object = self.identifier  # may be a non-string at runtime
        if not isinstance(identifier, str) or not identifier.strip():
            logger.debug("identifier must not be empty")
            raise errors.InputError("identifier must not be empty")
        normalized = tuple(self.observations)
        operations = [observation.operation for observation in normalized]
        if not normalized:
            logger.debug("performance run must contain observations")
            raise errors.InputError("performance run must contain observations")
        if len(set(operations)) != len(operations):
            logger.debug(
                "performance run observations must be unique per operation"
            )
            raise errors.InputError(
                "performance run observations must be unique per operation"
            )
        environments = {
            (observation.machine, observation.software)
            for observation in normalized
        }
        if len(environments) != 1:
            logger.debug(
                "performance run observations must share one environment"
            )
            raise errors.InputError(
                "performance run observations must share one environment"
            )
        object.__setattr__(self, "observations", normalized)

    def observation(self, operation: Operation) -> Observation | None:
        """Returns the observation for an operation, when present.

        Args:
            operation: The operation to look up.

        Returns:
            The observation, or None if the run has none for that operation.
        """
        return next(
            (
                observation
                for observation in self.observations
                if observation.operation is operation
            ),
            None,
        )

    def encode(self) -> dict[str, Any]:
        """Returns JSON-native run evidence."""
        return {
            "schema_version": records.ORIGIN + len(self.migrations),
            "identifier": self.identifier,
            "observations": [
                observation.encode() for observation in self.observations
            ],
        }

    @classmethod
    def decode(cls, record: Mapping[str, Any]) -> Self:
        """Rebuilds a measured run from JSON-native evidence.

        A run stored at an older schema version is migrated first.

        Args:
            record: A mapping as produced by `encode`, at any supported
                schema version.

        Returns:
            The run.
        """
        record = records.History(cls.migrations, cls.__name__).load(record)
        return cls(
            identifier=str(record["identifier"]),
            observations=tuple(
                Observation.decode(observation)
                for observation in record["observations"]
            ),
        )


@dataclasses.dataclass(frozen=True, slots=True)
class Comparison:
    """Decision and measurements from a baseline comparison.

    Version 2 of the stored comparison writes `baselines` (the number of
    reference runs), `run` and `regressions`; the fields keep their names.

    Attributes:
        migrations: Version steps of the stored comparison.
    """

    migrations: ClassVar[tuple[records.Migration, ...]] = (
        records.Migration(
            renames={
                "baseline_run_count": "baselines",
                "current_run_id": "run",
                "relative_regressions": "regressions",
            }
        ),
    )

    passed: bool
    baselines: int
    run: str
    regressions: dict[str, dict[str, float | None]]
    violations: tuple[str, ...]

    def encode(self) -> dict[str, Any]:
        """Returns JSON-native comparison evidence."""
        return {
            "passed": self.passed,
            "baselines": self.baselines,
            "run": self.run,
            "regressions": self.regressions,
            "violations": list(self.violations),
        }


@dataclasses.dataclass(frozen=True, slots=True)
class Drift:
    """Relative regressions of a run from the median of reference runs.

    Attributes:
        runs: The validated reference runs (`Baseline.runs`).
        regression: Allowed relative regression in time and peak memory.
    """

    runs: tuple[Run, ...]
    regression: float

    def regress(
        self, operation: Operation, current: Run
    ) -> tuple[dict[str, float | None], list[str]]:
        """Compares one operation of a run with the baseline median.

        Args:
            operation: The operation to compare.
            current: The run to judge.

        Returns:
            The relative regressions, with ``elapsed_seconds`` and
            ``peak_memory_gb`` entries, and the violations of the operation.

        Raises:
            errors.ScmleError: If an observation that construction guarantees
                is missing (an internal defect; not reachable for validated
                runs).
        """
        current_observation = current.observation(operation)
        if current_observation is None:
            logger.error(
                "validated performance observation disappeared: %s",
                operation.value,
            )
            raise errors.ScmleError(
                "validated performance observation disappeared: "
                f"{operation.value}"
            )
        reference_observations = [
            run.observation(operation) for run in self.runs
        ]
        if any(observation is None for observation in reference_observations):
            logger.error(
                "validated baseline observation disappeared: %s",
                operation.value,
            )
            raise errors.ScmleError(
                f"validated baseline observation disappeared: {operation.value}"
            )
        reference_times = [
            observation.elapsed
            for observation in reference_observations
            if observation is not None
        ]
        time_regression = self.rise(
            statistics.median(reference_times),
            current_observation.elapsed,
        )
        reference_memory = [
            observation.memory
            for observation in reference_observations
            if observation is not None
        ]
        memory_regression, violations = self.weigh(
            operation, reference_memory, current_observation.memory
        )
        regression = {
            "elapsed_seconds": time_regression,
            "peak_memory_gb": memory_regression,
        }
        if time_regression > self.regression:
            violations.append(
                f"{operation.value} time regression "
                f"{time_regression:.2%} exceeds "
                f"{self.regression:.2%}"
            )
        if (
            memory_regression is not None
            and memory_regression > self.regression
        ):
            violations.append(
                f"{operation.value} memory regression "
                f"{memory_regression:.2%} exceeds "
                f"{self.regression:.2%}"
            )
        return regression, violations

    @staticmethod
    def rise(reference: float, current: float) -> float:
        """Returns the non-negative relative increase from reference to current.

        Args:
            reference: The reference value.
            current: The value compared with it.

        Returns:
            The increase as a share of the reference, or 0 if the value fell.
            A zero reference gives 0 unless `current` is positive, which gives
            infinity.
        """
        if reference == 0:
            return 0.0 if current <= 0 else math.inf
        return max((current - reference) / reference, 0.0)

    @classmethod
    def weigh(
        cls,
        operation: Operation,
        reference: list[float | None],
        current: float | None,
    ) -> tuple[float | None, list[str]]:
        """Returns the peak-memory regression of one operation.

        Memory is compared only when every reference run recorded it.

        Args:
            operation: The operation compared.
            reference: Peak memory of each reference run, None where
                unrecorded.
            current: Peak memory of the judged run, or None.

        Returns:
            The relative regression from the reference median, or None when
            it is not compared, and the violations: a missing current
            observation where every reference run recorded one.
        """
        if not all(value is not None for value in reference):
            return None, []
        if current is None:
            return None, [f"missing peak memory observation: {operation.value}"]
        recorded = [value for value in reference if value is not None]
        return cls.rise(statistics.median(recorded), current), []


@dataclasses.dataclass(frozen=True, slots=True)
class Baseline:
    """Repeated-run performance baseline with a relative regression gate.

    Version 2 of the stored baseline writes `runs` (each in the `Run`
    layout) and `regression`; the fields keep their names.

    Attributes:
        migrations: Version steps of the stored baseline.
    """

    migrations: ClassVar[tuple[records.Migration, ...]] = (
        records.Nested(
            renames={
                "reference_runs": "runs",
                "max_relative_regression": "regression",
            },
            parts={"runs": Run.migrations[0]},
        ),
    )

    runs: tuple[Run, ...]
    regression: float = 0.10

    def __post_init__(self) -> None:
        """Validates repeated, schema-consistent reference measurements.

        Raises:
            ValueError: If there are fewer than two reference runs, the allowed
                regression is not finite and non-negative, the runs have no
                operations, differ in operations or sample counts, or come from
                more than one environment.
        """
        runs = tuple(self.runs)
        if len(runs) < MIN_REFERENCE_RUNS:
            logger.debug(
                "performance baseline requires at least two reference runs"
            )
            raise errors.InputError(
                "performance baseline requires at least two reference runs"
            )
        if not math.isfinite(self.regression) or self.regression < 0:
            logger.debug(
                "max_relative_regression must be finite and non-negative"
            )
            raise errors.InputError(
                "max_relative_regression must be finite and non-negative"
            )
        expected = {
            observation.operation for observation in runs[0].observations
        }
        expected_sample_counts = {
            observation.operation: observation.samples
            for observation in runs[0].observations
        }
        if not expected:
            logger.debug("performance baseline operations must not be empty")
            raise errors.InputError(
                "performance baseline operations must not be empty"
            )
        if any(
            {observation.operation for observation in run.observations}
            != expected
            for run in runs[1:]
        ):
            logger.debug(
                "performance baseline runs must share the same operations"
            )
            raise errors.InputError(
                "performance baseline runs must share the same operations"
            )
        for run in runs[1:]:
            for operation in expected:
                observation = run.observation(operation)
                if observation is None:
                    logger.debug(
                        "performance baseline runs must share the same "
                        "operations"
                    )
                    raise errors.InputError(
                        "performance baseline runs must share the same "
                        "operations"
                    )
                if observation.samples != expected_sample_counts[operation]:
                    logger.debug(
                        "performance baseline runs must share sample counts"
                    )
                    raise errors.InputError(
                        "performance baseline runs must share sample counts"
                    )
        environments = {
            (observation.machine, observation.software)
            for run in runs
            for observation in run.observations
        }
        if len(environments) != 1:
            logger.debug("performance baseline runs must share one environment")
            raise errors.InputError(
                "performance baseline runs must share one environment"
            )
        object.__setattr__(self, "runs", runs)

    def evaluate(self, current: Run) -> Comparison:
        """Compares one run with the median of the repeated baseline.

        A run from a different environment, or with different sample counts,
        does not pass and is reported without regressions.

        Args:
            current: The run to judge.

        Returns:
            The comparison: whether every operation stayed within the allowed
            relative regression of the baseline median in time and, where
            every reference run recorded it, peak memory (a run lacking peak
            memory then is itself a violation); the regressions by operation
            value, each with ``elapsed_seconds`` and ``peak_memory_gb``
            entries; and the violations.

        Raises:
            errors.ScmleError: If an observation that construction guarantees
                is missing (an internal defect; not reachable for validated
                runs).
            ValueError: If the run covers different operations from the
                baseline.
        """
        expected = self.match(current)
        reference_environment = (
            self.runs[0].observations[0].machine,
            self.runs[0].observations[0].software,
        )
        current_environment = (
            current.observations[0].machine,
            current.observations[0].software,
        )
        if current_environment != reference_environment:
            return Comparison(
                passed=False,
                baselines=len(self.runs),
                run=current.identifier,
                regressions={},
                violations=(
                    "performance comparison environment differs from baseline",
                ),
            )

        tally = self.tally(current, expected)
        if tally:
            return Comparison(
                passed=False,
                baselines=len(self.runs),
                run=current.identifier,
                regressions={},
                violations=tally,
            )

        drift = Drift(self.runs, self.regression)
        regressions: dict[str, dict[str, float | None]] = {}
        violations: list[str] = []
        for operation in sorted(expected, key=lambda item: item.value):
            regressions[operation.value], found = drift.regress(
                operation, current
            )
            violations.extend(found)
        return Comparison(
            passed=not violations,
            baselines=len(self.runs),
            run=current.identifier,
            regressions=regressions,
            violations=tuple(violations),
        )

    def match(self, current: Run) -> set[Operation]:
        """Returns the baseline operations, refusing a run that differs.

        Args:
            current: The run to judge.

        Returns:
            The operations of the first reference run.

        Raises:
            ValueError: If the run covers different operations from the
                baseline; the message names the missing and extra ones.
        """
        operations = {
            observation.operation for observation in current.observations
        }
        expected = {
            observation.operation for observation in self.runs[0].observations
        }
        if operations != expected:
            missing = sorted(
                operation.value for operation in expected - operations
            )
            extra = sorted(
                operation.value for operation in operations - expected
            )
            details = []
            if missing:
                details.append(f"missing={missing}")
            if extra:
                details.append(f"extra={extra}")
            logger.debug(
                "performance comparison operations differ: %s",
                ", ".join(details),
            )
            raise errors.InputError(
                "performance comparison operations differ: "
                + ", ".join(details)
            )
        return expected

    def tally(self, current: Run, expected: set[Operation]) -> tuple[str, ...]:
        """Lists the operations whose sample count differs from the baseline.

        Args:
            current: The run to judge.
            expected: The operations of the baseline, which `current` shares.

        Returns:
            One message per operation whose sample count differs from that of
            the first reference run; empty if none does.

        Raises:
            errors.ScmleError: If an observation that construction guarantees
                is missing (an internal defect; not reachable for validated
                runs).
        """
        violations: list[str] = []
        for operation in sorted(expected, key=lambda item: item.value):
            baseline_observation = self.runs[0].observation(operation)
            current_observation = current.observation(operation)
            if baseline_observation is None or current_observation is None:
                logger.error(
                    "validated sample-count observation disappeared: %s",
                    operation.value,
                )
                raise errors.ScmleError(
                    "validated sample-count observation disappeared: "
                    f"{operation.value}"
                )
            if current_observation.samples != baseline_observation.samples:
                violations.append(
                    f"{operation.value} sample count differs from baseline: "
                    f"expected {baseline_observation.samples}, "
                    f"observed {current_observation.samples}"
                )
        return tuple(violations)

    def encode(self) -> dict[str, Any]:
        """Returns JSON-native baseline policy and reference evidence."""
        return {
            "regression": self.regression,
            "runs": [run.encode() for run in self.runs],
        }


__all__ = [
    "Baseline",
    "Comparison",
    "Drift",
    "Observation",
    "Operation",
    "Run",
]
