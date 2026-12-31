"""Tests for explicit performance measurements and release budgets."""

import pytest

from scmle.contracts import budgets
from scmle.contracts import performance

OBSERVED = "2026-10-21T00:00:00+00:00"


class TestPerformanceContracts:
    """The performance contracts tests."""

    @staticmethod
    def observation(
        operation: performance.Operation,
        elapsed: float = 1.0,
        memory: float | None = 1.0,
        machine: str = "test-machine",
        samples: int = 10,
    ) -> performance.Observation:
        """Build one deterministic performance observation."""
        return performance.Observation(
            operation=operation,
            elapsed=elapsed,
            memory=memory,
            samples=samples,
            machine=machine,
            observed=OBSERVED,
            software="test-python",
        )

    @staticmethod
    def run(
        identifier: str,
        elapsed: float = 1.0,
        memory: float | None = 1.0,
        machine: str = "test-machine",
        samples: int = 10,
    ) -> performance.Run:
        """Build a deterministic repeated performance run."""
        return performance.Run(
            identifier=identifier,
            observations=(
                TestPerformanceContracts.observation(
                    performance.Operation.INGEST,
                    elapsed,
                    memory,
                    machine,
                    samples,
                ),
                TestPerformanceContracts.observation(
                    performance.Operation.FIT,
                    elapsed,
                    memory,
                    machine,
                    samples,
                ),
            ),
        )

    def test_budget_requires_every_declared_operation_and_passes_complete_input(
        self,
    ):
        """A green budget requires measurements for every requested operation."""
        budget = budgets.Budget(
            seconds={
                performance.Operation.INGEST: 2.0,
                performance.Operation.INFERENCE: 2.0,
            },
            memory=2.0,
        )

        result = budget.evaluate(
            (
                self.observation(performance.Operation.INGEST),
                self.observation(performance.Operation.INFERENCE),
            )
        )

        assert result.passed
        assert result.violations == ()
        assert len(result.encode()["observations"]) == 2

    def test_budget_fails_closed_for_missing_and_exceeded_observations(self):
        """Missing evidence and observed regressions are both release failures."""
        budget = budgets.Budget(
            seconds={
                "ingest": 1.0,
                performance.Operation.FIT: 2.0,
            },
            memory=1.0,
        )

        result = budget.evaluate(
            (self.observation(performance.Operation.INGEST, 1.1, 1.2),)
        )

        assert not result.passed
        assert any("ingest took" in item for item in result.violations)
        assert any("ingest used" in item for item in result.violations)
        assert any(
            "missing performance observation: fit" in item
            for item in result.violations
        )

    def test_memory_budget_fails_closed_when_memory_was_not_measured(self):
        """A memory ceiling cannot pass without a peak-memory observation."""
        budget = budgets.Budget(
            seconds={performance.Operation.LOAD: 2.0},
            memory=1.0,
        )

        result = budget.evaluate(
            (self.observation(performance.Operation.LOAD, memory=None),)
        )

        assert not result.passed
        assert result.violations == ("missing peak memory observation: load",)

    def test_measurements_are_unique_and_json_round_trip(self):
        """Duplicate operation records cannot hide which measurement was used."""
        first = self.observation(performance.Operation.PACKAGE)
        second = self.observation(performance.Operation.PACKAGE, 0.5)
        with pytest.raises(ValueError, match="unique per operation"):
            budgets.Budget(seconds={"package": 2.0}).evaluate((first, second))

        restored = performance.Observation.decode(first.encode())
        assert restored == first

    def test_invalid_measurement_and_budget_values_fail_at_the_boundary(self):
        """NaN, negative, naive, and empty values cannot become evidence."""
        with pytest.raises(ValueError, match="elapsed"):
            self.observation(performance.Operation.LOAD, float("nan"))
        with pytest.raises(ValueError, match="positive"):
            budgets.Budget(seconds={"load": 0.0})
        with pytest.raises(ValueError, match="timezone"):
            performance.Observation(
                operation=performance.Operation.LOAD,
                elapsed=1.0,
                memory=None,
                samples=1,
                machine="machine",
                observed="2026-10-21T00:00:00",
                software="test-python",
            )

    def test_result_and_budget_are_deterministic(self):
        """Serialized policy evidence has stable operation ordering."""
        budget = budgets.Budget(
            seconds={
                performance.Operation.INFERENCE: 2.0,
                performance.Operation.INGEST: 1.0,
            }
        )

        assert list(budget.encode()["seconds"]) == ["inference", "ingest"]

    def test_repeated_baseline_compares_median_time_and_memory(self):
        """A repeated baseline compares current cost with stable central values."""
        baseline = performance.Baseline(
            runs=(
                self.run("reference-1", 1.0, 1.0),
                self.run("reference-2", 1.1, 1.1),
            ),
            regression=0.20,
        )

        result = baseline.evaluate(self.run("current", 1.2, 1.2))

        assert result.passed
        assert result.baselines == 2
        assert result.regressions["ingest"]["elapsed_seconds"] == pytest.approx(
            (1.2 - 1.05) / 1.05
        )
        assert result.encode()["run"] == "current"

    def test_repeated_baseline_fails_time_and_memory_regressions(self):
        """A repeated baseline blocks a run beyond the declared regression limit."""
        baseline = performance.Baseline(
            runs=(self.run("reference-1"), self.run("reference-2", 1.1, 1.1)),
            regression=0.10,
        )

        result = baseline.evaluate(self.run("current", 1.4, 1.4))

        assert not result.passed
        assert any("time regression" in item for item in result.violations)
        assert any("memory regression" in item for item in result.violations)

    def test_repeated_baseline_requires_repeated_consistent_evidence(self):
        """A baseline cannot be declared from one run or mixed operations."""
        with pytest.raises(ValueError, match="at least two"):
            performance.Baseline(runs=(self.run("only"),))
        with pytest.raises(ValueError, match="same operations"):
            performance.Baseline(
                runs=(
                    self.run("reference-1"),
                    performance.Run(
                        identifier="reference-2",
                        observations=(
                            self.observation(performance.Operation.INGEST),
                        ),
                    ),
                )
            )

    def test_repeated_baseline_fails_closed_for_missing_memory(self):
        """A memory regression gate rejects an unmeasured current run."""
        baseline = performance.Baseline(
            runs=(self.run("reference-1"), self.run("reference-2"))
        )

        result = baseline.evaluate(self.run("current", memory=None))

        assert not result.passed
        assert result.violations == (
            "missing peak memory observation: fit",
            "missing peak memory observation: ingest",
        )

    def test_repeated_baseline_fails_closed_for_environment_drift(self):
        """A resource comparison cannot silently cross hardware environments."""
        baseline = performance.Baseline(
            runs=(self.run("reference-1"), self.run("reference-2"))
        )

        result = baseline.evaluate(self.run("current", machine="other-machine"))

        assert not result.passed
        assert result.violations == (
            "performance comparison environment differs from baseline",
        )

    def test_repeated_baseline_fails_closed_for_workload_drift(self):
        """A performance comparison cannot silently change its sample count."""
        baseline = performance.Baseline(
            runs=(self.run("reference-1"), self.run("reference-2"))
        )

        result = baseline.evaluate(self.run("current", samples=11))

        assert not result.passed
        assert result.violations == (
            "fit sample count differs from baseline: expected 10, observed 11",
            "ingest sample count differs from baseline: expected 10, observed 11",
        )
