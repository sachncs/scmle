"""Injections that broke on the single-word configuration names."""

import pytest

from benchmarks.evidence import faults


class TestEvidenceFaultsNames:
    """The evidence faults names tests."""

    @pytest.mark.parametrize(
        "gate",
        [
            "admissibility.quarantine_all",
            "split.temporal.entities",
            "split.temporal.holdout",
            "split.temporal.partition",
            "split.temporal.times",
            "train.first_trial",
        ],
    )
    def test_the_simulated_fault_is_blocked_by_its_gate(
        self, gate: str
    ) -> None:
        faults.prepare()
        record = faults.attempt(gate, "fault", "simulated")
        assert record["outcome"] == "blocked", record
        assert record["by"] == gate, record

    @pytest.mark.parametrize(
        "gate", ["admissibility.quarantine_all", "split.temporal.entities"]
    )
    def test_the_simulated_override_is_recorded(self, gate: str) -> None:
        faults.prepare()
        record = faults.attempt(gate, "override", "simulated")
        assert record["outcome"] == "override", record
