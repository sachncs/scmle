"""C1 real part: both backtest gates are planted through `scmle backtest`."""

import pytest

from benchmarks.evidence import faults
from benchmarks.evidence.faults import public


class TestEvidenceFaultsBacktest:
    """The evidence faults backtest tests."""

    @pytest.mark.parametrize("gate", ["forecast.gather", "forecast.origins"])
    def test_the_real_backtest_fault_is_blocked_by_its_gate_through_a_run(
        self, gate
    ):
        faults.prepare()
        record = faults.attempt(gate, "fault", "real")
        assert (record["outcome"], record.get("by"), record["level"]) == (
            "blocked",
            gate,
            "run",
        ), record

    def test_the_real_backtest_control_passes_both_gates(self):
        assert public.backtested("none") == 0
