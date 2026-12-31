"""Every local fault, run against the real local service and emulators.

These start real subprocesses (the generated ``serve.py``, a ledger writer, a
workflow executor) and kill them, so they take a while. Each scenario owns
what it starts; the last assertion is that nothing was left running.
"""

import subprocess
import sys

import pytest

from scmle.operations import recovery
from scmle.rehearsal import faults
import scmle.rehearsal.demo


class TestRecoveryLocal:
    """The recovery local tests."""

    @pytest.fixture(scope="module", autouse=True)
    def nothing_left_behind(self):
        yield
        if sys.platform == "win32":
            # There is no `ps`; each scenario still asserts that its own fleet
            # reports zero processes alive after close.
            return
        listing = subprocess.run(
            ["ps", "-axo", "command"],
            capture_output=True,
            text=True,
            check=False,
        ).stdout
        assert "scmle-recovery-" not in listing, (
            "a scenario left a process behind"
        )

    @pytest.mark.parametrize("fault_id", sorted(faults.Scenario.registry))
    def test_each_local_fault_recovers_within_its_objectives(self, fault_id):
        scenario = faults.Scenario.registry[fault_id]()
        result = recovery.Runner({fault_id: scenario.run}).run([fault_id])
        found = next(r for r in result["results"] if r["fault"] == fault_id)
        assert found["status"] == recovery.PASSED, found["problems"]
        assert found["measurements"], "a recovery without a measurement"
        assert found["detail"]["processes_still_alive_after_close"] == 0
        for measured in found["measurements"]:
            assert measured["rto"] is not None
            assert measured["rpo"] == 0
            assert measured["method"]

    def test_the_local_scenarios_are_exactly_the_runnable_faults(self):
        runnable = {f.id for f in recovery.CATALOGUE if f.local}
        assert set(faults.Scenario.registry) == runnable

    def test_the_wrong_key_is_never_printed_by_the_scenario_report(self):
        result = faults.Impersonation().run()
        result.judge()
        text = str(result.encode())
        assert (
            faults.WRONG_KEY not in text
            and scmle.rehearsal.demo.DEMO_SIGNING_KEY not in text
        )
