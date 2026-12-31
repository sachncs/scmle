"""The reuse-journal control run gets a budget its preparation fits in."""

from benchmarks.evidence.faults import common
from benchmarks.evidence.faults import sealing
import scmle.api.project


class Stub:
    """Stands in for `Project`, keeping the arguments it was given."""

    seen: dict[str, object] = {}

    def __init__(self, *, data, target, **settings):
        del data, target
        Stub.seen = settings

    def run(self):
        """Runs nothing."""


class TestEvidenceFaultsReuse:
    """The evidence faults reuse tests."""

    def test_launch_takes_a_per_run_budget(self, monkeypatch):
        """A run of many rows sets its own budget in place of `common.BUDGET`."""
        monkeypatch.setattr(scmle.api.project, "Project", Stub)
        common.launch("table.csv", "y", budget=sealing.JOURNALED)
        assert Stub.seen["budget"] == sealing.JOURNALED

    def test_launch_keeps_the_fast_budget_by_default(self, monkeypatch):
        """Without a `budget` option every other fault run keeps `BUDGET`."""
        monkeypatch.setattr(scmle.api.project, "Project", Stub)
        common.launch("table.csv", "y")
        assert Stub.seen["budget"] == common.BUDGET

    def test_the_journaled_budget_exceeds_the_fast_one(self):
        """The control of 26214 bank calls once ran out of the 180 s budget."""
        assert sealing.JOURNALED > common.BUDGET

    def test_each_journal_run_keeps_its_own_confirmation_register(
        self, monkeypatch, tmp_path
    ):
        """The fault and its control share charter and rows, not a register.

        Under a shared `SCMLE_CONFIRMATIONS` the fault run's use of `C` was
        recorded, so the control then blocked at `confirm.single_use`.
        """
        import os

        shared = str(tmp_path / "confirmations")
        monkeypatch.setenv("SCMLE_CONFIRMATIONS", shared)
        registers = []

        def launch(*args, **options):
            del args, options
            registers.append(os.environ["SCMLE_CONFIRMATIONS"])

        monkeypatch.setattr(common, "launch", launch)
        sealing.replanted("foreign")
        sealing.replanted("none")
        assert shared not in registers
        assert len(set(registers)) == 2
