"""Rows of `C` left in this process's memory after sealing.

A canary column holds a distinct value in every row. After custody is applied
and the caller's own copies are dropped, no DataFrame, Series, Index or
container that the garbage collector tracks may hold a canary of a sealed
row. The caller's copy is the documented limit (docs/SECURITY.md); the test
drops it so it measures what the orchestrator itself retains.

Limit of the check: it sees objects the collector tracks and the arrays
their blocks point to. Raw buffers copied into other C extensions, the
operating-system page cache and swap are outside what Python can inspect.
"""

import gc

import numpy
import pandas

from scmle.assurance.custody import pipeline
from scmle.assurance.custody import sealed
from scmle.contracts import tasks
from scmle.data.splitting import splitters
from tests.unit.test_charter_contracts import CharterContracts

CANARY = "canary"
BASE = 7_000_000.0
STEP = 1.0009765625


class TestCustodyMemory:
    """The custody memory tests."""

    @staticmethod
    def canary_values(rows):
        return BASE + numpy.arange(rows) * STEP

    @staticmethod
    def custody(rows=2000, process=True):
        rng = numpy.random.default_rng(5)
        frame = pandas.DataFrame(
            {
                "x": rng.normal(size=rows),
                CANARY: TestCustodyMemory.canary_values(rows),
                "y": (rng.random(rows) < 0.3).astype(int),
            }
        )
        spec = tasks.Config(
            data=tasks.Dataset(uri="m", target="y"),
            validation=tasks.Validation(strategy="stratified", seed=3),
        )
        task = tasks.Task.BINARY
        split = splitters.Splitter(spec, task).split(frame)
        log = sealed.Journal()
        vault = sealed.Vault(log, process=process)
        outcome = pipeline.Sealing(
            charter=CharterContracts.make_charter(effect=0.3, quota=5),
            split=split,
            frame=frame,
            spec=spec,
            task=task,
            digest="8" * 64,
            vault=vault,
        ).sequester()
        rows_c = outcome.manifest.sets.confirmation
        rows_f = outcome.manifest.sets.final
        return (
            outcome.view,
            vault,
            set(TestCustodyMemory.canary_values(rows)[list(rows_c)].tolist()),
            set(TestCustodyMemory.canary_values(rows)[list(rows_f)].tolist()),
        )

    @staticmethod
    def holders(values):
        """Tracked objects that hold any of `values`, by type name."""
        found = []
        for item in gc.get_objects():
            try:
                if (
                    isinstance(item, pandas.DataFrame)
                    and CANARY in item.columns
                ):
                    column = item[CANARY].to_numpy()
                elif isinstance(item, pandas.Series):
                    column = item.to_numpy()
                elif isinstance(item, numpy.ndarray):
                    column = item
                else:
                    continue
                if column.dtype.kind == "f" and values.intersection(
                    column.tolist()
                ):
                    found.append(type(item).__name__)
            except Exception:  # noqa: BLE001 -- scanning arbitrary objects; any unreadable one is skipped
                continue
        return found

    def test_the_scan_finds_a_canary_that_is_still_held(self):
        frame = pandas.DataFrame({CANARY: self.canary_values(50)})
        assert "DataFrame" in self.holders({float(frame[CANARY].iloc[3])})
        del frame
        gc.collect()

    def test_no_tracked_object_holds_a_canary_of_c_after_sealing(self):
        view, vault, in_c, in_f = self.custody()
        gc.collect()
        try:
            assert in_c and in_f
            assert self.holders(in_c) == []
            assert self.holders(in_f) == []
            assert in_c.isdisjoint(set(view.features[CANARY].tolist()))
        finally:
            vault.close()

    def test_the_resident_protocol_does_hold_the_rows_so_the_scan_is_not_vacuous(
        self,
    ):
        ignored, vault, in_c, ignored = self.custody(process=False)
        gc.collect()
        try:
            assert self.holders(in_c) != []
        finally:
            vault.close()
