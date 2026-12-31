"""Peak memory of a plain run grows by a bounded amount per input row.

A run holds several copies of the table and builds float matrices from it, so
the peak grows with the rows. The slope is measured between two sizes in fresh
processes (the interpreter and library imports are the same in both and
cancel), with `resource.getrusage` reporting each process's peak resident set.
The bound is stated as a multiple of the table's own in-memory size so that it
does not depend on the machine.

Measured on macOS (arm64, Python 3.14t, pandas 3.0, scikit-learn 1.9) with a
30-column table of 242 bytes per row, the slope is about 4.2 KB per row (this
test's 4,000 and 20,000 rows), which is 17 times the table. About half of that
is the system allocator keeping freed blocks; the same run with
`MallocLargeCache=0` peaks at 7 times the table. The ceiling leaves room for allocator and platform differences, so it
catches a regression that adds several more copies of the table, not one.
"""

import json
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).parents[2]
SMALL_ROWS = 4000
LARGE_ROWS = 20000
CEILING_TABLE_MULTIPLE = 22
KILOBYTE = 1024
# The probe's run is held to this many seconds by its own time budget
# (cooperative enforcement stops starting work once it is spent).
BUDGET_SECONDS = 600
# Seconds one probe process may take. Its run stops starting work after the
# budget; the imports, the table build and the last step started inside the
# budget come on top. Under the suite's worst observed load (load average 90
# on 12 cores) the two probes took 361 s together, so the fixed 300 s per
# probe before, shorter than the run's own budget, was about to expire.
# Twice the budget covers the overrun without hiding a hung probe.
PROBE_TIMEOUT_SECONDS = 2 * BUDGET_SECONDS
PROBE = """
import json, resource, sys, tempfile
import numpy, pandas
import scmle.api.project
from scmle.contracts import tasks
from scmle.models import registry

# The peak must not include the transient high-water mark of importing the
# optional libraries, which can exceed the run's own peak and hide the growth.
# Linux can reset its high-water mark; elsewhere the plain peak is reported.
reset = False
if sys.platform == "linux":
    try:
        with open("/proc/self/clear_refs", "w") as handle:
            handle.write("5")
        reset = True
    except OSError:
        reset = False

rows = int(sys.argv[1])
rng = numpy.random.default_rng(0)
data = {f"n{i}": rng.normal(size=rows) for i in range(26)}
data["i0"] = rng.integers(0, 100, rows)
data["c0"] = rng.choice(["a", "b", "c", "d"], rows)
data["c1"] = rng.choice(["u", "v", "w"], rows)
frame = pandas.DataFrame(data)
signal = frame.n0 - frame.n1 + 0.5 * frame.n2 * frame.n3 + 0.02 * frame.i0
frame["y"] = (signal + rng.normal(size=rows) > 0.5).astype(int)
kept = {"dummy", "logistic_regression", "decision_tree"}
with tempfile.TemporaryDirectory() as directory:
    scmle.api.project.Project(
        data=frame,
        target="y",
        directory=directory,
        folds=3,
        search=tasks.Search(leaders=0),
        strategies=tasks.Strategies(leaders=0, names=[]),
        ensemble=tasks.Stacking(size=0),
        models=tasks.Candidates(
            models=sorted(registry.Catalog.inventory() - kept)
        ),
        enforcement="cooperative",
        budget=int(sys.argv[2]),
        seed=7,
        metric="roc_auc",
    ).run()
peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
if reset:
    with open("/proc/self/status") as status:
        for line in status:
            if line.startswith("VmHWM:"):
                peak = int(line.split()[1])
print(json.dumps({
    "peak": peak,
    "table": int(frame.memory_usage(deep=True).sum()),
}))
"""


class TestMemoryGrowth:
    """The memory growth tests."""

    @staticmethod
    def probe(rows):
        """Runs the probe in a fresh process.

        Returns:
            The process's peak resident set in bytes and the table's size in bytes.
        """
        done = subprocess.run(
            [sys.executable, "-c", PROBE, str(rows), str(BUDGET_SECONDS)],
            capture_output=True,
            check=False,
            cwd=ROOT,
            text=True,
            timeout=PROBE_TIMEOUT_SECONDS,
        )
        assert done.returncode == 0, (
            f"the {rows}-row probe exited {done.returncode}:\n{done.stderr[-3000:]}"
        )
        reported = json.loads(done.stdout.strip().splitlines()[-1])
        unit = 1 if sys.platform == "darwin" else KILOBYTE
        return reported["peak"] * unit, reported["table"]

    @pytest.mark.timeout(2 * PROBE_TIMEOUT_SECONDS + 60)
    @pytest.mark.skipif(
        sys.platform == "win32",
        reason="the probe reads resource.getrusage, which Windows does not have",
    )
    def test_peak_memory_grows_by_a_bounded_amount_per_row(self):
        small_peak = self.probe(SMALL_ROWS)[0]
        large_peak, large_table = self.probe(LARGE_ROWS)
        growth_per_row = (large_peak - small_peak) / (LARGE_ROWS - SMALL_ROWS)
        table_per_row = large_table / LARGE_ROWS
        assert growth_per_row > 0
        assert growth_per_row <= CEILING_TABLE_MULTIPLE * table_per_row, (
            f"peak memory grows {growth_per_row:.0f} bytes per row, "
            f"{growth_per_row / table_per_row:.1f} times the table's "
            f"{table_per_row:.0f} bytes per row"
        )
