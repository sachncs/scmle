"""Child process for the stage-boundary kill test.

    python stage_child.py OUTPUT INDEX PHASE

runs the standard tabular workflow into OUTPUT and kills itself with SIGKILL
(no cleanup, no `finally`, like a lost machine) before or after the stage
record with position INDEX is written. With INDEX -1 it runs to the end.
"""

import pathlib
import sys

import failpoints
import numpy
import pandas

from scmle.contracts import tasks
from scmle.pipeline import archive
import scmle.pipeline.orchestrator

ROWS = 300
BUDGET = 600


class StageChild:
    """The stage child helpers."""

    @staticmethod
    def frame():
        """A seeded binary table with a learnable target."""
        rng = numpy.random.default_rng(5)
        table = pandas.DataFrame(
            {
                "a": rng.normal(size=ROWS),
                "b": rng.normal(size=ROWS),
                "c": rng.choice(list("xyz"), ROWS),
            }
        )
        signal = table.a + 0.5 * table.b + rng.normal(scale=0.5, size=ROWS)
        table["y"] = (signal > 0).astype(int)
        return table

    @staticmethod
    def spec():
        """A fast configuration: no search, strategies, ensembles or PyTorch."""
        return tasks.Config(
            data=tasks.Dataset(uri="memory", target="y"),
            resources=tasks.Resources(budget=BUDGET, enforcement="cooperative"),
            search=tasks.Search(leaders=0),
            strategies=tasks.Strategies(leaders=0),
            ensemble=tasks.Stacking(size=0),
            models=tasks.Candidates(
                families=["bagging", "deep_learning", "foundation"]
            ),
        )

    @staticmethod
    def arm(index, phase):
        """Kills the process at one stage record boundary."""
        real = archive.Directory.record

        def record(self, position, *args):
            if position == index and phase == "before":
                failpoints.Failpoints.kill_process()
            body = real(self, position, *args)
            if position == index and phase == "after":
                failpoints.Failpoints.kill_process()
            return body

        archive.Directory.record = record

    @staticmethod
    def main():
        output, index, phase = (
            pathlib.Path(sys.argv[1]),
            int(sys.argv[2]),
            sys.argv[3],
        )
        if index >= 0:
            StageChild.arm(index, phase)
        orchestrator = scmle.pipeline.orchestrator.Orchestrator(
            StageChild.spec(), frame=StageChild.frame()
        )
        orchestrator.run(output)


if __name__ == "__main__":
    StageChild.main()
