"""The load-robustness requests applied by the merge step.

A trial process that dies names its exit code whichever branch of the
supervisor sees the death: a child killed by a signal closes its end of the
result pipe, so the supervisor usually meets it as an end-of-file rather
than in its polling loop, and both now report
`trial process died (exit code N)`, so an outside kill (-9) and a crash
(-11) can be told apart.

A first chunk whose every trial failed for want of time (the window closed,
or the hard time ceiling killed it) is refused like one whose every trial
was skipped, naming the smallest budget that fits, instead of ending in
"all trials failed".

The budget a refusal suggests holds when the retry's preparation grows with
its budget: the share-capped parts of preparation scale with the budget, so
measured preparation is scaled by the estimate's growth to each budget
searched (`budget.Reserve.smallest`).
"""

import os
import signal
import sys
import types

import pytest

from scmle.contracts import experiments
from scmle.pipeline import pricing
from scmle.pipeline.stages import training
from scmle.runtime import budget
from scmle.runtime import limits

POSIX = pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")


class MergeLoadrobust:
    """Fixtures and helpers the merge loadrobust tests share."""

    @staticmethod
    def outcome(status, error=""):
        """A trial result with the fields `training.Training.starved` reads."""
        return types.SimpleNamespace(status=status, error=error)


SKIPPED = MergeLoadrobust.outcome(
    experiments.Termination.SKIPPED, "trial window closed: 0.0 s"
)
CLOSED = MergeLoadrobust.outcome(
    experiments.Termination.FAILED,
    "TrialError: trial window closed: 0.4 s left before the 9.6 s reserved",
)
KILLED = MergeLoadrobust.outcome(
    experiments.Termination.FAILED,
    "TrialError: trial exceeded its 2.6s hard time ceiling and was killed",
)
CRASHED = MergeLoadrobust.outcome(
    experiments.Termination.FAILED,
    "TrialError: trial process died (exit code -11)",
)
FINISHED = MergeLoadrobust.outcome(experiments.Termination.OK)


class TestMergeLoadrobust:
    """The merge loadrobust tests."""

    @staticmethod
    def die(number):
        """Sends this process the signal `number`."""
        os.kill(os.getpid(), number)

    @POSIX
    @pytest.mark.parametrize("number", [signal.SIGKILL, signal.SIGSEGV])
    def test_a_signalled_trial_names_its_exit_code(self, number):
        with pytest.raises(limits.TrialError) as raised:
            limits.Supervisor(ceiling=30.0, memory=None).run(self.die, number)
        assert str(raised.value) == f"trial process died (exit code {-number})"

    @pytest.mark.parametrize(
        "outcomes",
        [[SKIPPED], [CLOSED], [KILLED], [SKIPPED, CLOSED, KILLED]],
    )
    def test_a_first_chunk_out_of_time_is_starved(self, outcomes):
        assert training.Training.starved(outcomes)

    @pytest.mark.parametrize(
        "outcomes",
        [[], [CRASHED], [KILLED, CRASHED], [CLOSED, FINISHED]],
    )
    def test_a_first_chunk_with_another_ending_is_not_starved(self, outcomes):
        assert not training.Training.starved(outcomes)

    def test_the_markers_are_the_messages_the_runtime_writes(self):
        supervisor = limits.Supervisor(ceiling=2.6, memory=None)
        message = supervisor.violation(types.SimpleNamespace(pid=None), 3.0)
        assert limits.CEILING in message

    @pytest.mark.parametrize(
        "shape", [(3153, 970, 2), (3751, 1776, 2), (4000, 800, 7), (500, 3, 2)]
    )
    def test_the_suggested_budget_fits_a_preparation_that_grows_with_it(
        self, shape
    ):
        # A loaded machine prepares twice as slowly as estimated; at the budget
        # suggested, preparation grows as the estimate does with the budget
        # (gina: 30.1 s at 30 s, 50.1 s at the 64 s held measured preparation
        # fixed and therefore named, which refused the retry).
        reserve = budget.Reserve(30)
        reserve.provision(*shape, pricing.Price.estimate)
        measured = 2 * pricing.Price.estimate(*shape, 30)
        suggested = reserve.smallest(measured)
        grown = measured * pricing.Price.estimate(*shape, suggested)
        grown /= pricing.Price.estimate(*shape, 30)
        retry = budget.Reserve(suggested)
        retry.provision(*shape, pricing.Price.estimate)
        retry.admit(grown)
        retry.settle(grown)
        window = suggested - grown - retry.total
        rows, columns = shape[:2]
        assert (
            window >= budget.Shape(rows=rows, columns=columns).cheapest() - 1e-9
        )
