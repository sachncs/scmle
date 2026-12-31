"""Post-training work that outlasts its share is cut off within the slack.

A cooperative deadline is read between units of work, so one unit that runs
long is never interrupted: under CPU contention one fold of adversarial
validation ran 161 s past its share (semeion, 30 s budget). These tests
hold the hard deadline that replaces it to `limits.SLACK_SECONDS`, the
only excess the product allows itself past a deadline.
"""

import dataclasses
import pathlib
import time

import numpy
import pandas
import pytest
from sklearn import dummy

from scmle.contracts import tasks
from scmle.evaluation import diagnostics
from scmle.pipeline import suite
from scmle.pipeline.stages import summary
from scmle.runtime import deadline
from scmle.runtime import limits
from scmle.security import deserialisation

# Longer than any test here waits, so only a kill can end the work.
SPIN_SECONDS = 60.0
# The share a stubborn call is given; long enough for the served process to
# answer a quick call first on a loaded laptop.
SHARE_SECONDS = 1.5
QUICK = "quick"


class Overrun:
    """Fixtures and helpers the overrun tests share."""

    @staticmethod
    def spin() -> None:
        """Busy work that reads no deadline, for `SPIN_SECONDS`."""
        end = time.monotonic() + SPIN_SECONDS
        while time.monotonic() < end:
            pass


@dataclasses.dataclass(frozen=True)
class State:
    """What a served call reads.

    Attributes:
        features: Some rows.
        mode: `QUICK` to answer at once, anything else to spin.
    """

    features: pandas.DataFrame
    mode: str = QUICK


class Echo:
    """A served target: `quick` returns the state's length, else it spins."""

    def answer(self, state):
        """Returns the length of the state, or spins when told to.

        Args:
            state: The served state, with `changes` applied.

        Returns:
            The number of rows in the state.
        """
        if state.mode != QUICK:
            Overrun.spin()
        return len(state.features)


class Prompt(diagnostics.Diagnostic):
    """A diagnostic that ends at once."""

    name = "prompt"
    fixed = 0.01

    def compute(self, inputs):
        """Counts the rows.

        Args:
            inputs: The evaluation data.

        Returns:
            The row count, as an available report.
        """
        return {"available": True, "rows": len(inputs.features)}


class Later(Prompt):
    """A prompt diagnostic predicted to be as costly as the stubborn one.

    It is scheduled after it, and its smallest useful part is a tenth of
    its cost, so it still fits in what the stubborn one leaves.
    """

    name = "later"
    fixed = 1.0
    units = 10


class Stubborn(diagnostics.Diagnostic):
    """A diagnostic whose one unit of work ignores its deadline."""

    name = "stubborn"
    fixed = 1.0

    def compute(self, inputs):
        """Spins past any deadline.

        Args:
            inputs: The evaluation data.

        Returns:
            Never returns before `SPIN_SECONDS`.
        """
        Overrun.spin()
        return {"available": True}


class TestOverrun:
    """The overrun tests."""

    @staticmethod
    def inputs() -> diagnostics.Input:
        """A fitted dummy model and 40 evaluation rows."""
        features = pandas.DataFrame({"x": numpy.arange(40.0)})
        target = pandas.Series([0, 1] * 20)
        model = dummy.DummyClassifier().fit(features, target)
        return diagnostics.Input(
            estimator=model,
            features=features,
            target=target,
            task=tasks.Task.BINARY,
            metric=None,
            plan=None,
            seed=0,
        )

    def test_a_served_call_that_outlasts_its_deadline_is_cut_off(self):
        """A call that ignores its deadline ends within the enforcement slack.

        The served process is started again for the next call, with its state.
        """
        state = pandas.DataFrame({"x": range(5)})
        server = deadline.Server(State(state), (Echo(),))
        try:
            assert server.ready(time.monotonic() + 30.0) is None
            due = time.monotonic() + SHARE_SECONDS
            with pytest.raises(deadline.CutError) as caught:
                server.call(0, "answer", {"mode": "spin"}, due)
            late = time.monotonic() - due
            assert late <= limits.SLACK_SECONDS, late
            assert deadline.CUT in str(caught.value)
            again = server.call(
                0, "answer", {"mode": QUICK}, time.monotonic() + 30.0
            )
            assert again == len(state)
        finally:
            server.stop()

    def test_a_diagnostic_that_outlasts_its_share_is_cut_off_and_noted(self):
        """The stage's suite ends by its finish plus the slack, on record.

        The stubborn diagnostic is cut off at its share (times the cost
        models' margin) with a skipped report saying so; the diagnostics
        before and after it still report.
        """
        noted = []
        total = 8.0
        began = time.monotonic()
        finish = began + total
        reports = summary.Served.sweep(
            self.inputs(),
            suite.Suite(
                members=(Prompt(), Stubborn(), Later()),
                total=total,
                deadline=finish,
            ),
            tasks.Resources(),
            lambda work, reason: noted.append((work, reason)),
        )
        late = time.monotonic() - finish
        assert late <= limits.SLACK_SECONDS, late
        assert reports["prompt"] == {"available": True, "rows": 40}
        assert reports["stubborn"]["skipped"] is True
        assert deadline.CUT in reports["stubborn"]["reason"]
        assert reports["later"] == {"available": True, "rows": 40}
        assert noted == []

    def test_cooperative_enforcement_runs_the_suite_in_this_process(self):
        """Without hard enforcement the suite runs here, as before."""
        reports = summary.Served.sweep(
            self.inputs(),
            suite.Suite(members=(Prompt(),)),
            tasks.Resources(enforcement="cooperative"),
            lambda work, reason: None,
        )
        assert reports == {"prompt": {"available": True, "rows": 40}}

    def test_the_served_state_adds_no_deserialisation_site(self):
        """The served process reads its state from the pipe, not `pickle.loads`.

        SEC-1 forbids an unauthenticated deserialiser; the state crosses only
        the anonymous pipe the parent made, read by `Connection.recv` as every
        request is, so the audit finds no site in the module.
        """
        root = pathlib.Path(deadline.__file__).parents[2] / "scmle"
        sites = deserialisation.Package(root).sites()
        assert not [each for each in sites if each.module == deadline.__name__]
