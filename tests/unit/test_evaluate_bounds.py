"""Final-evaluation steps whose time scales with the data are bounded.

A step that can be stopped runs under a hard deadline (the refit on every
row, `assessment.Order.dispatch`); a step that can be skipped is refused
before it starts when its priced cost does not fit what is left of the stage
(`pacing.Watch.admit`); a step the evaluation needs runs anyway, with a
note saying so. None of them overruns silently.
"""

import dataclasses
import time
import types

import numpy
import pandas
import pytest
from sklearn import dummy

from scmle.pipeline.stages import assessment
from scmle.pipeline.stages import cost
from scmle.pipeline.stages import pacing
from scmle.pipeline.stages import profiling
from scmle.runtime import deadline
from scmle.runtime import limits

# Longer than any test here waits, so only a kill can end the slow fit.
SPIN_SECONDS = 60.0
# The time the slow fit is given; long enough for the served process to
# receive its rows on a loaded laptop.
SHARE_SECONDS = 1.5


class Clock:
    """A fake monotonic clock that only moves when told to.

    Attributes:
        time: The current reading.
    """

    def __init__(self, start: float = 100.0) -> None:
        """Starts the clock.

        Args:
            start: The first reading.
        """
        self.time = start

    def __call__(self) -> float:
        """The current reading."""
        return self.time


class Slow(dummy.DummyClassifier):
    """A classifier whose fit ignores every deadline."""

    def fit(self, features, target, sample_weight=None):
        """Spins for `SPIN_SECONDS`, then fits.

        Args:
            features: The rows.
            target: The labels.
            sample_weight: Unused.

        Returns:
            The fitted classifier.
        """
        end = time.monotonic() + SPIN_SECONDS
        while time.monotonic() < end:
            pass
        return super().fit(features, target, sample_weight)


@dataclasses.dataclass
class Board:
    """A board holding only the partition the cost helpers read.

    Attributes:
        partition: The partition.
    """

    partition: object

    def get(self, kind):
        """The partition, whatever kind is asked for."""
        assert kind is profiling.Partition
        return self.partition


class Unsendable(dummy.DummyClassifier):
    """A classifier whose fitted self cannot be sent back between processes."""

    def fit(self, features, target, sample_weight=None):
        """Fits, then holds a lambda, which does not pickle.

        Args:
            features: The rows.
            target: The labels.
            sample_weight: Unused.

        Returns:
            The fitted classifier.
        """
        self.hook = lambda: None
        return super().fit(features, target, sample_weight)


class Faulty(dummy.DummyClassifier):
    """A classifier whose fit always fails."""

    def fit(self, features, target, sample_weight=None):
        """Raises, as a defective model would.

        Args:
            features: The rows.
            target: The labels.
            sample_weight: Unused.

        Raises:
            ArithmeticError: Always.
        """
        raise ArithmeticError("the model is broken")


class TestEvaluateBounds:
    """The evaluate bounds tests."""

    @staticmethod
    def resources(enforcement: str = "hard") -> types.SimpleNamespace:
        """Resource limits as `dispatch` reads them."""
        return types.SimpleNamespace(
            enforcement=enforcement, memory=None, cpu=1
        )

    @staticmethod
    def order(model) -> assessment.Order:
        """An order to fit `model` on 40 rows, without self-training."""
        features = pandas.DataFrame({"x": numpy.arange(40.0)})
        target = pandas.Series([0, 1] * 20)
        return assessment.Order(model=model, features=features, target=target)

    def test_a_step_priced_past_the_stage_end_is_refused_and_noted(self):
        clock = Clock()
        notes = []
        watch = pacing.Watch(
            stage="FinalEvaluationStage",
            due=clock() + 10.0,
            forgo=lambda work, reason: notes.append((work, reason)),
            clock=clock,
        )
        clock.time += 8.0
        assert watch.admit("pseudolabel", 1.5, "it is skipped") is None
        assert notes == []
        reason = watch.admit("pseudolabel", 3.0, "it is skipped")
        assert reason is not None
        assert "3.0 s" in reason
        assert "2.0 s" in reason
        assert notes == [("pseudolabel", reason)]
        assert reason.endswith("it is skipped")

    def test_a_watch_without_an_end_admits_every_step(self):
        notes = []
        watch = pacing.Watch(
            stage="stage",
            due=None,
            forgo=lambda work, reason: notes.append(work),
            clock=Clock(),
        )
        assert watch.admit("refit", 1e9, "it runs anyway") is None
        assert notes == []

    def test_a_stage_already_past_its_end_notes_an_unpriced_step(self):
        clock = Clock()
        notes = []
        watch = pacing.Watch(
            stage="stage",
            due=clock() + 1.0,
            forgo=lambda work, reason: notes.append(work),
            clock=clock,
        )
        clock.time += 2.0
        assert watch.admit("measure", 0.0, "it runs anyway") is not None
        assert notes == ["measure"]

    def test_a_refit_on_every_row_that_overruns_is_cut_off_in_time(self):
        started = time.monotonic()
        due = started + SHARE_SECONDS
        notes = []
        fitted, reason = self.order(Slow()).dispatch(
            due,
            self.resources(),
            lambda work, why: notes.append(work),
        )
        late = time.monotonic() - due
        assert fitted is None
        assert reason.startswith(deadline.CUT)
        assert late <= limits.SLACK_SECONDS, late
        assert notes == []

    def test_a_refit_on_every_row_that_ends_in_time_is_returned(self):
        fitted, reason = self.order(dummy.DummyClassifier()).dispatch(
            time.monotonic() + 30.0,
            self.resources(),
            lambda work, why: None,
        )
        assert reason == ""
        assert fitted.predict(pandas.DataFrame({"x": [1.0]})).shape == (1,)

    def test_a_refit_that_cannot_be_served_runs_here_on_record(self):
        notes = []
        model = dummy.DummyClassifier()
        model.hook = lambda: None
        fitted, reason = self.order(model).dispatch(
            time.monotonic() + 30.0,
            self.resources(),
            lambda work, why: notes.append(work),
        )
        assert reason == ""
        assert fitted is model
        assert notes == ["hard deadline of the refit on every row"]

    def test_cooperative_enforcement_refits_here(self):
        model = dummy.DummyClassifier()
        fitted, reason = self.order(model).dispatch(
            None, self.resources("cooperative"), lambda work, why: None
        )
        assert (fitted, reason) == (model, "")

    def test_pseudolabelling_is_priced_by_its_fits_and_rows(self):
        folds = [((), ())] * 4
        split = types.SimpleNamespace(
            features=pandas.DataFrame({"x": numpy.arange(400.0)}),
            manifest=types.SimpleNamespace(folds=folds),
        )
        board = Board(types.SimpleNamespace(split=split))
        trial = types.SimpleNamespace(seconds=4.0, folds=folds)
        fold = cost.FIT_MARGIN * 1.0
        # Each of 4 folds: a plain fit, and a self-trained one on its 300 rows
        # plus the 300 unlabeled; then the refit on 400 rows scaled to 700.
        judged = 4 * (fold + fold * (300 + 300) / 300)
        final = fold * 4 / 3 * (400 + 300) / 400
        assert cost.Schedule(board=board).labelcost(
            trial, 300
        ) == pytest.approx(judged + final)
        assert cost.Schedule(board=board).labelcost(trial, 0) < cost.Schedule(
            board=board
        ).labelcost(trial, 300)

    def test_a_served_refit_that_cannot_come_back_runs_here_on_record(self):
        notes = []
        model = Unsendable()
        fitted, reason = self.order(model).dispatch(
            time.monotonic() + 30.0,
            self.resources(),
            lambda work, why: notes.append(work),
        )
        assert reason == ""
        assert fitted is model
        assert notes == ["hard deadline of the refit on every row"]

    def test_a_served_refit_that_fails_raises_as_it_does_here(self):
        # The fault surfaces as the model's own error under both enforcements.
        for enforcement in ("hard", "cooperative"):
            with pytest.raises(ArithmeticError, match="the model is broken"):
                self.order(Faulty()).dispatch(
                    time.monotonic() + 30.0,
                    self.resources(enforcement),
                    lambda work, why: None,
                )
