"""Calibration starts whenever the suite admitted it and time remains."""

import dataclasses

import pytest

from scmle.contracts import tasks
from scmle.evaluation import diagnostics
import scmle.pipeline.suite
from tests.unit import test_diagnostics

# The calibration report of each classification task.
PAIRS = (
    (tasks.Task.BINARY, diagnostics.Calibration()),
    (tasks.Task.MULTICLASS, diagnostics.Reliability()),
)


class Clock:
    """A clock that moves only when told to."""

    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


class Heavy(diagnostics.Diagnostic):
    """A later diagnostic whose full estimate dwarfs the time left."""

    name = "heavy"
    fixed = 1000.0
    units = 100000

    def compute(self, inputs):
        return {}


class TestCalibrate:
    """The calibrate tests."""

    @pytest.mark.parametrize(("task", "diagnostic"), PAIRS)
    def test_suite_runs_calibration_with_a_generous_deadline(
        self, task, diagnostic
    ):
        reports = scmle.pipeline.suite.Suite(
            members=(diagnostic, Heavy()), total=30.0
        ).run(test_diagnostics.Diagnostics.make_inputs(task, rows=4000))

        found = reports[diagnostic.name]
        assert "brier_score" in found, found

    @pytest.mark.parametrize(("task", "diagnostic"), PAIRS)
    def test_calibration_tolerates_the_dispatch_after_admission(
        self, monkeypatch, task, diagnostic
    ):
        clock = Clock()
        monkeypatch.setattr(diagnostics.Input, "clock", clock)
        base = dataclasses.replace(
            test_diagnostics.Diagnostics.make_inputs(task), pace=0.1
        )
        granted = diagnostic.least(base)
        inputs = dataclasses.replace(base, deadline=clock.now + granted)
        clock.now += 0.9 * diagnostics.DISPATCH_SECONDS

        report = diagnostic.compute(inputs)

        assert "brier_score" in report, report

    @pytest.mark.parametrize(("task", "diagnostic"), PAIRS)
    def test_calibration_is_skipped_without_time_for_one_prediction(
        self, monkeypatch, task, diagnostic
    ):
        clock = Clock()
        monkeypatch.setattr(diagnostics.Input, "clock", clock)
        base = dataclasses.replace(
            test_diagnostics.Diagnostics.make_inputs(task), pace=1.0
        )
        room = diagnostic.estimate(base) - 2 * diagnostics.DISPATCH_SECONDS
        inputs = dataclasses.replace(base, deadline=clock.now + room)

        report = diagnostic.compute(inputs)

        assert report["skipped"] and report["available"] is False
        assert report["reason"] == (
            "the deadline leaves no time for one prediction"
        )
