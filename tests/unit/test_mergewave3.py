"""Shared-file edits of the third merge wave.

Slices start whenever the suite admitted them and time remains, as
calibration does (`Diagnostic.starts`); and the reserve holds packaging's
per-column integrity work (`stages.cost.Schedule.seal`) in its reservation, so the
trial window closes early enough for packaging on wide tables.
"""

import dataclasses

from scmle.contracts import tasks
from scmle.evaluation import diagnostics
from scmle.evaluation import slices
from scmle.pipeline.stages import cost
from scmle.runtime import budget
from tests.unit import test_diagnostics


class Clock:
    """A clock that moves only when told to."""

    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


class TestMergewave3:
    """The mergewave3 tests."""

    def test_slices_tolerate_the_dispatch_after_admission(self, monkeypatch):
        clock = Clock()
        monkeypatch.setattr(diagnostics.Input, "clock", clock)
        base = dataclasses.replace(
            test_diagnostics.Diagnostics.make_inputs(tasks.Task.BINARY),
            pace=0.1,
        )
        diagnostic = slices.Slices()
        granted = diagnostic.least(base)
        inputs = dataclasses.replace(base, deadline=clock.now + granted)
        clock.now += 0.9 * diagnostics.DISPATCH_SECONDS

        report = diagnostic.compute(inputs)

        assert not report.get("skipped"), report

    def test_slices_are_skipped_without_time_for_the_overall_score(
        self, monkeypatch
    ):
        clock = Clock()
        monkeypatch.setattr(diagnostics.Input, "clock", clock)
        base = dataclasses.replace(
            test_diagnostics.Diagnostics.make_inputs(tasks.Task.BINARY),
            pace=1.0,
        )
        diagnostic = slices.Slices()
        room = diagnostic.least(base) - 2 * diagnostics.DISPATCH_SECONDS
        inputs = dataclasses.replace(base, deadline=clock.now + room)

        report = diagnostic.compute(inputs)

        assert report["skipped"], report
        assert report["reason"] == (
            "the deadline leaves no time for the overall score"
        )

    def test_the_package_constants_match_the_stage(self):
        assert budget.BUILD_COLUMN == cost.BUILD_COLUMN
        assert budget.SEAL_COLUMN == cost.SEAL_COLUMN

    def test_the_package_reservation_holds_the_work_per_column(self):
        rows, columns, classes, seconds = 1500, 10000, 50, 240.0
        full = budget.Shape(
            rows=rows, columns=columns, classes=classes
        ).reservation(seconds)["package"]
        sealed = cost.TAIL_SECONDS + (cost.SEAL_COLUMN + cost.BUILD_COLUMN) * (
            columns
        )

        assert full >= sealed
        assert full == (
            budget.PACKAGE_SHARE * seconds
            + (budget.BUILD_COLUMN + budget.SEAL_COLUMN) * columns
        )

    def test_the_package_floor_leaves_admission_unchanged(self):
        least = budget.Shape(rows=1500, columns=10000, classes=50).floor(240.0)[
            "package"
        ]

        assert least == budget.PACKAGE_SHARE * 240.0
