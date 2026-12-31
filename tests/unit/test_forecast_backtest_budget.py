"""The forecast backtest keeps the run's time budget and says when it stops."""

import functools
import json
import math
import types

import numpy
import pandas

from scmle.contracts import tasks
from scmle.evaluation import forecasting
from scmle.models.forecast import families
from scmle.models.forecast import panel
from scmle.pipeline.stages import cost
from scmle.runtime import limits


class TestForecastBacktestBudget:
    """The forecast backtest budget tests."""

    @staticmethod
    def line(length=30):
        """One series rising by 2 each row."""
        frame = pandas.DataFrame(
            {"t": range(length), "v": 2.0 * numpy.arange(length)}
        )
        return panel.Panel.build(frame, "t", "v")

    @staticmethod
    def pace(governor, keep):
        """The backtest check of a board holding only `governor`."""
        board = types.SimpleNamespace(
            services=types.SimpleNamespace(governor=governor)
        )
        return functools.partial(cost.Schedule(board=board).origin, keep=keep)

    @staticmethod
    def stores(length=60):
        """Two weekly-seasonal daily stores."""
        steps = numpy.arange(length)
        parts = [
            pandas.DataFrame(
                {
                    "store": f"s{entity}",
                    "day": pandas.date_range("2024-01-01", periods=length),
                    "sales": 10.0 * entity
                    + 3.0 * numpy.sin(2 * numpy.pi * steps / 7),
                }
            )
            for entity in range(2)
        ]
        return pandas.concat(parts, ignore_index=True)

    @staticmethod
    def configured(folds):
        return tasks.Config(
            task="forecast",
            data=tasks.Dataset(
                uri="m", target="sales", time="day", group="store", horizon=3
            ),
            validation=tasks.Validation(
                strategy="rolling", seed=1, folds=folds
            ),
        )

    def test_a_full_backtest_says_it_is_complete(self):
        report = forecasting.Backtest.roll(
            self.line(), 2, [families.Seasonal()], count=3
        )
        assert report.planned == 3
        assert report.halted is None
        assert report.complete()
        record = json.loads(report.serialize())
        assert record["complete"] is True
        assert record["planned"] == 3
        assert record["halted"] is None

    def test_the_check_runs_before_every_origin_with_the_seconds_so_far(self):
        seen = []

        def check(seconds):
            seen.append(tuple(seconds))

        forecasting.Backtest.roll(
            self.line(), 2, [families.Seasonal()], count=3, check=check
        )
        assert [len(entry) for entry in seen] == [0, 1, 2]
        assert all(value >= 0.0 for value in seen[-1])

    def test_a_backtest_stopped_midway_is_recorded_as_partial(self):
        def check(seconds):
            return "out of time" if len(seconds) == 2 else None

        report = forecasting.Backtest.roll(
            self.line(), 2, [families.Seasonal()], count=4, check=check
        )
        full = forecasting.Backtest.roll(
            self.line(), 2, [families.Seasonal()], count=4
        )
        assert report.origins == full.origins[:2]
        assert report.planned == 4
        assert report.halted == "out of time"
        assert not report.complete()
        assert report.counts == (2, 2)
        record = json.loads(report.serialize())
        assert record["complete"] is False
        assert len(record["origins"]) == 2

    def test_a_backtest_stopped_before_any_origin_claims_nothing(self):
        report = forecasting.Backtest.roll(
            self.line(),
            2,
            [families.Seasonal(), families.Smoothing()],
            count=3,
            check=lambda seconds: "no time",
        )
        assert report.origins == ()
        assert report.planned == 3
        assert report.halted == "no time"
        assert not report.complete()
        assert report.best() is None
        assert report.counts == (0, 0)
        assert all(math.isnan(score.overall) for score in report.scores)
        assert all(score.pvalue is None for score in report.scores)
        record = json.loads(report.serialize())
        assert record["best"] is None
        assert record["complete"] is False

    def test_a_spent_budget_stops_the_run_backtest_before_any_refit(self):
        # A one-second budget started a minute ago has nothing left.
        governor = limits.Governor(tasks.Resources(budget=1), 0.0)
        report = forecasting.Backtest.run(
            self.configured(5), self.stores(), self.pace(governor, 0.0)
        )
        assert report.origins == ()
        assert report.planned == 5
        assert "remain before the run's end" in report.halted
        assert not report.complete()

    def test_a_generous_budget_runs_every_origin(self):
        governor = limits.Governor(tasks.Resources(budget=3600))
        report = forecasting.Backtest.run(
            self.configured(3), self.stores(), self.pace(governor, 0.0)
        )
        assert len(report.origins) == 3
        assert report.complete()

    def test_the_pace_estimates_the_next_origin_from_the_slowest_one(self):
        governor = limits.Governor(tasks.Resources(budget=100))
        check = self.pace(governor, 0.0)
        assert check(()) is None
        left = governor.left("finish")
        # Kept for later work: an origin that fits alone is refused.
        assert self.pace(governor, left + 1.0)(()) is not None
        slow = left / cost.FIT_MARGIN + 1.0
        assert check((0.1, slow)) is not None
        assert check((0.1, 0.2)) is None
