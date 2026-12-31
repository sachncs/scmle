"""The `scmle backtest` command: rolling-origin evaluation from a data file."""

import argparse
import json

import numpy
import pandas
import pytest

from scmle.cli import training
from scmle.contracts import errors


class TestBacktestCli:
    """The backtest cli tests."""

    @staticmethod
    def stores(days=60, seed=0):
        """Three weekly-seasonal daily stores written as a long table."""
        rng = numpy.random.default_rng(seed)
        steps = numpy.arange(days)
        return pandas.DataFrame(
            {
                "store": numpy.repeat(["s0", "s1", "s2"], days),
                "day": numpy.tile(
                    pandas.date_range("2024-01-01", periods=days), 3
                ).astype(str),
                "sales": numpy.tile(10 + numpy.sin(2 * numpy.pi * steps / 7), 3)
                + rng.normal(0.0, 0.1, 3 * days),
            }
        )

    @staticmethod
    def invoke(tmp_path, days, *options):
        """Writes the stores to a CSV and runs the command on it."""
        source = tmp_path / "stores.csv"
        TestBacktestCli.stores(days).to_csv(source, index=False)
        parser = argparse.ArgumentParser()
        step = training.Backtest()
        step.configure(parser)
        arguments = parser.parse_args(
            [
                str(source),
                "--target",
                "sales",
                "--time",
                "day",
                "--group",
                "store",
                "--horizon",
                "4",
                *options,
            ]
        )
        return step.execute(arguments)

    def test_the_command_backtests_every_family_and_writes_the_report(
        self, tmp_path
    ):
        output = tmp_path / "backtest.json"
        status = self.invoke(
            tmp_path, 60, "--period", "7", "--output", str(output)
        )
        assert status == 0
        report = json.loads(output.read_text(encoding="utf-8"))
        assert report["horizon"] == 4
        assert report["entities"] == 3
        assert len(report["origins"]) == 5
        assert [s["name"] for s in report["scores"]] == [
            "seasonal_naive",
            "exponential_smoothing",
            "lag_boosting",
        ]
        assert report["best"] in {s["name"] for s in report["scores"]}

    def test_too_many_origins_for_the_panel_are_blocked(self, tmp_path):
        with pytest.raises(errors.BlockedError, match="time points"):
            self.invoke(tmp_path, 60, "--folds", "20")

    def test_a_family_that_cannot_learn_before_an_origin_is_blocked(
        self, tmp_path
    ):
        with pytest.raises(errors.BlockedError, match="at origin"):
            self.invoke(tmp_path, 60, "--rolling-horizon", "36")

    def test_the_command_is_named_backtest(self):
        assert training.Backtest.name == "backtest"
