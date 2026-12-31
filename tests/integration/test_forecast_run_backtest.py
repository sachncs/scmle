"""A forecasting run backtests the forecast families from rolling origins.

`scmle backtest` and `Project.run` with task forecast report the same
rolling-origin comparison (`scmle.evaluation.forecasting.Backtest.run`), and
a run on a panel too short for it is blocked by the same gates
(`forecast.origins`, `forecast.gather`).
"""

import json

import numpy
import pandas
import pytest
import support

from scmle.assurance.custody import journal
from scmle.contracts import errors
from scmle.contracts import tasks
from scmle.evaluation import forecasting

HORIZON = 4
PERIOD = 7
FOLDS = 3


class TestForecastRunBacktest:
    """The forecast run backtest tests."""

    @staticmethod
    def series(rows, seed=0):
        rng = numpy.random.default_rng(seed)
        steps = numpy.arange(rows)
        value = (
            20
            + 0.03 * steps
            + 4 * numpy.sin(2 * numpy.pi * steps / PERIOD)
            + rng.normal(0, 0.4, rows)
        )
        return pandas.DataFrame(
            {
                "date": pandas.date_range("2022-01-01", periods=rows, freq="D"),
                "sales": value,
            }
        )

    @staticmethod
    def project(tmp_path, frame, **kwargs):
        kwargs.setdefault("folds", FOLDS)
        return support.make_project(
            frame,
            "sales",
            task="forecast",
            horizon=HORIZON,
            timestamp="date",
            period=PERIOD,
            budget=300,
            directory=tmp_path,
            **kwargs,
        )

    @pytest.fixture(scope="module")
    def result(self, tmp_path_factory):
        return self.project(
            tmp_path_factory.mktemp("rolling"), self.series(400)
        ).run()

    def test_a_run_reports_the_rolling_origin_backtest_of_the_families(
        self, result
    ):
        rolling = result.evaluation["rolling"]

        assert rolling["horizon"] == HORIZON
        assert len(rolling["origins"]) == FOLDS
        assert [s["name"] for s in rolling["scores"]] == [
            "seasonal_naive",
            "exponential_smoothing",
            "lag_boosting",
        ]
        assert rolling["baseline"] == "seasonal_naive"
        for score in rolling["scores"]:
            assert len(score["mae"]) == HORIZON
            assert len(score["mase"]) == HORIZON
        assert rolling["best"] in {s["name"] for s in rolling["scores"]}

    def test_the_run_and_the_backtest_command_agree(self, result):
        spec = tasks.Config(
            data=tasks.Dataset(
                uri="memory",
                target="sales",
                time="date",
                horizon=HORIZON,
                period=PERIOD,
            ),
            validation=tasks.Validation(folds=FOLDS),
            task="forecast",
        )
        alone = json.loads(
            forecasting.Backtest.run(spec, self.series(400)).serialize()
        )

        assert result.evaluation["rolling"] == alone

    def test_the_backtest_is_written_with_the_run(self, result):
        stored = json.loads((result.directory / "evaluation.json").read_text())
        path = result.directory / "diagnostics" / "rolling_backtest.json"

        assert stored["rolling"] == result.evaluation["rolling"]
        assert json.loads(path.read_text()) == result.evaluation["rolling"]

    @staticmethod
    def opened(directory):
        """The custody entries under a folder that record the test set opened."""
        kinds = []
        for path in directory.rglob(f"{journal.FOLDER}/*.jsonl"):
            kinds.extend(
                json.loads(line)["kind"]
                for line in path.read_text(encoding="utf-8").splitlines()
            )
        return [kind for kind in kinds if kind == "opened"]

    def test_a_panel_too_short_for_the_origins_blocks_the_run(self, tmp_path):
        # 15 origins 4 apart with a horizon of 4 need 4 + 14 * 4 + 2 = 62 time
        # points; the panel has 60.
        with pytest.raises(errors.BlockedError, match="origins 4 apart"):
            self.project(tmp_path, self.series(60), folds=15).run()

        assert self.opened(tmp_path) == []

    def test_a_family_that_cannot_learn_before_an_origin_blocks_the_run(
        self, tmp_path
    ):
        # 14 origins need 58 of the 60 time points, so the oldest leaves the
        # boosted family 3 rows, below the 40 of two leaves.
        with pytest.raises(
            errors.BlockedError, match=r"at origin .*lag_boosting"
        ):
            self.project(tmp_path, self.series(60), folds=14).run()

        assert self.opened(tmp_path) == []

    def test_a_completed_run_records_the_test_set_opened_once(self, result):
        # The check above is only meaningful if a run that does open the test
        # set leaves an `opened` entry where `opened` looks.
        assert self.opened(result.directory.parent) != []
