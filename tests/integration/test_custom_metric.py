"""User-defined metrics drive search, selection and reporting."""

import metric_functions
import pytest
import support

from scmle.contracts import errors
from scmle.contracts import tasks
from scmle.evaluation import metrics
import scmle.evaluation.metrics


class TestCustomMetric:
    """The custom metric tests."""

    @pytest.fixture
    def registered(self):
        metric = scmle.evaluation.metrics.CATALOG.enrol(
            "business_cost",
            metric_functions.business_cost,
            maximize=False,
            kinds=(tasks.Task.BINARY,),
        )
        yield metric
        metrics.CATALOG.unregister("business_cost")

    def test_a_custom_cost_metric_is_optimised_and_reported(
        self, registered, binary_frame, tmp_path
    ):
        result = support.make_project(
            binary_frame,
            "y",
            metric="business_cost",
            budget=300,
            directory=tmp_path,
        ).run()

        assert result.evaluation["metric"] == "business_cost"
        assert result.evaluation["direction"] == "lower"
        assert "business_cost" in result.evaluation["metrics"]
        board = result.leaderboard()
        best = board[board["status"] == "ok"]["score"]
        assert best.iloc[0] == best.min()

    def test_registering_twice_needs_replace_and_unknown_tasks_are_rejected(
        self,
        registered,
    ):
        with pytest.raises(errors.ConfigError, match="already exists"):
            scmle.evaluation.metrics.CATALOG.enrol(
                "business_cost", metric_functions.business_cost, False
            )
        scmle.evaluation.metrics.CATALOG.enrol(
            "business_cost",
            metric_functions.business_cost,
            False,
            kinds=(tasks.Task.BINARY,),
            replace=True,
        )
        with pytest.raises(errors.ConfigError, match="not defined"):
            metrics.CATALOG.resolve("business_cost", tasks.Task.REGRESSION)

    def test_a_regression_metric_can_be_user_defined(self, tmp_path):
        import numpy
        import pandas

        rng = numpy.random.default_rng(2)
        frame = pandas.DataFrame({"x": rng.uniform(1, 5, 400)})
        frame["y"] = 3 * frame.x + rng.normal(0, 0.3, 400)
        scmle.evaluation.metrics.CATALOG.enrol(
            "mape",
            metric_functions.mean_absolute_percentage,
            maximize=False,
            kinds=(tasks.Task.REGRESSION,),
        )
        try:
            result = support.make_project(
                frame, "y", metric="mape", budget=300, directory=tmp_path
            ).run()
        finally:
            metrics.CATALOG.unregister("mape")

        assert result.evaluation["metrics"]["mape"] < 0.2
