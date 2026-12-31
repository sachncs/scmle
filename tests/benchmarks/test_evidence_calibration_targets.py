"""The C3 bootstrap worlds of groups, blocks and the tasks beyond tables."""

from typing import Any

import numpy
import pytest
import sklearn

from benchmarks.evidence import calibration
from benchmarks.evidence import coverage
from benchmarks.evidence.calibration import resampling
from benchmarks.evidence.calibration import targets
from scmle.contracts import errors
from scmle.contracts import tasks
from scmle.evaluation import bootstrap
from scmle.evaluation import concordance
from scmle.evaluation import metrics
from scmle.pipeline import suite

# Rows of the Monte Carlo checks of the world shares below. A share near
# 0.25 to 0.4 has standard error under 0.005 at this many rows; each
# tolerance is several of them, so a correct world fails with chance below
# 1e-4.
DRAWS = 40_000
SHARE_TOLERANCE = 0.03


class TestEvidenceCalibrationTargets:
    """The evidence calibration targets tests."""

    @pytest.mark.parametrize(
        "world", ["regression_groups", "multiclass_groups", "binary_groups"]
    )
    def test_a_grouped_world_draws_whole_entities(self, world: str) -> None:
        rng = numpy.random.default_rng(0)
        features, target, groups = resampling.simulate(
            world, rng, coverage.TEST_ROWS
        )
        assert groups is not None
        assert len(features) == len(target) == len(groups) == coverage.TEST_ROWS
        assert set(groups.value_counts()) == {coverage.GROUP_ROWS}
        assert groups.nunique() == coverage.GROUPS

    def test_entity_intercepts_correlate_the_rows_of_an_entity(self) -> None:
        rng = numpy.random.default_rng(1)
        features, target, groups = resampling.simulate(
            "regression_groups", rng, DRAWS
        )
        weights = numpy.linspace(1.0, 0.2, coverage.FEATURES)
        assert groups is not None
        residual = target - features.to_numpy() @ weights
        means = residual.groupby(groups.to_numpy()).mean()
        # The variance of an entity mean is GROUP_SPREAD^2 + NOISE^2 / GROUP_ROWS.
        expected = (
            coverage.GROUP_SPREAD**2 + coverage.NOISE**2 / coverage.GROUP_ROWS
        )
        assert float(means.var()) == pytest.approx(expected, rel=0.1)

    def test_the_temporal_multiclass_world_has_every_class(self) -> None:
        rng = numpy.random.default_rng(2)
        ignored, target, groups = resampling.simulate(
            "temporal_multiclass", rng, DRAWS
        )
        assert groups is None
        shares = numpy.bincount(target) / DRAWS
        assert len(shares) == resampling.LOADINGS.shape[1]
        assert float(numpy.min(shares)) > 0.2

    @pytest.mark.parametrize(
        "name",
        [
            "bootstrap.regression_groups.rmse",
            "bootstrap.binary_groups.f1",
            "bootstrap.multiclass_groups.log_loss",
            "bootstrap.temporal_multiclass.accuracy",
            "bootstrap.ordinal.qwk",
        ],
    )
    def test_a_new_bootstrap_world_reports_its_coverage(
        self, name: str
    ) -> None:
        before = sklearn.get_config()
        found = calibration.run(name, 0)
        assert set(found) == {"covered"}, found
        assert found["covered"] in (0.0, 1.0)
        assert sklearn.get_config() == before

    def test_a_grouped_trial_that_resamples_rows_stops_the_measurement(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        def compute(self: Any, inputs: Any) -> dict[str, Any]:
            return {"ci_95": [0.0, 1.0], "resampling_unit": "rows"}

        monkeypatch.setattr(bootstrap.Uncertainty, "compute", compute)
        rng = numpy.random.default_rng(0)
        with pytest.raises(errors.BlockedError, match="groups"):
            resampling.measure(rng, "regression_groups", "mae")

    def test_a_product_failure_in_the_suite_is_recorded_as_a_refusal(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        def compute(self: Any, inputs: Any) -> dict[str, Any]:
            raise AttributeError("no event column")

        monkeypatch.setattr(bootstrap.Uncertainty, "compute", compute)
        found = calibration.run("bootstrap.survival.c_index", 0)
        assert found == {"error": f"AttributeError: {suite.WITHHELD}"}

    @pytest.mark.parametrize(
        ("task", "unit"),
        [
            (tasks.Task.RANKING, "rows"),
            (tasks.Task.FORECAST, "rows"),
            (tasks.Task.SURVIVAL, "blocks"),
        ],
    )
    def test_a_task_trial_on_another_unit_stops_the_measurement(
        self, monkeypatch: pytest.MonkeyPatch, task: tasks.Task, unit: str
    ) -> None:
        def compute(self: Any, inputs: Any) -> dict[str, Any]:
            return {"ci_95": [0.0, 1.0], "resampling_unit": unit}

        monkeypatch.setattr(bootstrap.Uncertainty, "compute", compute)
        name = next(n for t, n in targets.METRICS if t is task)
        with pytest.raises(errors.BlockedError, match=targets.unit(task)):
            targets.measure(numpy.random.default_rng(0), task, name)

    @pytest.mark.parametrize("task", targets.TASKS)
    def test_each_task_world_scores_its_predictor_on_fresh_rows(
        self,
        task: tasks.Task,
    ) -> None:
        rng = numpy.random.default_rng(3)
        features, target = targets.simulate(task, rng, coverage.TEST_ROWS)
        assert len(features) == len(target) == coverage.TEST_ROWS
        model = targets.Predictor(task)
        for name in (n for t, n in targets.METRICS if t is task):
            metric = metrics.CATALOG.resolve(name, task)
            value = metric.score(model, features, target, None)
            assert numpy.isfinite(value), (task, name)

    def test_the_truth_is_the_chunk_mean_of_the_metric(self) -> None:
        task = tasks.Task.ORDINAL
        metric = metrics.CATALOG.resolve("accuracy_levels", task)
        found = targets.truth(task, metric, numpy.random.default_rng(4))
        rng = numpy.random.default_rng(4)
        model = targets.Predictor(task)
        values = []
        for ignored in range(targets.CHUNKS):
            features, target = targets.simulate(
                task, rng, concordance.MAX_CONCORDANCE_ROWS
            )
            values.append(float((model.predict(features) == target).mean()))
        assert found == pytest.approx(numpy.mean(values))
        assert (
            targets.CHUNKS * concordance.MAX_CONCORDANCE_ROWS
            == coverage.FRESH_ROWS
        )

    def test_the_world_shares_are_the_stated_ones(self) -> None:
        rng = numpy.random.default_rng(5)
        features, ignored = targets.simulate(tasks.Task.SURVIVAL, rng, DRAWS)
        assert 1 - features[targets.EVENT].mean() == pytest.approx(
            0.38, abs=SHARE_TOLERANCE
        )
        ignored, levels = targets.simulate(tasks.Task.ORDINAL, rng, DRAWS)
        shares = numpy.bincount(levels, minlength=targets.LEVELS) / DRAWS
        assert shares == pytest.approx(
            [0.25] * targets.LEVELS, abs=SHARE_TOLERANCE
        )
        ignored, grades = targets.simulate(tasks.Task.RANKING, rng, DRAWS)
        shares = numpy.bincount(grades) / DRAWS
        assert shares == pytest.approx([0.4, 0.4, 0.2], abs=SHARE_TOLERANCE)

    def test_the_forecast_targets_are_the_next_values_of_the_series(
        self,
    ) -> None:
        rng = numpy.random.default_rng(6)
        features, target = targets.simulate(tasks.Task.FORECAST, rng, 50)
        value = features[targets.VALUE].to_numpy()
        assert numpy.allclose(target.to_numpy()[:-1], value[1:])
        assert numpy.allclose(
            features[targets.SECOND].to_numpy()[:-1], target[1:]
        )

    def test_the_trimmed_sequential_scenario_runs_the_crump_rule(self) -> None:
        found = calibration.run("sequential.trimmed", 37)
        assert set(found) == {"covered"}, found
