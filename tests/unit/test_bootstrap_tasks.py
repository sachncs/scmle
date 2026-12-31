"""The bootstrap interval resamples every task type (claim C3).

The C3 pilots found every survival, ranking, uplift, multilabel,
multioutput and forecast metric failing inside the bootstrap: the replay of
cached predictions lacked the role attributes the scorers read
(`event_column`, `query_column`, ...), lacked `predict_survival`, and could
not hold two-dimensional predictions.
"""

import numpy
import pandas
import pytest

from benchmarks.evidence import coverage
from benchmarks.evidence.calibration import targets
from scmle.contracts import errors
from scmle.contracts import tasks
from scmle.evaluation import bootstrap
from scmle.evaluation import caching
from scmle.evaluation import diagnostics
from scmle.evaluation import influence
from scmle.evaluation import metrics
from tests.unit import test_diagnostics

# Resamples of the end-to-end checks: the diagnostic's own floor, enough
# for an interval and a fifth of the cost of the default 2,000.
FEW = 200


class TestBootstrapTasks:
    """The bootstrap tasks tests."""

    @staticmethod
    def build(task: tasks.Task, name: str, seed: int = 0) -> diagnostics.Input:
        """The inputs of `targets.measure` for one task and metric."""
        rng = numpy.random.default_rng(seed)
        features, target = targets.simulate(task, rng, coverage.TEST_ROWS)
        return diagnostics.Input(
            estimator=targets.Predictor(task),
            features=features,
            target=target,
            task=task,
            metric=metrics.CATALOG.resolve(name, task),
            plan=targets.plan(task),
            seed=seed,
            groups=(
                features[targets.QUERY] if task is tasks.Task.RANKING else None
            ),
            temporal=task is tasks.Task.FORECAST,
        )

    @pytest.mark.parametrize(("task", "name"), targets.METRICS)
    def test_every_task_metric_gets_an_interval(
        self, task: tasks.Task, name: str
    ) -> None:
        inputs = self.build(task, name)
        diagnostic = bootstrap.Uncertainty()
        diagnostic.resamples = FEW

        report = diagnostic.compute(inputs)

        expected = inputs.metric.score(
            inputs.estimator, inputs.features, inputs.target, None
        )
        assert report["estimate"] == pytest.approx(expected)
        assert report["resampling_unit"] == targets.unit(task)
        assert report["dropped"] == 0
        low, high = report["ci_95"]
        assert low <= high

    @pytest.mark.parametrize(
        "task", [tasks.Task.MULTILABEL, tasks.Task.FORECAST]
    )
    def test_the_cache_replays_two_dimensional_predictions(
        self,
        task: tasks.Task,
    ) -> None:
        inputs = self.build(task, metrics.CATALOG.resolve(None, task).name)
        cache = caching.Cache(inputs.estimator, inputs.features)
        subset = inputs.features.iloc[[5, 1, 5, 0]]

        numpy.testing.assert_array_equal(
            cache.predict(subset), inputs.estimator.predict(subset)
        )
        assert cache.target_columns == targets.TARGETS

    def test_the_cache_replays_survival_at_any_times(self) -> None:
        inputs = self.build(tasks.Task.SURVIVAL, "ibs")
        cache = caching.Cache(inputs.estimator, inputs.features)
        subset = inputs.features.iloc[[7, 3, 7, 7, 0]]
        times = numpy.array([0.1, 0.35, 2.0])

        numpy.testing.assert_allclose(
            cache.predict_survival(subset, times),
            inputs.estimator.predict_survival(subset, times),
        )
        assert cache.event_column == targets.EVENT

    def test_the_cache_copies_only_the_roles_the_model_has(self) -> None:
        inputs = self.build(tasks.Task.UPLIFT, "qini")
        cache = caching.Cache(inputs.estimator, inputs.features)
        assert cache.treatment_column == targets.TREATMENT
        assert not hasattr(cache, "event_column")

        plain = test_diagnostics.Diagnostics.make_inputs(tasks.Task.REGRESSION)
        bare = caching.Cache(plain.estimator, plain.features)
        assert not any(hasattr(bare, role) for role in caching.ROLES)
        with pytest.raises(errors.ArtifactError, match="no survival"):
            bare.predict_survival(plain.features, numpy.array([1.0]))

    def test_each_drawn_copy_of_a_query_is_its_own_query(self) -> None:
        inputs = self.build(tasks.Task.RANKING, "ndcg")
        features = inputs.features
        first = features.index[features[targets.QUERY] == 0]
        # Query 0 drawn twice: two copies, one unit each.
        picked = numpy.concatenate([first, first])
        units = numpy.repeat([0, 1], len(first))

        frame = influence.Queries.separate(
            features.iloc[picked], targets.QUERY, units
        )

        assert frame[targets.QUERY].nunique() == 2
        alone = inputs.metric.score(
            inputs.estimator,
            features.iloc[first],
            inputs.target.iloc[first],
            None,
        )
        twice = inputs.metric.score(
            inputs.estimator, frame, inputs.target.iloc[picked], None
        )
        assert twice == pytest.approx(alone)

    def test_align_keeps_the_role_columns_the_scorers_read(self) -> None:
        inputs = self.build(tasks.Task.MULTIOUTPUT, "r2_mean")

        sample = bootstrap.Sample.align(inputs)
        cache, features, target, groups = (
            sample.cache,
            sample.features,
            sample.target,
            sample.groups,
        )

        assert targets.SECOND in features.columns
        assert list(features.index) == list(range(len(target)))
        assert groups is None and cache.predictions.shape == (len(target), 2)

    def test_the_frame_keeps_rows_without_role_columns(self) -> None:
        frame = pandas.DataFrame({"x": [1.0, 2.0]})
        assert influence.Queries.separate(frame, None, numpy.arange(2)) is frame
