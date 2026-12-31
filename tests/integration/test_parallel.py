"""Parallel trial execution."""

import pytest
import support

import scmle.api.project
from scmle.contracts import errors
from scmle.contracts import tasks
from scmle.runtime import scheduler


class TestParallel:
    """The parallel tests."""

    @staticmethod
    def square(value):
        return value * value

    def test_backends_preserve_order_and_results(self):
        items = list(range(10))
        assert scheduler.Serial().map(self.square, items) == [
            i * i for i in items
        ]
        assert scheduler.Pool(2).map(self.square, items) == [
            i * i for i in items
        ]
        assert scheduler.Pool(2).map(self.square, [3]) == [9]
        assert scheduler.Pool(2).map(self.square, []) == []

    def test_backend_factory_and_validation(self):
        assert isinstance(scheduler.Executor.select(1), scheduler.Serial)
        pool = scheduler.Executor.select(3)
        assert isinstance(pool, scheduler.Pool) and pool.workers == 3
        with pytest.raises(errors.ConfigError):
            scheduler.Pool(1)

    def test_parallel_run_matches_sequential_run(self, binary_frame, tmp_path):
        search = tasks.Search(leaders=1, configurations=4)

        def run(workers):
            return support.make_project(
                binary_frame,
                "y",
                budget=300,
                workers=workers,
                search=search,
                directory=tmp_path / f"w{workers}",
            ).run()

        sequential, parallel = run(1), run(2)
        assert [t.identifier for t in sequential.trials] == [
            t.identifier for t in parallel.trials
        ]
        assert [t.params for t in sequential.trials] == [
            t.params for t in parallel.trials
        ]
        for a, b in zip(sequential.trials, parallel.trials, strict=True):
            assert a.status == b.status
            assert a.score == pytest.approx(b.score, nan_ok=True)
        assert sequential.model == parallel.model
        assert (
            sequential.evaluation["selected"]["params"]
            == parallel.evaluation["selected"]["params"]
        )
        assert sequential.evaluation["metrics"] == pytest.approx(
            parallel.evaluation["metrics"]
        )

    def test_workers_participate_in_the_config_hash(self, binary_frame):
        one = scmle.api.project.Project(
            data=binary_frame, target="y"
        ).spec.digest()
        two = scmle.api.project.Project(
            data=binary_frame, target="y", workers=2
        ).spec.digest()
        assert one != two
