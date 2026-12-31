"""Trials spread over a multi-node Ray cluster give single-node results."""

import dataclasses
import importlib.util
import os
import pathlib
import signal
import sys

import pytest
import support

import scmle.models.registry
from scmle.runtime import ray_backend

if importlib.util.find_spec("ray") is not None:
    import ray.cloudpickle

    # Workers cannot import this test module, so ship its functions by value.
    ray.cloudpickle.register_pickle_by_value(sys.modules[__name__])

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("ray") is None, reason="ray is not installed"
)


class TestRayCluster:
    """The ray cluster tests."""

    @staticmethod
    def square(value):
        return value * value

    @staticmethod
    def die_on_three(value):
        if value == 3:
            os.kill(os.getpid(), signal.SIGKILL)  # The worker vanishes.
        return value * 10

    @pytest.fixture(scope="module")
    def cluster(self):
        """Two Ray nodes on this machine, joined through one head."""
        import ray
        from ray.cluster_utils import Cluster

        if ray.is_initialized():
            ray.shutdown()
        tests_dir = str(pathlib.Path(__file__).resolve().parent.parent)
        os.environ["PYTHONPATH"] = os.pathsep.join(
            [tests_dir, os.environ.get("PYTHONPATH", "")]
        )
        fake = Cluster(
            initialize_head=True,
            head_node_args={"num_cpus": 1, "include_dashboard": False},
        )
        fake.add_node(num_cpus=1)
        yield fake
        ray.shutdown()
        fake.shutdown()

    @pytest.fixture
    def backend(self, cluster):
        import ray

        if ray.is_initialized():
            ray.shutdown()
        return ray_backend.Remote(2, address=cluster.address)

    def test_tasks_run_on_every_node_and_come_back_in_order(
        self, backend, cluster
    ):
        import ray

        assert len([n for n in ray.nodes() if n["Alive"]]) == 2

        assert backend.map(self.square, [1, 2, 3, 4, 5, 6]) == [
            1,
            4,
            9,
            16,
            25,
            36,
        ]

    def test_a_lost_worker_becomes_a_failed_item_not_a_dead_run(self, backend):
        seen = []

        def lost(item, error):
            seen.append((item, type(error).__name__))
            return -1

        outputs = backend.map(self.die_on_three, [1, 2, 3, 4], on_failure=lost)

        assert outputs == [10, 20, -1, 40]
        assert seen and seen[0][0] == 3

    def test_without_a_failure_handler_the_error_surfaces(self, backend):
        import ray

        with pytest.raises(ray.exceptions.RayError):
            backend.map(self.die_on_three, [3])

    def test_a_multi_node_run_reproduces_the_single_node_trials(
        self, binary_frame, tmp_path, cluster
    ):
        import ray

        if ray.is_initialized():
            ray.shutdown()
        local = support.make_project(
            binary_frame, "y", budget=300, directory=tmp_path / "local"
        ).run()
        spread = support.make_project(
            binary_frame,
            "y",
            budget=300,
            directory=tmp_path / "ray",
            executor="ray",
            address=cluster.address,
            workers=2,
        ).run()

        def scores(result):
            return {
                (t.model, t.strategy): t.folds for t in result.trials if t.folds
            }

        assert scores(local) == pytest.approx(scores(spread))
        assert local.model == spread.model
        assert local.evaluation["backend"] == "sequential"
        assert spread.evaluation["backend"] == "ray"

    def test_a_trial_past_the_memory_limit_is_killed_on_a_ray_worker(
        self, binary_frame, tmp_path, cluster
    ):
        import ray

        if ray.is_initialized():
            ray.shutdown()
        project = support.make_project(
            binary_frame,
            "y",
            budget=300,
            directory=tmp_path,
            executor="ray",
            address=cluster.address,
            workers=2,
            limit=1.0,
            enforcement="hard",
        )
        registry = scmle.models.registry.Catalog.stock()
        registry.register(support.HungryAdapter())
        project.orchestrator.registry = registry
        plan = dataclasses.replace(
            project.plan(), candidates=("dummy", "hungry")
        )

        result = project.run(plan)

        hungry = [t for t in result.trials if t.model == "hungry"]
        assert hungry and hungry[0].status == "failed"
        assert "memory limit" in hungry[0].error
        assert result.state == "COMPLETED" and result.model == "dummy"
