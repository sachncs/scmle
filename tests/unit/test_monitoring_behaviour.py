"""Each task's monitoring behaviour is registered once and found by task."""

import numpy
import pytest

from scmle.contracts import tasks
from scmle.evaluation import replay
from scmle.monitoring import behaviour


class Model:
    """A model with fixed predictions and two-column probabilities."""

    def predict(self, data):
        return numpy.array([0, 1, 1])

    def predict_proba(self, data):
        return numpy.array([[0.8, 0.2], [0.3, 0.7], [0.4, 0.6]])


class TestMonitoringBehaviour:
    """The monitoring behaviour tests."""

    @pytest.mark.parametrize(
        ("task", "kind"),
        [
            (tasks.Task.BINARY, behaviour.Binary),
            (tasks.Task.MULTICLASS, behaviour.Multiclass),
            (tasks.Task.REGRESSION, behaviour.Regression),
            (tasks.Task.RANKING, behaviour.Behaviour),
        ],
    )
    def test_a_task_finds_its_registered_behaviour(self, task, kind):
        assert type(behaviour.Behaviour.of(task.value)) is kind
        assert type(behaviour.Behaviour.of(task)) is kind

    def test_only_a_binary_task_reads_the_positive_class_probability(self):
        model = Model()
        binary = behaviour.Behaviour.of(tasks.Task.BINARY)
        assert binary.score(model, None).tolist() == [0.2, 0.7, 0.6]
        assert binary.output(model, None).tolist() == [0.2, 0.7, 0.6]
        assert binary.positive(numpy.array(["no", "yes"])) == "yes"
        assert binary.positive(None) is None
        other = behaviour.Behaviour.of(tasks.Task.MULTICLASS)
        assert other.score(model, None) is None
        assert other.output(model, None).tolist() == [0, 1, 1]
        assert other.positive(numpy.array(["no", "yes"])) is None

    def test_classifiers_replay_probabilities_and_others_values(self):
        predictions = numpy.array([0, 1])
        probabilities = numpy.array([[0.9, 0.1], [0.2, 0.8]])
        for task in (tasks.Task.BINARY, tasks.Task.MULTICLASS):
            stand = behaviour.Behaviour.of(task).stand(
                predictions, probabilities, numpy.array([0, 1])
            )
            assert isinstance(stand, replay.Predictions)
        stand = behaviour.Behaviour.of(tasks.Task.REGRESSION).stand(
            predictions, None, None
        )
        assert isinstance(stand, replay.Replayed)

    def test_regression_disagrees_only_beyond_a_tenth_of_the_spread(self):
        served = numpy.array([0.0, 10.0, 20.0, 30.0])
        near = served + 0.1 * float(numpy.std(served)) * 0.9
        far = served + 0.1 * float(numpy.std(served)) * 1.1
        regression = behaviour.Behaviour.of(tasks.Task.REGRESSION)
        assert regression.disagree(served, near) == 0.0
        assert regression.disagree(served, far) == 1.0
        flat = numpy.zeros(4)
        assert regression.disagree(flat, flat + 1e-12) == 0.0
        assert regression.disagree(flat, flat + 1e-6) == 1.0
        exact = behaviour.Behaviour.of(tasks.Task.BINARY)
        assert exact.disagree(numpy.array([0, 1]), numpy.array([0, 0])) == 0.5
