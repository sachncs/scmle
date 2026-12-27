"""The cache class scikit-learn scores each task's model as."""

from sklearn import base

from scmle.contracts import tasks
from scmle.evaluation import caching


def test_regression_is_replayed_as_a_regressor():
    found = caching.Cache.of(tasks.Task.REGRESSION)

    assert found is caching.Regressor
    assert base.is_regressor(found.__new__(found))


def test_every_other_task_is_replayed_as_a_classifier():
    for task in tasks.Task:
        if task is not tasks.Task.REGRESSION:
            found = caching.Cache.of(task)
            assert found is caching.Replay
            assert base.is_classifier(found.__new__(found))
