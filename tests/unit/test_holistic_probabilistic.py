"""Tests that every probe reading class probabilities refuses without them.

A classifier with `predict` but no `predict_proba` must give an
unassessable verdict that names the missing probabilities, never an
AttributeError, for every registered `probe.Probabilistic` subclass that
covers a classification task.
"""

import pytest

from scmle.contracts import tasks
from scmle.evaluation.calibration import groups
from scmle.evaluation.calibration import selective
from scmle.evaluation.calibration import sweep
from scmle.evaluation.holistic import probe
from scmle.evaluation.stress import novelty
from tests import planted

LOADED = (groups, selective, sweep, novelty)
KINDS = sorted(
    {
        member
        for members in probe.Probe.registry.values()
        for member in members
        if issubclass(member, probe.Probabilistic)
        and member.tasks & {tasks.Task.BINARY, tasks.Task.MULTICLASS}
    },
    key=lambda kind: kind.name,
)


class Labels:
    """A fitted classifier that gives labels only.

    Attributes:
        base: The fitted classifier.
        classes_: Its classes.
    """

    def __init__(self, base):
        """Wraps a fitted classifier."""
        self.base = base
        self.classes_ = base.classes_

    def predict(self, features):
        """The base model's labels."""
        return self.base.predict(features)


class TestProbabilistic:
    def test_the_probability_probes_are_covered(self):
        assert all(LOADED)
        names = {kind.__name__ for kind in KINDS}
        expected = {"Sweep", "Classwise", "Bands", "Decomposition", "Kernel"}
        expected |= {"Calibrated", "Selective", "Estimate", "Drifting"}
        expected |= {"Marginal", "Groupwise"}
        assert expected <= names

    @pytest.mark.parametrize("kind", KINDS, ids=lambda kind: kind.name)
    def test_classifier_without_probabilities_is_refused(self, kind):
        binary = tasks.Task.BINARY in kind.tasks
        problem = (
            planted.Planted.binary() if binary else planted.Planted.multiclass()
        )
        inputs = problem.inputs(estimator=Labels(problem.estimator))
        report = kind().compute(inputs)
        assert report["status"] == "unassessable"
        assert "probabilities" in report["reason"]
