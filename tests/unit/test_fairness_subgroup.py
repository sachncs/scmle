"""Tests for C12, AIF360's GerryFair rich-subgroup audit.

The planted defect is the catalogue's: labels independent of everything,
and a classifier whose false positive rate is 0.25 higher on the subgroup
{0.7 a1 - 0.7 a2 > 0.2} of two continuous sensitive columns. Its gamma
must clear the permutation null on every seed; the clean twin (the same
rate everywhere) passes.
"""

import dataclasses
import itertools

import numpy
import pandas

from scmle.contracts import data
from scmle.contracts import tasks
from scmle.evaluation import diagnostics
from scmle.evaluation import metrics
from scmle.evaluation.fairness import subgroup
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict


class Raised:
    """A fitted classifier that says yes more often inside a subgroup.

    Attributes:
        lift: Added to the positive rate inside the subgroup.
        classes_: The classes, 0 and 1.
    """

    def __init__(self, lift):
        """Sets the lift (0 for the clean twin)."""
        self.lift = lift
        self.classes_ = numpy.array([0, 1])

    def predict(self, features):
        """Positive when the row's uniform draw falls under its rate."""
        inside = 0.7 * features.a1 - 0.7 * features.a2 > 0.2
        rate = 0.3 + self.lift * inside
        return (features.draw < rate).astype(int).to_numpy()


class Problem:
    """The evaluation rows of the planted subgroup problem."""

    def inputs(self, seed, lift, **changes):
        """1000 rows: a1, a2 sensitive, a uniform draw, coin-flip labels."""
        rng = numpy.random.default_rng(seed)
        count = 1000
        features = pandas.DataFrame(
            {
                "a1": rng.random(count),
                "a2": rng.random(count),
                "draw": rng.random(count),
            }
        )
        found = diagnostics.Input(
            estimator=Raised(lift),
            features=features,
            target=pandas.Series(rng.integers(0, 2, count)),
            task=tasks.Task.BINARY,
            metric=metrics.CATALOG.resolve(None, tasks.Task.BINARY),
            plan=data.Blueprint(
                numeric=tuple(features.columns), categorical=()
            ),
            seed=seed,
            sensitive=("a1", "a2"),
        )
        return dataclasses.replace(found, **changes)


class TestRich:
    def run(self, seed, lift, **changes):
        inputs = Problem().inputs(seed, lift, **changes)
        return verdict.Verdict.decode(subgroup.Rich().compute(inputs))

    def test_planted_subgroup_fails(self):
        for seed in range(3):
            found = self.run(seed, 0.25)
            assert found.status is verdict.Status.FAIL, seed
            assert found.statistic > found.threshold.value
            assert found.detail["pvalue"] < subgroup.Rich.alpha

    def test_clean_twin_passes(self):
        for seed in range(3):
            found = self.run(seed, 0.0)
            assert found.status is verdict.Status.PASS, seed

    def test_without_sensitive_columns_is_unassessable(self):
        found = self.run(0, 0.25, sensitive=())
        assert found.status is verdict.Status.UNASSESSABLE
        assert "sensitive" in found.reason

    def test_deadline_mid_shuffles_is_truncated(self, monkeypatch):
        ticks = itertools.count()
        monkeypatch.setattr(
            diagnostics.Input, "clock", staticmethod(lambda: next(ticks))
        )
        found = self.run(0, 0.25, deadline=20.0)
        assert found.status is verdict.Status.TRUNCATED
        assert found.detail["done"] < found.detail["planned"]

    def test_registered_under_c12_as_opt_in(self):
        assert subgroup.Rich in probe.Probe.registry["C12"]
        assert subgroup.Rich.cost is verdict.Cost.OPTIN
