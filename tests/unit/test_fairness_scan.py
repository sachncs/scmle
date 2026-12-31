"""Tests for the MDSS calibration-bias subgroup scan (C13)."""

import dataclasses
import itertools

import numpy
import pandas
import pytest

from scmle.evaluation import diagnostics
from scmle.evaluation.fairness import scan
from scmle.evaluation.holistic import verdict
from tests import planted

ROWS = 1000
CROSSED = ("group", "band")


class Known:
    """A binary model that predicts sigmoid(signal), calibrated by design.

    Attributes:
        classes_: The classes.
    """

    classes_ = numpy.array([0, 1])

    def predict_proba(self, features):
        positive = 1 / (1 + numpy.exp(-features["signal"].to_numpy()))
        return numpy.column_stack([1 - positive, positive])

    def predict(self, features):
        return (self.predict_proba(features)[:, 1] > 0.5).astype(int)


class Hard:
    """The same decisions with no probabilities.

    Attributes:
        classes_: The classes.
    """

    classes_ = Known.classes_

    def predict(self, features):
        return Known().predict(features)


class Labels:
    """Hand-built problems scored by `Known`."""

    def build(self, seed, lift):
        """Outcomes Bernoulli(sigmoid(signal)), lifted in one cell.

        Args:
            seed: The seed.
            lift: Added to the outcome probability where group is 0 and
                band is 3 (0 is the clean twin).

        Returns:
            The input, with `group` and `band` sensitive.
        """
        rng = numpy.random.default_rng(seed)
        features = pandas.DataFrame(
            {
                "signal": rng.normal(0, 1, ROWS),
                "group": rng.integers(0, 2, ROWS),
                "band": rng.integers(0, 4, ROWS),
            }
        )
        rate = 1 / (1 + numpy.exp(-features["signal"].to_numpy()))
        cell = (features["group"] == 0) & (features["band"] == 3)
        rate = numpy.clip(rate + lift * cell.to_numpy(), 0, 1)
        target = pandas.Series(rng.binomial(1, rate))
        problem = planted.Planted.binary(seed=seed, rows=50)
        return problem.inputs(
            estimator=Known(),
            features=features,
            target=target,
            sensitive=CROSSED,
            seed=seed,
        )


class TestScan:
    @pytest.fixture(autouse=True)
    def quick(self, monkeypatch):
        # 80 replicates still let a fail through: the Clopper-Pearson
        # upper bound of 0 in 80 is 0.045, below alpha.
        monkeypatch.setattr(scan.Scan, "draws", 80)

    def test_miscalibrated_cell_fails(self):
        found = verdict.Verdict.decode(
            scan.Scan().compute(Labels().build(0, 0.3))
        )
        assert found.status is verdict.Status.FAIL, found.reason
        assert found.detail["reached"] == 0
        assert "group" in found.detail["attributes"]

    def test_clean_twin_passes_at_about_the_test_size(self, monkeypatch):
        # One restart keeps it quick; the null runs the same scan, so the
        # size holds. A calibrated model still fails at about the test's
        # size: seed 2 draws three cells over-predicted at z of -1.5 to
        # -3.0 by chance, a subgroup no null replicate reaches. So at
        # most one seed in six may fail, and most must pass.
        monkeypatch.setattr(scan.Scan, "iterations", 1)
        statuses = [
            scan.Scan().compute(Labels().build(seed, 0.0))["status"]
            for seed in range(6)
        ]
        assert statuses.count("fail") <= 1, statuses
        assert statuses.count("pass") >= 4, statuses

    def test_model_without_scores_is_unassessable(self):
        inputs = dataclasses.replace(Labels().build(0, 0.3), estimator=Hard())
        report = scan.Scan().compute(inputs)
        assert report["status"] == "unassessable"
        assert "predict_proba" in report["reason"]

    def test_undeclared_sensitive_is_unassessable(self):
        report = scan.Scan().compute(
            planted.Planted.binary().inputs(sensitive=())
        )
        assert report["status"] == "unassessable"

    def test_multiclass_is_unassessable(self):
        report = scan.Scan().compute(planted.Planted.multiclass().inputs())
        assert report["status"] == "unassessable"

    def test_deadline_between_replicates_is_truncated(self, monkeypatch):
        ticks = itertools.count()
        monkeypatch.setattr(
            diagnostics.Input, "clock", staticmethod(lambda: next(ticks))
        )
        inputs = Labels().build(0, 0.3)
        found = verdict.Verdict.decode(
            scan.Scan().compute(dataclasses.replace(inputs, deadline=10.0))
        )
        assert found.status is verdict.Status.TRUNCATED
        assert 0 < found.detail["done"] < found.detail["planned"]
