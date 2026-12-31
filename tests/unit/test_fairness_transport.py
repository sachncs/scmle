"""Tests for C16, the group spread of AIF360's optimal-transport distance.

The planted defect is the biased binary problem (the label and the model
favour one group): its spread must clear the permutation null on every
seed, while the clean twin passes. The test is binary only, refuses a
classifier without probabilities and reports a deadline cut as truncated.
"""

import itertools

import numpy
import pandas
import pytest

from scmle.evaluation import diagnostics
from scmle.evaluation.fairness import transport
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict
from tests import planted


class TestTransport:
    def run(self, problem, **changes):
        report = transport.Transport().compute(problem.inputs(**changes))
        return verdict.Verdict.decode(report)

    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_planted_bias_fails(self, seed):
        found = self.run(planted.Planted.biased(seed))
        assert found.status is verdict.Status.FAIL
        assert found.threshold.name == "null"
        assert found.low > found.threshold.value
        assert found.detail["pvalue"] < transport.Transport.alpha

    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_clean_twin_passes(self, seed):
        found = self.run(planted.Planted.binary(seed))
        assert found.status is verdict.Status.PASS
        assert 0.0 < found.detail["pvalue"] <= 1.0

    def test_regression_is_unassessable(self):
        found = self.run(planted.Planted.regression())
        assert found.status is verdict.Status.UNASSESSABLE

    def test_without_probabilities_is_unassessable(self):
        found = self.run(planted.Planted.biased(), estimator=object())
        assert found.status is verdict.Status.UNASSESSABLE
        assert "probabilities" in found.reason

    def test_without_sensitive_columns_is_unassessable(self):
        found = self.run(planted.Planted.biased(), sensitive=())
        assert found.status is verdict.Status.UNASSESSABLE
        assert "sensitive" in found.reason

    def test_deadline_mid_work_is_truncated(self, monkeypatch):
        ticks = itertools.count()
        monkeypatch.setattr(
            diagnostics.Input, "clock", staticmethod(lambda: next(ticks))
        )
        found = self.run(planted.Planted.biased(), deadline=30.0)
        assert found.status is verdict.Status.TRUNCATED

    def test_registered_under_c16_and_not_cheap(self):
        assert transport.Transport in probe.Probe.registry["C16"]
        assert transport.Transport.cost is not verdict.Cost.CHEAP


class TestMasses:
    def test_group_with_one_outcome_has_no_spread(self):
        masses = transport.Masses(
            truth=numpy.array([1.0, 1.0, 0.0, 0.0]),
            scores=numpy.array([0.9, 0.8, 0.2, 0.7]),
            codes=numpy.array([0.0, 0.0, 1.0, 1.0]),
        )
        assert masses.measure(numpy.arange(4)) is None
        swapped = numpy.array([0.0, 1.0, 0.0, 1.0])
        assert numpy.isfinite(masses.spread(numpy.arange(4), swapped))


class TestSampled:
    def test_kept_rows_carry_their_groups_and_temporal_flag(self, monkeypatch):
        monkeypatch.setattr(transport.Transport, "rows", 100)
        problem = planted.Planted.biased()
        count = len(problem.target)
        labels = pandas.Series(numpy.arange(count) // 4, dtype=int)
        sampled = transport.Transport().sampled(
            problem.inputs(groups=labels, temporal=True)
        )
        kept = sampled.features.index.to_numpy()
        assert len(kept) == transport.Transport.rows
        assert sampled.temporal
        assert sampled.groups is not None
        numpy.testing.assert_array_equal(
            sampled.groups.to_numpy(), labels.to_numpy()[kept]
        )
