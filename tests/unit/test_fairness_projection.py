"""Tests for the transport projection test of equal opportunity (C17)."""

import dataclasses

import numpy
import pytest

from scmle.evaluation.fairness import projection
from scmle.evaluation.holistic import verdict
from tests import planted

ROWS = 1000


class TestCells:
    def make(self, decided, inside):
        return projection.Cells(
            matrix=numpy.arange(len(decided), dtype=float)[:, None],
            inside=numpy.array(inside),
            decided=numpy.array(decided),
            rows=len(decided),
        )

    def test_equal_rates_cost_nothing(self):
        cells = self.make([1, 0, 1, 0], [True, True, False, False])
        assert cells.gap() == 0.0
        assert cells.project() == 0.0

    def test_closing_a_gap_costs_the_nearest_moves(self):
        # Unprivileged rate 1/2, privileged 0: one unit of mass in each
        # group could move; the cheapest closes the gap.
        cells = self.make([1, 0, 0, 0], [True, True, False, False])
        assert cells.gap() == pytest.approx(0.5)
        assert cells.project() == pytest.approx(1.0)
        assert cells.project(centre=0.5) == 0.0

    def test_a_group_without_positives_cannot_be_projected(self):
        cells = self.make([1, 0], [True, True])
        assert cells.gap() is None
        assert cells.project() is None


class TestProjection:
    def test_the_planted_opportunity_gap_fails(self):
        found = projection.Projection().compute(
            planted.Planted.biased(rows=ROWS).inputs()
        )
        assert found["status"] == verdict.Status.FAIL
        assert found["high"] < 0.05
        assert abs(found["detail"]["gap1"]) > 0.1

    def test_the_clean_twin_passes(self):
        found = projection.Projection().compute(
            planted.Planted.binary(rows=ROWS).inputs()
        )
        assert found["status"] == verdict.Status.PASS
        assert found["low"] > 0.05

    def test_no_other_feature_is_refused(self):
        problem = planted.Planted.binary()
        inputs = problem.inputs()
        bare = dataclasses.replace(
            inputs,
            features=inputs.features[["group"]],
            estimator=Constant(),
        )
        found = projection.Projection().compute(bare)
        assert found["status"] == verdict.Status.UNASSESSABLE

    def test_the_deadline_truncates_the_draws(self):
        inputs = planted.Planted.biased(rows=ROWS).inputs(deadline=-1.0)
        found = projection.Projection().assess(inputs)
        assert found.status is verdict.Status.TRUNCATED


class Constant:
    """A classifier that predicts 1 for every row.

    Attributes:
        classes_: The classes.
    """

    classes_ = numpy.array([0, 1])

    def predict(self, features):
        return numpy.ones(len(features), dtype=int)
