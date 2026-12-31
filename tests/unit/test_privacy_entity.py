"""Tests for G9, the entity-level membership attack (`entity.Entity`).

Rows come in entities of ten (repeated measures); the development and
evaluation rows hold disjoint entities. A fully grown forest that
memorises its rows must fail, a logistic regression must pass, and a run
without entity groups, or with too few entities, is unassessable.
"""

import dataclasses
from typing import Any

import numpy
import pandas
from sklearn import compose
from sklearn import ensemble
from sklearn import linear_model
from sklearn import pipeline

from scmle.evaluation.privacy import entity
from tests import planted


class Panel:
    """A panel problem: 40 entities of 10 rows on each side."""

    def build(
        self, model: Any, seed: int = 0, size: int = 40
    ) -> planted.Planted:
        """Draws the panel and fits the model on the first half.

        Args:
            model: The unfitted model; it reads `signal` and `noise` only.
            seed: The seed.
            size: Entities per side.

        Returns:
            The fitted problem.
        """
        draw = planted.Draw(seed, size * 10)
        rng = draw.rng
        frame = draw.frame[["signal", "noise"]].copy()
        frame["entity"] = numpy.repeat(numpy.arange(2 * size), 10)
        effect = rng.normal(0, 1, 2 * size)[frame["entity"]]
        frame["signal"] = frame["signal"] + effect
        draw.frame = frame
        target = draw.label(2.0)
        columns = compose.ColumnTransformer(
            [("kept", "passthrough", ["signal", "noise"])]
        )
        fitted = pipeline.make_pipeline(columns, model)
        return planted.Planted.split(draw, target, fitted, defect="panel")

    def inputs(self, problem: planted.Planted) -> Any:
        """The problem's input with the evaluation rows' entity groups.

        Args:
            problem: The fitted panel.

        Returns:
            The diagnostic input.
        """
        return problem.inputs(groups=problem.features["entity"])


class TestEntity:
    def test_a_memorising_forest_fails(self):
        forest = ensemble.RandomForestClassifier(
            n_estimators=50, bootstrap=False, random_state=0
        )
        problem = Panel().build(forest)
        found = entity.Entity().compute(Panel().inputs(problem))
        assert found["status"] == "fail"
        assert found["low"] > entity.Entity.leak

    def test_a_logistic_regression_passes(self):
        problem = Panel().build(linear_model.LogisticRegression())
        found = entity.Entity().compute(Panel().inputs(problem))
        assert found["status"] == "pass"
        assert found["detail"]["members"] == 40

    def test_without_groups_is_unassessable(self):
        problem = Panel().build(linear_model.LogisticRegression())
        found = entity.Entity().compute(problem.inputs())
        assert found["status"] == "unassessable"
        assert "entity column" in found["reason"]

    def test_too_few_entities_is_unassessable(self):
        problem = Panel().build(linear_model.LogisticRegression(), size=5)
        found = entity.Entity().compute(Panel().inputs(problem))
        assert found["status"] == "unassessable"
        assert "fewer than" in found["reason"]

    def test_shared_entities_leave_their_evaluation_rows_out(self):
        problem = Panel().build(linear_model.LogisticRegression())
        features = problem.features.copy()
        features.loc[:99, "entity"] = 0
        shared = dataclasses.replace(problem, features=features)
        found = entity.Entity().compute(Panel().inputs(shared))
        assert found["detail"]["nonmembers"] == 30
        assert isinstance(found["detail"]["members"], int)
        assert pandas.notna(found["statistic"])
