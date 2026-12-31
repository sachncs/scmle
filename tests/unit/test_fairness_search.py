"""Tests for the Aequitas discriminatory-input search (C22)."""

import dataclasses

from sklearn import compose
from sklearn import linear_model
from sklearn import pipeline

from scmle.evaluation.fairness import search
from scmle.evaluation.holistic import verdict
from tests import planted


class TestSearch:
    @staticmethod
    def blind(problem):
        """The problem refitted on the columns beside `group` only."""
        model = pipeline.make_pipeline(
            compose.ColumnTransformer(
                [("keep", "passthrough", ["signal", "noise"])]
            ),
            linear_model.LogisticRegression(),
        )
        model.fit(problem.reference, problem.labels)
        return dataclasses.replace(problem, estimator=model)

    def test_a_model_reading_the_group_yields_counterexamples(self):
        found = search.Search().compute(planted.Planted.biased().inputs())
        assert found["status"] == verdict.Status.FAIL
        assert found["statistic"] > 0
        assert found["detail"]["local"] > 0

    def test_the_local_phase_finds_more_than_the_global_one(self):
        found = search.Search().compute(planted.Planted.binary().inputs())
        detail = found["detail"]
        assert detail["local"] > detail["global"]

    def test_a_model_blind_to_the_group_passes_with_a_bound(self):
        found = search.Search().compute(
            self.blind(planted.Planted.binary()).inputs()
        )
        assert found["status"] == verdict.Status.PASS
        assert found["statistic"] == 0
        assert found["detail"]["bound"] < 0.004

    def test_no_feature_beside_the_group_is_refused(self):
        problem = planted.Planted.binary()
        inputs = problem.inputs()
        bare = dataclasses.replace(inputs, features=inputs.features[["group"]])
        found = search.Search().compute(bare)
        assert found["status"] == verdict.Status.UNASSESSABLE

    def test_the_deadline_truncates_the_local_phase(self):
        inputs = planted.Planted.biased().inputs(deadline=-1.0)
        found = search.Search().assess(inputs)
        assert found.status is verdict.Status.TRUNCATED
