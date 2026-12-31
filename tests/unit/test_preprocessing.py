"""Tests for fold-safe preprocessing pipelines."""

import numpy
import pandas
import pytest
from sklearn import base

from scmle.contracts import data
from scmle.contracts import tasks
import scmle.models.registry
from scmle.preparation import preprocessing

PLAN = data.Blueprint(numeric=("num", "flag"), categorical=("cat",))


class TestPreprocessing:
    """The preprocessing tests."""

    @pytest.fixture(scope="module")
    def registry(self):
        return scmle.models.registry.Catalog.stock()

    @staticmethod
    def make_frame(rows=200, seed=0):
        rng = numpy.random.default_rng(seed)
        frame = pandas.DataFrame(
            {
                "num": rng.normal(size=rows),
                "flag": rng.random(rows) < 0.5,
                "cat": rng.choice(["a", "b", "c"], rows),
            }
        )
        frame.loc[::7, "num"] = numpy.nan
        frame.loc[::11, "cat"] = None
        target = pandas.Series((frame["num"].fillna(0) > 0).astype(int))
        return frame, target

    @pytest.mark.parametrize(
        "name",
        [
            "logistic_regression",
            "random_forest",
            "hist_gradient_boosting",
            "dummy",
        ],
    )
    def test_handles_missing_bool_and_categoricals(self, registry, name):
        features, target = self.make_frame()
        pipe = preprocessing.Candidate(plan=PLAN).instantiate(
            registry.get(name), tasks.Task.BINARY, 0
        )
        pipe.fit(features, target)
        assert pipe.predict_proba(features).shape == (200, 2)

    def test_unknown_category_and_extra_columns_at_inference(self, registry):
        features, target = self.make_frame()
        pipe = (
            preprocessing.Candidate(plan=PLAN)
            .instantiate(
                registry.get("logistic_regression"), tasks.Task.BINARY, 0
            )
            .fit(features, target)
        )
        unseen = features.head(5).assign(cat="never_seen", junk="x")
        assert pipe.predict(unseen).shape == (5,)

    def test_statistics_come_from_training_rows_only(self, registry):
        features, target = self.make_frame()
        pipe = preprocessing.Candidate(plan=PLAN).instantiate(
            registry.get("logistic_regression"), tasks.Task.BINARY, 0
        )
        pipe.fit(features.iloc[:100], target.iloc[:100])
        scaler = pipe.named_steps["prep"].named_transformers_["numeric"]
        scaler = scaler.named_steps["scale"]
        expected = features["num"].iloc[:100].median()
        imputer = pipe.named_steps["prep"].named_transformers_["numeric"]
        assert imputer.named_steps["impute"].statistics_[0] == pytest.approx(
            expected
        )
        assert scaler.n_samples_seen_ == 100

    def test_scaling_follows_adapter_capability(self, registry):
        linear = preprocessing.Candidate(plan=PLAN).instantiate(
            registry.get("logistic_regression"), tasks.Task.BINARY, 0
        )
        forest = preprocessing.Candidate(plan=PLAN).instantiate(
            registry.get("random_forest"), tasks.Task.BINARY, 0
        )
        assert (
            "scale" in linear.named_steps["prep"].transformers[0][1].named_steps
        )
        assert (
            "scale"
            not in forest.named_steps["prep"].transformers[0][1].named_steps
        )

    def test_clone_is_unfitted_and_refit_is_deterministic(self, registry):
        features, target = self.make_frame()
        fitted = (
            preprocessing.Candidate(plan=PLAN)
            .instantiate(registry.get("random_forest"), tasks.Task.BINARY, 3)
            .fit(features, target)
        )
        twin = base.clone(fitted)
        assert not hasattr(twin.named_steps["model"], "estimators_")
        numpy.testing.assert_allclose(
            twin.fit(features, target).predict_proba(features),
            fitted.predict_proba(features),
        )

    def test_plan_without_numeric_columns(self, registry):
        plan = data.Blueprint(numeric=(), categorical=("cat",))
        features, target = self.make_frame()
        pipe = preprocessing.Candidate(plan=plan).instantiate(
            registry.get("dummy"), tasks.Task.BINARY, 0
        )
        assert pipe.fit(features, target).predict(features).shape == (200,)
