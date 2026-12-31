"""Declared model capabilities change what the pipeline and planner do."""

import numpy
import pandas
import pytest

from scmle.contracts import tasks
import scmle.contracts.data
import scmle.models.registry
from scmle.pipeline import planner
from scmle.pipeline import rules
from scmle.preparation import preprocessing
from scmle.preparation import strategies

PLAN = scmle.contracts.data.Blueprint(
    numeric=("x",), categorical=("cat",), cardinal=("cat",)
)


class TestCapabilityUse:
    """The capability use tests."""

    @pytest.fixture
    def registry(self):
        return scmle.models.registry.Catalog.stock()

    @staticmethod
    def high_cardinality_frame(rows=900, levels=40, seed=0):
        rng = numpy.random.default_rng(seed)
        cat = rng.choice([f"c{i}" for i in range(levels)], rows)
        effect = {f"c{i}": rng.normal() for i in range(levels)}
        x = rng.normal(size=rows)
        signal = numpy.array([effect[c] for c in cat]) + x
        target = (signal + rng.normal(scale=0.5, size=rows) > 0).astype(int)
        return pandas.DataFrame({"cat": cat, "x": x}), pandas.Series(
            target, name="y"
        )

    @staticmethod
    def step_names(pipeline_):
        prep = pipeline_.named_steps["prep"]
        return {
            name: transformer for name, transformer, cols in prep.transformers
        }

    def test_models_that_handle_missing_values_skip_imputation(self, registry):
        plain = PLAN.__class__(numeric=("x",), categorical=("cat",))
        native = preprocessing.Candidate(plan=plain).instantiate(
            registry.get("hist_gradient_boosting"), tasks.Task.BINARY, 0
        )
        linear = preprocessing.Candidate(plan=plain).instantiate(
            registry.get("logistic_regression"), tasks.Task.BINARY, 0
        )
        assert "impute" not in self.step_names(native)["numeric"].named_steps
        assert "impute" in self.step_names(linear)["numeric"].named_steps

    def test_native_categorical_models_get_integer_codes_and_column_marks(
        self,
        registry,
    ):
        features, target = self.high_cardinality_frame()
        pipeline_ = preprocessing.Candidate(plan=PLAN).instantiate(
            registry.get("hist_gradient_boosting"), tasks.Task.BINARY, 0
        )
        assert "high_cardinality" in self.step_names(pipeline_)
        model = pipeline_.named_steps["model"]
        assert model.categorical_features == [0]
        pipeline_.fit(features, target)
        assert pipeline_.predict_proba(features).shape == (len(features), 2)

    def test_non_native_models_keep_one_hot_for_high_cardinality(
        self, registry
    ):
        pipeline_ = preprocessing.Candidate(plan=PLAN).instantiate(
            registry.get("logistic_regression"), tasks.Task.BINARY, 0
        )
        assert "high_cardinality" not in self.step_names(pipeline_)
        assert "categorical" in self.step_names(pipeline_)

    def test_sparse_capable_models_get_sparse_one_hot_on_high_cardinality(
        self,
        registry,
    ):
        features, target = self.high_cardinality_frame()
        pipeline_ = preprocessing.Candidate(plan=PLAN).instantiate(
            registry.get("logistic_regression"), tasks.Task.BINARY, 0
        )
        pipeline_.fit(features, target)
        encoded = pipeline_.named_steps["prep"].transform(features)
        assert hasattr(encoded, "tocsr")  # scipy sparse
        dense = preprocessing.Candidate(plan=PLAN).instantiate(
            registry.get("random_forest"), tasks.Task.BINARY, 0
        )
        dense.fit(features, target)
        assert not hasattr(
            dense.named_steps["prep"].transform(features), "tocsr"
        )

    def test_target_encoding_strategy_is_cross_fitted_and_conditional(
        self, registry
    ):
        features, target = self.high_cardinality_frame()
        strategy = strategies.Strategy.lookup("target_encoding")
        adapter = registry.get("logistic_regression")
        pipeline_ = strategy.build(PLAN, adapter, tasks.Task.BINARY, 0)
        pipeline_.fit(features, target)
        encoder = self.step_names(pipeline_)["high_cardinality"].named_steps[
            "encode"
        ]
        assert type(encoder).__name__ == "TargetEncoder"
        assert pipeline_.predict_proba(features).shape == (len(features), 2)
        profile = scmle.contracts.data.Portrait(
            manifest=None,
            statistics={},
            quality=(),
            risks=(),
            summary={},
            plan=scmle.contracts.data.Blueprint(
                numeric=("x",), categorical=("cat",)
            ),
        )
        reason = strategy.applicability(profile, tasks.Task.BINARY, adapter)
        assert reason == "no high-cardinality categorical feature"

    @staticmethod
    def planning_context(spec, plan):
        profile = scmle.contracts.data.Portrait(
            manifest=scmle.contracts.data.Manifest(
                identifier="ds",
                digests={"schema": "s", "data": "h"},
                rows=900,
                columns=3,
                target="y",
                uri="<in-memory>",
            ),
            statistics={},
            quality=(),
            risks=(),
            summary={"imbalance_ratio": 1.0},
            plan=plan,
        )
        return rules.Situation(
            spec=spec, profile=profile, task=tasks.Task.BINARY
        )

    @staticmethod
    def make_spec(**resources):
        return tasks.Config(
            data=tasks.Dataset(uri="<in-memory>", target="y"),
            resources=tasks.Resources(**resources),
        )

    def test_planner_prefers_native_categorical_models_for_high_cardinality(
        self,
        registry,
    ):
        plan = planner.Planner(registry).plan(
            self.planning_context(self.make_spec(budget=900), PLAN)
        )
        by_name = {d.technique: d for d in plan.decisions}
        assert "native_categorical_boosting" in by_name
        assert by_name["native_categorical_boosting"].action == "include"
        assert "regularized_target_encoding" in by_name
        models_ = list(plan.candidates)
        assert models_.index("hist_gradient_boosting") < models_.index(
            "random_forest"
        )

    def test_no_high_cardinality_decisions_without_such_features(
        self, registry
    ):
        plain = scmle.contracts.data.Blueprint(
            numeric=("x",), categorical=("cat",)
        )
        plan = planner.Planner(registry).plan(
            self.planning_context(self.make_spec(budget=900), plain)
        )
        techniques = {d.technique for d in plan.decisions}
        assert "native_categorical_boosting" not in techniques

    def test_short_budget_reduces_search_complexity_and_is_recorded(
        self, registry
    ):
        spec = self.make_spec(budget=120)
        assert spec.brief
        search = spec.budgeted()
        assert search.leaders == 1 and search.configurations == 3
        assert spec.effective().leaders == 1
        plan = planner.Planner(registry).plan(self.planning_context(spec, PLAN))
        by_name = {d.technique: d for d in plan.decisions}
        assert by_name["reduce_search_complexity"].action == "include"
        relaxed = self.make_spec(budget=900)
        assert relaxed.budgeted() == relaxed.search
