"""Tests for the planner and its rules."""

import numpy
import pandas
import pytest

from scmle.contracts import errors
from scmle.contracts import experiments
from scmle.contracts import tasks
from scmle.data.readers import tabular
from scmle.models import registry
from scmle.pipeline import profiler
import scmle.pipeline.planner
import scmle.pipeline.rules


class TestPlanner:
    """The planner tests."""

    @pytest.fixture(scope="module")
    def planner(self):
        return scmle.pipeline.planner.Planner(registry.Catalog.stock())

    @staticmethod
    def make_plan(
        planner,
        frame,
        budget=1800,
        approved=None,
        task=tasks.Task.BINARY,
        **extra,
    ):
        resources = extra.pop("resources", tasks.Resources(budget=budget))
        spec = tasks.Config(
            data=tasks.Dataset(uri="m", target="y"),
            resources=resources,
            **extra,
        )
        manifest = tabular.Snapshot(frame=frame).manifest("y")
        profile = profiler.Profiler(spec).profile(frame, manifest, task)
        return planner.plan(
            scmle.pipeline.rules.Situation(
                spec=spec, profile=profile, task=task, models=approved
            )
        )

    @pytest.fixture
    def frame(self):
        rng = numpy.random.default_rng(0)
        return pandas.DataFrame(
            {"x": rng.normal(size=300), "y": rng.integers(0, 2, 300)}
        )

    def test_classification_includes_baseline_linear_and_trees(
        self, planner, frame
    ):
        plan = self.make_plan(planner, frame)
        assert {"dummy", "logistic_regression", "random_forest"} <= set(
            plan.candidates
        )
        assert plan.metric == "roc_auc" and plan.validation == "stratified"
        assert "Candidates:" in plan.summary()

    def test_plan_is_deterministic(self, planner, frame):
        assert (
            self.make_plan(planner, frame).identifier
            == self.make_plan(planner, frame.copy()).identifier
        )

    def test_small_budget_prefers_fast_models(self, planner, frame):
        plan = self.make_plan(planner, frame, budget=60)
        assert "random_forest" not in plan.candidates
        assert "hist_gradient_boosting" in plan.candidates
        assert any(
            d.technique == "random_forest"
            and d.action is experiments.Edict.REJECT
            for d in plan.decisions
        )

    def test_imbalance_strategies_are_planned_not_deferred(
        self, planner, frame
    ):
        skewed = pandas.concat(
            [frame[frame.y == 0], frame[frame.y == 1].head(8)]
        )
        plan = self.make_plan(planner, skewed)
        included = {
            d.technique: d.reason
            for d in plan.decisions
            if d.action is experiments.Edict.INCLUDE
        }
        assert {
            "class_weight",
            "random_oversample",
            "random_undersample",
        } <= set(included)
        assert "logistic_regression" in included["class_weight"]

    def test_balanced_data_rejects_imbalance_strategies_with_a_reason(
        self, planner, frame
    ):
        plan = self.make_plan(planner, frame)
        rejected = {
            d.technique: d.reason
            for d in plan.decisions
            if d.action is experiments.Edict.REJECT
        }
        assert "balanced enough" in rejected["random_oversample"]

    def test_strategy_search_can_be_disabled_in_the_plan(self, planner, frame):
        spec = tasks.Config(
            data=tasks.Dataset(uri="m", target="y"),
            strategies=tasks.Strategies(leaders=0),
        )
        manifest = tabular.Snapshot(frame=frame).manifest("y")
        profile = profiler.Profiler(spec).profile(
            frame, manifest, tasks.Task.BINARY
        )
        plan = planner.plan(
            scmle.pipeline.rules.Situation(
                spec=spec, profile=profile, task=tasks.Task.BINARY
            )
        )
        assert not any(
            d.technique == "random_oversample"
            and d.action is experiments.Edict.INCLUDE
            for d in plan.decisions
        )

    def test_unknown_strategy_name_is_a_config_error(self, planner, frame):
        spec = tasks.Config(
            data=tasks.Dataset(uri="m", target="y"),
            strategies=tasks.Strategies(names=["bogus"]),
        )
        manifest = tabular.Snapshot(frame=frame).manifest("y")
        profile = profiler.Profiler(spec).profile(
            frame, manifest, tasks.Task.BINARY
        )
        with pytest.raises(errors.ConfigError, match="unknown strategy"):
            planner.plan(
                scmle.pipeline.rules.Situation(
                    spec=spec, profile=profile, task=tasks.Task.BINARY
                )
            )

    def test_approved_subset_and_invalid_approval(self, planner, frame):
        plan = self.make_plan(
            planner, frame, approved=("dummy", "logistic_regression")
        )
        assert plan.candidates == ("dummy", "logistic_regression")
        with pytest.raises(errors.ConfigError, match="approved"):
            self.make_plan(planner, frame, approved=("ridge",))

    def test_custom_rule_chain_is_honoured(self, frame):
        class KeepOnlyDummy(scmle.pipeline.rules.Refiner):
            def apply(self, context, candidates, decisions):
                return [a for a in candidates if a.name == "dummy"]

        custom = scmle.pipeline.planner.Planner(
            registry.Catalog.stock(), chain=(KeepOnlyDummy(),)
        )
        assert self.make_plan(custom, frame).candidates == ("dummy",)

    def test_no_candidates_is_an_error(self, frame):
        class DropAll(scmle.pipeline.rules.Refiner):
            def apply(self, context, candidates, decisions):
                return []

        empty = scmle.pipeline.planner.Planner(
            registry.Catalog.stock(), chain=(DropAll(),)
        )
        with pytest.raises(errors.ConfigError, match="no candidate"):
            self.make_plan(empty, frame)

    def test_memory_characteristics_drive_rejection_under_a_tight_limit(
        self, planner
    ):
        rng = numpy.random.default_rng(0)
        frame = pandas.DataFrame(
            {f"f{i}": rng.normal(size=4000) for i in range(30)}
        )
        frame["y"] = rng.integers(0, 2, 4000)
        base_gb = 4000 * 30 * 8 / 1024**3
        limit = (
            base_gb * 3.5
        )  # fits factor <= 3, not the 6x forests or 4x kernels
        spec = tasks.Config(
            data=tasks.Dataset(uri="m", target="y"),
            resources=tasks.Resources(memory=limit),
        )
        manifest = tabular.Snapshot(frame=frame).manifest("y")
        profile = profiler.Profiler(spec).profile(
            frame, manifest, tasks.Task.BINARY
        )
        plan = planner.plan(
            scmle.pipeline.rules.Situation(
                spec=spec, profile=profile, task=tasks.Task.BINARY
            )
        )
        assert "random_forest" not in plan.candidates
        assert "svm" not in plan.candidates
        assert "logistic_regression" in plan.candidates
        reasons = {
            d.technique: d.reason
            for d in plan.decisions
            if d.action == "reject"
        }
        assert (
            "exceeds the" in reasons["random_forest"]
            and "GB limit" in reasons["random_forest"]
        )

    def test_every_adapter_declares_a_positive_memory_factor(self):
        for adapter in registry.Catalog.stock().adapters.values():
            assert adapter.capabilities.factor >= 1.0, adapter.name

    def test_excluded_models_and_families_are_not_planned_and_are_explained(
        self, planner, frame
    ):
        plan = self.make_plan(
            planner,
            frame,
            models=tasks.Candidates(
                models=["random_forest"], families=["linear"]
            ),
        )

        assert "random_forest" not in plan.candidates
        assert "logistic_regression" not in plan.candidates
        reasons = {d.technique: d.reason for d in plan.decisions}
        assert reasons["random_forest"] == "excluded by models.exclude_models"
        assert "family 'linear' is excluded" in reasons["logistic_regression"]
