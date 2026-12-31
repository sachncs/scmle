"""Tests for data strategies."""

import importlib.util

import numpy
import pandas
import pytest

from scmle.contracts import errors
from scmle.contracts import tasks
from scmle.data.readers import tabular
from scmle.models import registry
from scmle.pipeline import profiler
from scmle.preparation import resampling
from scmle.preparation import strategies

REGISTRY = registry.Catalog.stock()


class TestStrategies:
    """The strategies tests."""

    @staticmethod
    def profile_of(frame, task=tasks.Task.BINARY):
        spec = tasks.Config(data=tasks.Dataset(uri="m", target="y"))
        manifest = tabular.Snapshot(frame=frame).manifest("y")
        return profiler.Profiler(spec).profile(frame, manifest, task)

    @pytest.fixture
    def skewed_imbalanced(self):
        rng = numpy.random.default_rng(0)
        rows = 400
        frame = pandas.DataFrame(
            {
                "spend": rng.exponential(5.0, rows),
                "age": rng.normal(40, 10, rows),
                "tenure": rng.exponential(2.0, rows),
            }
        )
        frame["y"] = (rng.random(rows) < 0.1).astype(int)
        return frame

    @pytest.fixture
    def balanced(self):
        rng = numpy.random.default_rng(1)
        frame = pandas.DataFrame(
            {"a": rng.normal(size=300), "b": rng.normal(size=300)}
        )
        frame["y"] = rng.integers(0, 2, 300)
        return frame

    @staticmethod
    def reason(name, profile, model, task=tasks.Task.BINARY):
        return strategies.Strategy.lookup(name).applicability(
            profile, task, REGISTRY.get(model)
        )

    def test_imbalance_strategies_apply_only_to_skewed_classification(
        self, skewed_imbalanced, balanced
    ):
        skewed, even = (
            self.profile_of(skewed_imbalanced),
            self.profile_of(balanced),
        )
        for name in ("class_weight", "random_oversample", "random_undersample"):
            assert self.reason(name, skewed, "logistic_regression") is None
            assert "balanced enough" in self.reason(
                name, even, "logistic_regression"
            )
        regression = skewed_imbalanced.assign(y=skewed_imbalanced.spend * 2)
        assert "classification" in self.reason(
            "random_oversample",
            self.profile_of(regression, tasks.Task.REGRESSION),
            "ridge",
            tasks.Task.REGRESSION,
        )

    def test_class_weight_requires_estimator_support(self, skewed_imbalanced):
        from sklearn import dummy

        from scmle.contracts import models

        class NoWeights(models.Model):
            name = "no_weights"
            family = "test"
            capabilities = models.Capabilities(
                tasks=frozenset({tasks.Task.BINARY})
            )

            def build(self, task, seed, params=None):
                return dummy.DummyClassifier(strategy="prior")

        profile = self.profile_of(skewed_imbalanced)
        assert self.reason("class_weight", profile, "random_forest") is None
        strategy = strategies.Strategy.lookup("class_weight")
        found = strategy.applicability(profile, tasks.Task.BINARY, NoWeights())
        assert found == "no_weights has no class_weight parameter"

    def test_baseline_is_never_transformed(self, skewed_imbalanced):
        profile = self.profile_of(skewed_imbalanced)
        for name in strategies.Strategy.experimental():
            assert "baseline" in self.reason(name, profile, "dummy")
        assert self.reason("default", profile, "dummy") is None

    def test_feature_strategies_follow_model_family(self, skewed_imbalanced):
        profile = self.profile_of(skewed_imbalanced)
        assert self.reason("log_skewed", profile, "logistic_regression") is None
        assert "tree splits" in self.reason(
            "log_skewed", profile, "random_forest"
        )
        assert (
            self.reason("interactions", profile, "logistic_regression") is None
        )
        assert "non-linear" in self.reason(
            "interactions", profile, "random_forest"
        )

    def test_log_skewed_needs_a_skewed_feature(self, balanced):
        assert "no right-skewed" in self.reason(
            "log_skewed", self.profile_of(balanced), "logistic_regression"
        )

    def test_interaction_feature_count_limits(self):
        rng = numpy.random.default_rng(2)
        wide = pandas.DataFrame(
            {f"f{i}": rng.normal(size=100) for i in range(14)}
        )
        wide["y"] = rng.integers(0, 2, 100)
        assert "outside" in self.reason(
            "interactions", self.profile_of(wide), "logistic_regression"
        )
        narrow = wide[["f0", "y"]]
        assert "outside" in self.reason(
            "interactions", self.profile_of(narrow), "logistic_regression"
        )

    def test_builds_produce_fittable_candidates(self, skewed_imbalanced):
        import importlib.util

        profile = self.profile_of(skewed_imbalanced)
        plan = profile.plan
        features = skewed_imbalanced.drop(columns="y")
        target = skewed_imbalanced["y"]
        has_sampling = importlib.util.find_spec("imblearn") is not None
        for name in strategies.Strategy.registry:
            if (
                name in {"smote", "borderline_smote", "adasyn"}
                and not has_sampling
            ):
                continue
            if name in {"rare_target_weighting", "target_transform"}:
                continue  # regression only; covered by their own tests
            adapter = REGISTRY.get("logistic_regression")
            candidate = strategies.Strategy.lookup(name).build(
                plan, adapter, tasks.Task.BINARY, 0
            )
            candidate.fit(features, target)
            assert candidate.predict_proba(features).shape == (400, 2), name

    def test_resampling_strategy_wraps_the_pipeline(self, skewed_imbalanced):
        plan = self.profile_of(skewed_imbalanced).plan
        candidate = strategies.Strategy.lookup("random_undersample").build(
            plan, REGISTRY.get("random_forest"), tasks.Task.BINARY, 3
        )
        assert isinstance(candidate, resampling.Resampled)
        assert candidate.random_state == 3

    def test_class_weight_is_injected_over_other_params(
        self, skewed_imbalanced
    ):
        plan = self.profile_of(skewed_imbalanced).plan
        candidate = strategies.Strategy.lookup("class_weight").build(
            plan,
            REGISTRY.get("logistic_regression"),
            tasks.Task.BINARY,
            0,
            {"C": 0.5},
        )
        model = candidate.named_steps["model"]
        assert model.class_weight == "balanced" and model.C == 0.5

    def test_registry_and_unknown_strategy(self):
        assert strategies.Strategy.experimental() == (
            "log_skewed",
            "rare_target_weighting",
            "target_encoding",
            "interactions",
            "construct_features",
            "select_features",
            "missing_indicators",
            "iterative_imputation",
            "target_transform",
            "class_weight",
            "random_oversample",
            "random_undersample",
            "calibrated",
            "jitter_augment",
            "copula_augment",
            "borderline_smote",
            "smote",
            "adasyn",
        )
        assert "jitter_augment" not in strategies.Strategy.defaults()
        with pytest.raises(errors.ConfigError, match="unknown strategy"):
            strategies.Strategy.lookup("nope")

    @staticmethod
    def smote_profile():
        rng = numpy.random.default_rng(5)
        frame = pandas.DataFrame(
            {"a": rng.normal(size=500), "b": rng.normal(size=500)}
        )
        frame["y"] = (rng.random(500) < 0.08).astype(int)
        frame.loc[frame.y == 1, "a"] += 1.5
        return frame, TestStrategies.profile_of(frame)

    def test_smote_family_needs_the_sampling_extra_numeric_features_and_imbalance(
        self,
        balanced,
    ):
        imblearn = pytest.importorskip("imblearn")
        assert imblearn
        frame, profile = self.smote_profile()
        for name in ("smote", "borderline_smote", "adasyn"):
            assert self.reason(name, profile, "random_forest") is None
            assert "balanced enough" in self.reason(
                name, self.profile_of(balanced), "random_forest"
            )
        mixed = frame.assign(cat=numpy.where(frame.a > 0, "p", "q"))
        assert "one-hot" in self.reason(
            "smote", self.profile_of(mixed), "random_forest"
        )
        single = frame[["a", "y"]]
        assert "two numeric" in self.reason(
            "smote", self.profile_of(single), "random_forest"
        )

    def test_smote_without_the_extra_explains_itself(self, monkeypatch):
        profile = self.smote_profile()[1]
        monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
        assert "sampling" in self.reason("smote", profile, "random_forest")

    @pytest.mark.parametrize("name", ["smote", "borderline_smote", "adasyn"])
    def test_smote_candidates_fit_and_resample_only_the_training_fold(
        self, name
    ):
        pytest.importorskip("imblearn")
        frame, profile = self.smote_profile()
        adapter = REGISTRY.get("logistic_regression")
        candidate = strategies.Strategy.lookup(name).build(
            profile.plan, adapter, tasks.Task.BINARY, 0
        )
        assert isinstance(candidate, resampling.Preprocessed)
        features, target = frame.drop(columns="y"), frame["y"]
        candidate.fit(features.iloc[:350], target.iloc[:350])
        held = features.iloc[350:]
        assert candidate.predict_proba(held).shape == (150, 2)
        assert candidate.predict(held).shape == (150,)

    def test_jitter_is_opt_in_and_only_perturbs_synthetic_numeric_rows(self):
        assert "jitter_augment" in strategies.Strategy.optionals()
        assert "jitter_augment" not in strategies.Strategy.defaults()
        rng = numpy.random.default_rng(6)
        features = pandas.DataFrame(
            {"a": rng.normal(size=200), "c": rng.choice(["x", "y"], 200)}
        )
        target = pandas.Series([1] * 20 + [0] * 180)
        sampled, labels = resampling.Jittered(0.1).resample(features, target, 0)
        assert labels.value_counts().to_dict() == {0: 180, 1: 180}
        originals = set(features["a"].round(12))
        synthetic = ~sampled["a"].round(12).isin(originals)
        assert (
            synthetic.sum() >= 150
        )  # nearly all extra minority rows are jittered
        assert set(sampled["c"]) <= {"x", "y"}  # categoricals copied untouched
        assert (labels[synthetic] == 1).all()
        assert sampled["a"].std() < 1.5 * features["a"].std()

    @staticmethod
    def ratio_problem(rows=900, seed=3):
        rng = numpy.random.default_rng(seed)
        frame = pandas.DataFrame(
            {
                "price": rng.uniform(1, 10, rows),
                "quantity": rng.uniform(1, 10, rows),
                "noise": rng.normal(size=rows),
            }
        )
        frame["y"] = (frame.price / frame.quantity > 1).astype(int)
        return frame

    @staticmethod
    def wide_problem(rows=800, noise_columns=10, seed=4):
        rng = numpy.random.default_rng(seed)
        frame = pandas.DataFrame(
            {f"n{i}": rng.normal(size=rows) for i in range(noise_columns)}
        )
        frame["s0"] = rng.normal(size=rows)
        frame["s1"] = rng.normal(size=rows)
        frame["y"] = (
            frame.s0 + frame.s1 + rng.normal(0, 0.5, rows) > 0
        ).astype(int)
        return frame

    @staticmethod
    def cross_validated(frame, strategy_name, model):
        from sklearn import model_selection

        profile = TestStrategies.profile_of(frame)
        strategy = strategies.Strategy.lookup(strategy_name)
        estimator = strategy.build(
            profile.plan, REGISTRY.get(model), tasks.Task.BINARY, 0
        )
        return model_selection.cross_val_score(
            estimator,
            frame.drop(columns="y"),
            frame["y"],
            cv=4,
            scoring="roc_auc",
        ).mean()

    def test_constructed_ratios_let_a_linear_model_learn_a_ratio_target(self):
        from sklearn import model_selection

        rng = numpy.random.default_rng(5)
        frame = pandas.DataFrame(
            {
                "price": rng.uniform(1, 10, 900),
                "quantity": rng.uniform(1, 10, 900),
                "noise": rng.normal(size=900),
            }
        )
        frame["y"] = frame.price / frame.quantity + rng.normal(0, 0.05, 900)
        spec = tasks.Config(data=tasks.Dataset(uri="m", target="y"))
        profile = profiler.Profiler(spec).profile(
            frame,
            tabular.Snapshot(frame=frame).manifest("y"),
            tasks.Task.REGRESSION,
        )

        def r2(name):
            estimator = strategies.Strategy.lookup(name).build(
                profile.plan,
                REGISTRY.get("ridge"),
                tasks.Task.REGRESSION,
                0,
            )
            return model_selection.cross_val_score(
                estimator,
                frame.drop(columns="y"),
                frame["y"],
                cv=4,
                scoring="r2",
            ).mean()

        assert r2("construct_features") > r2("default") + 0.2

    def test_feature_selection_keeps_the_signal_and_drops_noise_columns(self):
        frame = self.wide_problem()
        profile = self.profile_of(frame)
        pipeline = strategies.Strategy.lookup("select_features").build(
            profile.plan,
            REGISTRY.get("logistic_regression"),
            tasks.Task.BINARY,
            0,
        )

        pipeline.fit(frame.drop(columns="y"), frame["y"])
        kept = pipeline.named_steps["select"].support_

        assert kept.sum() < 8
        names = list(pipeline.named_steps["prep"].get_feature_names_out())
        kept_names = [n for n, flag in zip(names, kept, strict=True) if flag]
        assert {"s0", "s1"} <= set(kept_names)

    def test_selection_scores_as_well_as_the_full_set_with_fewer_features(self):
        frame = self.wide_problem()

        full = self.cross_validated(frame, "default", "logistic_regression")
        chosen = self.cross_validated(
            frame, "select_features", "logistic_regression"
        )

        assert chosen >= full - 0.01

    def test_applicability_of_the_feature_strategies_is_explained(self):
        single = pandas.DataFrame({"a": numpy.arange(100.0), "y": [0, 1] * 50})
        profile = self.profile_of(single)

        assert "fewer than two numeric" in self.reason(
            "construct_features", profile, "logistic_regression"
        )
        assert "fewer than 6 features" in self.reason(
            "select_features", profile, "logistic_regression"
        )
        assert (
            self.reason(
                "select_features",
                self.profile_of(self.wide_problem()),
                "logistic_regression",
            )
            is None
        )
        assert "baseline" in self.reason(
            "construct_features", self.profile_of(self.ratio_problem()), "dummy"
        )

    @staticmethod
    def gappy_problem(rows=900, seed=7):
        rng = numpy.random.default_rng(seed)
        base = rng.normal(size=rows)
        frame = pandas.DataFrame(
            {
                "a": base,
                "b": base * 2 + rng.normal(0, 0.1, rows),
                "c": rng.normal(size=rows),
            }
        )
        frame["y"] = (frame.b + rng.normal(0, 0.3, rows) > 0).astype(int)
        holes = rng.random(rows) < 0.3
        frame.loc[holes, "b"] = numpy.nan
        return frame, holes

    @staticmethod
    def informative_gap_problem(rows=900, seed=7):
        """Like `gappy_problem`, but the gaps in `b` follow the outcome."""
        frame = TestStrategies.gappy_problem(rows, seed)[0]
        restored = TestStrategies.gappy_problem(rows, seed)[0]
        rng = numpy.random.default_rng(seed + 1)
        frame["b"] = restored["b"].fillna(0.0) + restored["a"] * 2
        frame.loc[(frame.y == 1) & (rng.random(rows) < 0.5), "b"] = numpy.nan
        return frame

    def test_missing_indicators_append_a_flag_for_features_with_informative_gaps(
        self,
    ):
        frame = self.informative_gap_problem()
        profile = self.profile_of(frame)
        pipeline = strategies.Strategy.lookup("missing_indicators").build(
            profile.plan,
            REGISTRY.get("logistic_regression"),
            tasks.Task.BINARY,
            0,
        )

        pipeline.fit(frame.drop(columns="y"), frame["y"])
        width = (
            pipeline.named_steps["prep"]
            .transform(frame.drop(columns="y"))
            .shape[1]
        )

        assert width == 4

    def test_iterative_imputation_recovers_values_better_than_the_median(self):
        frame, holes = self.gappy_problem()
        truth = frame.copy()
        rng = numpy.random.default_rng(7)
        base = rng.normal(size=len(frame))
        truth["b"] = base * 2 + rng.normal(0, 0.1, len(frame))
        profile = self.profile_of(frame)

        def error(strategy):
            pipeline = strategies.Strategy.lookup(strategy).build(
                profile.plan,
                REGISTRY.get("logistic_regression"),
                tasks.Task.BINARY,
                0,
            )
            pipeline.fit(frame.drop(columns="y"), frame["y"])
            names = list(pipeline.named_steps["prep"].get_feature_names_out())
            matrix = pipeline.named_steps["prep"].transform(
                frame.drop(columns="y")
            )
            return matrix, names

        matrix, names = error("iterative_imputation")
        filled = matrix[:, names.index("b")][holes]
        partner = matrix[:, names.index("a")][holes]
        assert abs(numpy.corrcoef(filled, partner)[0, 1]) > 0.9
        default_matrix, default_names = error("default")
        flat = default_matrix[:, default_names.index("b")][holes]
        assert numpy.std(flat) < 0.01

    def test_feature_strategies_for_gaps_are_not_offered_when_the_model_copes(
        self,
    ):
        frame = self.informative_gap_problem()
        profile = self.profile_of(frame)
        complete = self.profile_of(
            frame.drop(columns="y").fillna(0).assign(y=frame.y)
        )
        random_gaps = self.profile_of(self.gappy_problem()[0])

        assert "natively" in self.reason(
            "missing_indicators", profile, "lightgbm"
        )
        assert (
            self.reason("missing_indicators", profile, "logistic_regression")
            is None
        )
        assert "associated with the target" in self.reason(
            "missing_indicators", random_gaps, "logistic_regression"
        )
        assert "no numeric feature is missing" in self.reason(
            "iterative_imputation", complete, "logistic_regression"
        )

    def test_target_transform_helps_a_linear_model_on_a_long_tailed_target(
        self,
    ):
        from sklearn import model_selection

        rng = numpy.random.default_rng(9)
        frame = pandas.DataFrame({"x": rng.normal(size=1000)})
        frame["y"] = numpy.exp(1.2 * frame.x + rng.normal(0, 0.2, 1000))
        spec = tasks.Config(data=tasks.Dataset(uri="m", target="y"))
        profile = profiler.Profiler(spec).profile(
            frame,
            tabular.Snapshot(frame=frame).manifest("y"),
            tasks.Task.REGRESSION,
        )

        def mae(name):
            estimator = strategies.Strategy.lookup(name).build(
                profile.plan,
                REGISTRY.get("ridge"),
                tasks.Task.REGRESSION,
                0,
            )
            return -model_selection.cross_val_score(
                estimator,
                frame.drop(columns="y"),
                frame["y"],
                cv=4,
                scoring="neg_median_absolute_error",
            ).mean()

        assert mae("target_transform") < mae("default")
        assert (
            self.reason(
                "target_transform", profile, "ridge", tasks.Task.REGRESSION
            )
            is None
        )
        assert "regression technique" in self.reason(
            "target_transform", profile, "ridge", tasks.Task.BINARY
        )
