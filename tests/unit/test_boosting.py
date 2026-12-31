"""Tests for the optional boosting adapters."""

import pytest

from scmle.contracts import errors
from scmle.contracts import models
from scmle.contracts import tasks
from scmle.models import conformance
from scmle.models.boosting import boosters
from scmle.models.boosting import stopping
import scmle.models.registry
from scmle.models.sklearn import classical


class ClassStyleBooster(boosters.Booster):
    """A subclass declaring its data as class attributes (the old style)."""

    name = "class_style_booster"
    family = "boosting"
    library = "not_installed_pkg"
    requires = ("not_installed_pkg",)
    classifier = "Classifier"
    regressor = "Regressor"
    capabilities = models.Capabilities(tasks=tasks.STANDARD_TASKS)


class TestBoosting:
    """The boosting tests."""

    @pytest.mark.parametrize("library", ["lightgbm", "xgboost"])
    def test_adapters_pass_conformance_when_installed(self, library):
        pytest.importorskip(library)
        adapter = scmle.models.registry.Catalog.stock().get(library)
        conformance.Audit(adapter).comply()

    def test_adapters_are_rejected_not_failing_when_library_missing(
        self, monkeypatch
    ):
        # Enforces docs/DEPENDENCIES.md:12.
        # Enforces website/src/pages/docs/dependencies.astro:6.
        registry = scmle.models.registry.Catalog.stock()
        monkeypatch.setattr(
            boosters.XGBOOST, "requires", ("not_installed_pkg",)
        )
        compatible, rejected = registry.candidates(tasks.Task.BINARY)
        assert "missing dependency" in rejected["xgboost"]
        assert "xgboost" not in {a.name for a in compatible}

    def test_build_without_library_raises_config_error(self, monkeypatch):
        monkeypatch.setattr(
            boosters.XGBOOST, "requires", ("not_installed_pkg",)
        )
        with pytest.raises(errors.ConfigError, match="boosting"):
            boosters.XGBOOST.build(tasks.Task.BINARY, 0)

    def test_class_style_subclass_keeps_class_level_data(self):
        legacy = ClassStyleBooster()
        assert not legacy.available()
        assert legacy.fixed == {} and not legacy.relabel
        assert legacy.rounds == stopping.DEFAULT_ROUNDS
        assert boosters.CATBOOST.predictions
        assert not boosters.XGBOOST.predictions
        assert boosters.XGBOOST.relabel
        assert boosters.Booster.fixed == {}

    def test_only_lightgbm_overrides_categorical_params(self):
        assert boosters.LIGHTGBM.nominals([2]) == {"categorical_feature": [2]}
        assert boosters.XGBOOST.nominals([2]) == {}

    def test_params_override_fixed_params_and_seed_is_applied(self):
        pytest.importorskip("lightgbm")
        estimator = boosters.LIGHTGBM.build(
            tasks.Task.REGRESSION, 5, {"num_leaves": 9}
        )
        params = estimator.get_params()
        assert params["estimator__num_leaves"] == 9
        assert params["estimator__random_state"] == 5
        assert params["estimator__verbose"] == -1
        assert params["rounds"] == stopping.DEFAULT_ROUNDS

    def test_end_to_end_with_string_labels(self, multiclass_frame, tmp_path):
        pytest.importorskip("xgboost")
        pytest.importorskip("lightgbm")
        import support

        project = support.make_project(
            multiclass_frame,
            "y",
            task="classification",
            budget=300,
            directory=tmp_path,
        )
        result = project.run()
        names = {t.model for t in result.trials if t.status == "ok"}
        assert {"lightgbm", "xgboost"} <= names
        assert set(
            result.bundle.predict(multiclass_frame.drop(columns="y"))
        ) <= {
            "lo",
            "mid",
            "hi",
        }

    def test_label_encoded_classifier_roundtrips_string_labels(self):
        import numpy
        import pandas
        from sklearn import tree

        from scmle.preparation import wrappers

        rng = numpy.random.default_rng(0)
        features = pandas.DataFrame({"a": rng.normal(size=60)})
        labels = numpy.where(features.a > 0, "pos", "neg")
        model = wrappers.Encoded(tree.DecisionTreeClassifier()).fit(
            features, labels
        )
        assert list(model.classes_) == ["neg", "pos"]
        assert set(model.predict(features)) <= {"neg", "pos"}
        assert model.predict_proba(features).shape == (60, 2)
        assert model.score(features, labels) > 0.9

    def test_wrapper_survives_pickling_and_cloning(self):
        import pickle

        from sklearn import base
        from sklearn import tree

        from scmle.preparation import wrappers

        model = wrappers.Encoded(tree.DecisionTreeClassifier())
        assert base.clone(model).get_params()["estimator"] is not None
        assert pickle.loads(pickle.dumps(model)).estimator is not None

    def test_catboost_passes_conformance_when_installed(self):
        pytest.importorskip("catboost")
        adapter = scmle.models.registry.Catalog.stock().get("catboost")
        conformance.Audit(adapter).comply()

    def test_catboost_handles_string_labels_natively(
        self, multiclass_frame, tmp_path
    ):
        pytest.importorskip("catboost")
        import support

        from scmle.contracts import tasks

        only = tasks.Strategies(leaders=0)
        project = support.make_project(
            multiclass_frame,
            "y",
            task="classification",
            budget=600,
            directory=tmp_path,
            strategies=only,
        )
        plan = project.plan()
        assert "catboost" in plan.candidates
        result = project.run()
        assert {"catboost"} <= {
            t.model for t in result.trials if t.status == "ok"
        }
        assert set(
            result.bundle.predict(multiclass_frame.drop(columns="y"))
        ) <= {
            "lo",
            "mid",
            "hi",
        }

    def test_flat_prediction_wrapper_flattens_column_vectors(self):
        import numpy
        import pandas
        from sklearn import tree

        from scmle.preparation import wrappers

        class ColumnVectorTree(tree.DecisionTreeClassifier):
            def predict(self, features):
                return super().predict(features).reshape(-1, 1)

        rng = numpy.random.default_rng(0)
        features = pandas.DataFrame({"a": rng.normal(size=80)})
        target = pandas.Series((features.a > 0).astype(int))
        plain = ColumnVectorTree().fit(features, target)
        assert plain.predict(features).ndim == 2
        wrapped = wrappers.Flattener(ColumnVectorTree()).fit(features, target)
        assert wrapped.predict(features).shape == (80,)
        assert wrapped.predict_proba(features).shape == (80, 2)
        assert list(wrapped.classes_) == [0, 1]

    def test_catboost_multiclass_predictions_are_one_dimensional(
        self, multiclass_frame
    ):
        pytest.importorskip("catboost")
        from scmle.contracts import tasks

        adapter = scmle.models.registry.Catalog.stock().get("catboost")
        estimator = adapter.build(tasks.Task.MULTICLASS, 0, {"iterations": 20})
        features = multiclass_frame.drop(columns="y")
        estimator.fit(features, multiclass_frame["y"])
        assert estimator.predict(features).shape == (len(features),)

    @pytest.mark.parametrize(
        "task", [tasks.Task.MULTICLASS, tasks.Task.REGRESSION]
    )
    def test_untuned_histogram_boosting_shrinks_and_search_can_override(
        self, task
    ):
        adapter = scmle.models.registry.Catalog.stock().get(
            "hist_gradient_boosting"
        )
        assert (
            adapter.build(task, 0).learning_rate == classical.SHRINKAGE == 0.05
        )
        tuned = adapter.build(task, 0, {"learning_rate": 0.2})
        assert tuned.learning_rate == 0.2
