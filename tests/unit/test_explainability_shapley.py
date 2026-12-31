"""Tests for the Shapley explainer layer (scmle.explainability.shapley).

The explainers, links and the attribution record the H0-H17 probes read:
TreeSHAP is chosen for trees and the permutation explainer otherwise, a
tree output with no link falls through to the permutation explainer, the
values add up in the declared link, and non-numeric columns survive the
masker's float encoding.
"""

import numpy
import pandas
import pytest
from sklearn import compose
from sklearn import ensemble
from sklearn import linear_model
from sklearn import pipeline
from sklearn import preprocessing

from scmle.contracts import tasks
from scmle.explainability import codec
from scmle.explainability import shapley
from tests import planted


class TestExplainer:
    def test_trees_get_treeshap_and_others_the_permutation_explainer(self):
        forest = planted.Planted.overfit()
        linear = planted.Planted.binary()
        mode = shapley.Mode.INTERVENTIONAL
        assert isinstance(
            shapley.Explainer.choose(forest.estimator, mode, forest.task),
            shapley.Tree,
        )
        assert isinstance(
            shapley.Explainer.choose(linear.estimator, mode, linear.task),
            shapley.Permutation,
        )

    def test_tree_output_without_a_link_falls_through(self):
        # Multiclass boosting reports per-class log-odds, which no link
        # reads back from the estimator, so the permutation explainer runs.
        problem = planted.Planted.multiclass()
        model = ensemble.GradientBoostingClassifier(
            n_estimators=10, random_state=0
        ).fit(problem.reference, problem.labels)
        chosen = shapley.Explainer.choose(
            model, shapley.Mode.INTERVENTIONAL, problem.task
        )
        assert isinstance(chosen, shapley.Permutation)

    def test_permutation_refuses_the_observational_mode(self):
        explainer = shapley.Permutation(shapley.Mode.OBSERVATIONAL)
        reason = explainer.refusal(object(), tasks.Task.BINARY)
        assert "observational" in reason

    def test_task_without_a_natural_link_is_refused(self):
        explainer = shapley.Permutation()
        assert "survival" in explainer.refusal(object(), tasks.Task.SURVIVAL)

    @pytest.mark.parametrize("mode", list(shapley.Mode))
    def test_treeshap_adds_up_in_both_modes(self, mode):
        problem = planted.Planted.overfit()
        frame = problem.features.iloc[:20]
        found = shapley.Tree(mode).explain(
            problem.estimator,
            frame,
            problem.reference.iloc[:50],
            problem.task,
        )
        assert found.phi.shape == (20, 3, 1)
        assert found.link.name == "probability"
        assert found.mode is mode
        assert found.residual(problem.estimator, frame).max() < 1e-6

    def test_boosted_trees_add_up_in_log_odds(self):
        problem = planted.Planted.binary()
        model = ensemble.GradientBoostingClassifier(
            n_estimators=20, random_state=0
        ).fit(problem.reference, problem.labels)
        frame = problem.features.iloc[:20]
        found = shapley.Tree().explain(
            model, frame, problem.reference.iloc[:50], problem.task
        )
        assert found.link.name == "logit"
        assert found.residual(model, frame).max() < 1e-6

    def test_permutation_follows_its_seed_not_the_global_state(self):
        problem = planted.Planted.binary()
        frame = problem.features.iloc[:5]
        background = problem.reference.iloc[:30]
        found = {
            seed: shapley.Permutation(seed=seed)
            .explain(problem.estimator, frame, background, problem.task)
            .phi
            for seed in (0, 1)
        }
        assert not numpy.allclose(found[0], found[1])
        # the global generator shap reseeds is the state under test
        numpy.random.seed(7)  # noqa: NPY002 -- under test
        expected = numpy.random.random()  # noqa: NPY002 -- under test
        numpy.random.seed(7)  # noqa: NPY002 -- under test
        shapley.Permutation(seed=3).explain(
            problem.estimator, frame, background, problem.task
        )
        assert numpy.random.random() == expected  # noqa: NPY002 -- under test

    def test_choose_passes_the_seed_on(self):
        linear = planted.Planted.binary()
        chosen = shapley.Explainer.choose(
            linear.estimator, shapley.Mode.INTERVENTIONAL, linear.task, seed=5
        )
        assert chosen.seed == 5

    def test_permutation_adds_up_for_each_task(self):
        for problem in (
            planted.Planted.binary(),
            planted.Planted.multiclass(),
            planted.Planted.regression(),
        ):
            frame = problem.features.iloc[:10]
            found = shapley.Permutation().explain(
                problem.estimator,
                frame,
                problem.reference.iloc[:30],
                problem.task,
            )
            assert found.residual(problem.estimator, frame).max() < 1e-9
        assert found.link.name == "value"


class TestAttribution:
    def test_join_stacks_rows_and_magnitude_averages_them(self):
        link = shapley.Value()
        parts = [
            shapley.Attribution.shape(
                numpy.full((2, 3), sign),
                numpy.zeros(2),
                link,
                features=("a", "b", "c"),
                method="demo",
                mode=shapley.Mode.INTERVENTIONAL,
            )
            for sign in (1.0, -3.0)
        ]
        joined = shapley.Attribution.join(parts)
        assert joined.phi.shape == (4, 3, 1)
        assert numpy.allclose(joined.magnitude(), 2.0)
        assert numpy.allclose(joined.total()[:, 0], [3, 3, -9, -9])

    def test_two_class_outputs_keep_the_positive_class(self):
        found = shapley.Attribution.shape(
            numpy.ones((4, 2, 2)),
            numpy.ones((4, 2)),
            shapley.Probability(),
            features=("a", "b"),
            method="demo",
            mode=shapley.Mode.INTERVENTIONAL,
        )
        assert found.phi.shape == (4, 2, 1)
        assert found.base.shape == (4, 1)


class TestLink:
    def test_loss_is_cross_entropy_or_squared_error(self):
        binary = planted.Planted.binary()
        rows = binary.features.iloc[:5]
        target = binary.target.iloc[:5]
        probability = binary.estimator.predict_proba(rows)
        expected = -numpy.log(probability[numpy.arange(5), target.to_numpy()])
        found = shapley.Probability().loss(binary.estimator, rows, target)
        assert numpy.allclose(found, expected)
        assert numpy.allclose(
            shapley.Logit().loss(binary.estimator, rows, target), expected
        )
        regression = planted.Planted.regression()
        rows = regression.features.iloc[:5]
        squared = shapley.Value().loss(
            regression.estimator, rows, regression.target.iloc[:5]
        )
        error = regression.target.iloc[:5] - regression.estimator.predict(rows)
        assert numpy.allclose(squared, error.to_numpy() ** 2)


class TestCodec:
    def test_string_columns_round_trip_and_explain(self):
        problem = planted.Planted.binary()
        reference = problem.reference.assign(
            colour=numpy.where(problem.reference.signal > 0, "red", "blue")
        )
        frame = problem.features.assign(
            colour=numpy.where(problem.features.signal > 0, "red", "blue")
        ).iloc[:8]
        coder = codec.Codec.fit(pandas.concat([frame, reference]))
        decoded = coder.decode(coder.encode(frame))
        pandas.testing.assert_frame_equal(decoded, frame.reset_index(drop=True))
        model = pipeline.make_pipeline(
            compose.make_column_transformer(
                (preprocessing.OneHotEncoder(), ["colour"]),
                remainder="passthrough",
            ),
            linear_model.LogisticRegression(),
        ).fit(reference, problem.labels)
        found = shapley.Permutation().explain(
            model, frame, reference.iloc[:30], problem.task
        )
        assert found.features[-1] == "colour"
        assert found.residual(model, frame).max() < 1e-9
