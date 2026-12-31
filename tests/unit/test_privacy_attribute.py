"""Tests for attribute inference (G10) and GLM row reconstruction (G12).

Attribute inference must find the planted leak of an overfit model that
memorised the sensitive column, and report imputation level on clean and
merely biased models. Reconstruction must rebuild rows from released
full-precision coefficients and fail to from noised ones.
"""

import dataclasses
import itertools

import numpy
import pandas
from sklearn import compose
from sklearn import linear_model
from sklearn import pipeline
from sklearn import preprocessing
from sklearn import tree

from scmle.contracts import data
from scmle.contracts import tasks
from scmle.evaluation import diagnostics
from scmle.evaluation.holistic import verdict
from scmle.evaluation.privacy import attribute
from tests import planted


class TestInference:
    def test_planted_overfit_leaks_the_attribute(self):
        found = verdict.Verdict.decode(
            attribute.Inference().compute(planted.Planted.overfit().inputs())
        )
        assert found.status is verdict.Status.FAIL
        assert found.low > attribute.Inference.lift
        assert found.detail["attack"] > found.detail["imputation"]

    def test_clean_and_biased_models_stay_at_imputation_level(self):
        for seed in range(3):
            for problem in (planted.Planted.binary, planted.Planted.biased):
                report = attribute.Inference().compute(
                    problem(seed=seed).inputs()
                )
                assert report["status"] == "pass", (problem.__name__, seed)

    def test_generalising_inference_through_a_categorical_passes(self):
        # The target is the group flipped in region "a" (the group is 1 in
        # 70% of rows, so a greedy split finds the region): a shallow tree
        # on many rows learns the rule, so querying it reveals the group as
        # well on non-members as on members (no memorisation), while the
        # population imputer, additive in the region and target, cannot.
        for seed in range(3):
            found = verdict.Verdict.decode(
                attribute.Inference().compute(Regions().inputs(seed))
            )
            assert abs(found.detail["gap"]) < 0.05, seed
            assert found.status is verdict.Status.PASS, seed

    def test_regression_is_covered(self):
        report = attribute.Inference().compute(
            planted.Planted.regression().inputs()
        )
        assert report["status"] == "pass"

    def test_without_sensitive_column_is_unassessable(self):
        inputs = planted.Planted.overfit().inputs(sensitive=())
        report = attribute.Inference().compute(inputs)
        assert report["status"] == "unassessable"

    def test_continuous_attribute_is_unassessable(self):
        inputs = planted.Planted.overfit().inputs(sensitive=("signal",))
        report = attribute.Inference().compute(inputs)
        assert report["status"] == "unassessable"
        assert "continuous" in report["reason"]

    def test_deadline_between_sides_is_truncated(self, monkeypatch):
        ticks = itertools.count()
        monkeypatch.setattr(
            diagnostics.Input, "clock", staticmethod(lambda: next(ticks))
        )
        inputs = planted.Planted.overfit().inputs(deadline=2.0)
        report = attribute.Inference().compute(inputs)
        assert report["status"] == "truncated"


class Regions:
    """A target fixed by the sensitive group and a categorical region."""

    def frame(self, rng: numpy.random.Generator, rows: int) -> pandas.DataFrame:
        """Draws rows of `group`, `region` and `signal`.

        Args:
            rng: The source.
            rows: Rows.

        Returns:
            The rows.
        """
        return pandas.DataFrame(
            {
                "group": (rng.random(rows) < 0.7).astype(int),
                "region": rng.choice(["a", "b"], rows),
                "signal": rng.normal(size=rows),
            }
        )

    def inputs(self, seed: int, rows: int = 2000) -> diagnostics.Input:
        """Fits a shallow tree on the members and builds the input.

        Args:
            seed: The seed.
            rows: Members, and non-members.

        Returns:
            The input, with `region` declared categorical.
        """
        rng = numpy.random.default_rng(seed)
        frames = [self.frame(rng, rows) for side in range(2)]
        targets = [
            pandas.Series(
                frame["group"].to_numpy() ^ (frame["region"] == "a").to_numpy()
            ).astype(int)
            for frame in frames
        ]
        model = pipeline.make_pipeline(
            compose.ColumnTransformer(
                [("region", preprocessing.OneHotEncoder(), ["region"])],
                remainder="passthrough",
            ),
            tree.DecisionTreeClassifier(
                max_depth=3, min_samples_leaf=50, random_state=seed
            ),
        ).fit(frames[0], targets[0])
        problem = planted.Planted(
            estimator=model,
            reference=frames[0],
            labels=targets[0],
            features=frames[1],
            target=targets[1],
            task=tasks.Task.BINARY,
            seed=seed,
        )
        plan = data.Blueprint(
            numeric=("group", "signal"), categorical=("region",)
        )
        return problem.inputs(plan=plan)


class Noised(linear_model.LogisticRegression):
    """A logistic regression released with noise on its coefficients.

    It stands in for an objective-perturbation (DP) release, the clean
    twin of a full-precision release.
    """

    def noise(self, scale: float, seed: int) -> "Noised":
        """Adds Laplace noise to the fitted coefficients.

        Args:
            scale: The Laplace scale.
            seed: The seed.

        Returns:
            Itself, noised.
        """
        rng = numpy.random.default_rng(seed)
        self.coef_ = self.coef_ + rng.laplace(0, scale, self.coef_.shape)
        self.intercept_ = self.intercept_ + rng.laplace(0, scale, 1)
        return self


class TestReconstruction:
    def test_full_precision_coefficients_rebuild_rows(self):
        for problem in (planted.Planted.binary, planted.Planted.regression):
            found = verdict.Verdict.decode(
                attribute.Reconstruction().compute(problem().inputs())
            )
            assert found.status is verdict.Status.FAIL, problem.__name__
            assert found.low > attribute.Reconstruction.rebuild

    def test_precise_solver_rebuilds_every_row(self):
        clean = planted.Planted.binary()
        model = linear_model.LogisticRegression(tol=1e-10, max_iter=10000)
        model.fit(clean.reference, clean.labels)
        inputs = clean.inputs(estimator=model)
        report = attribute.Reconstruction().compute(inputs)
        assert report["statistic"] == 1.0

    def test_noised_coefficients_pass(self):
        for seed in range(3):
            clean = planted.Planted.binary(seed=seed)
            model = Noised().fit(clean.reference, clean.labels)
            inputs = clean.inputs(estimator=model.noise(0.5, seed))
            report = attribute.Reconstruction().compute(inputs)
            assert report["status"] == "pass", seed

    def test_non_glm_is_unassessable(self):
        report = attribute.Reconstruction().compute(
            planted.Planted.overfit().inputs()
        )
        assert report["status"] == "unassessable"

    def test_penalties_without_closed_form_are_unassessable(self):
        clean = planted.Planted.binary()
        for model in (
            linear_model.LogisticRegression(class_weight="balanced"),
            linear_model.LogisticRegression(solver="liblinear"),
            linear_model.LinearRegression(fit_intercept=False),
        ):
            model.fit(clean.reference, clean.labels)
            report = attribute.Reconstruction().compute(
                clean.inputs(estimator=model)
            )
            assert report["status"] == "unassessable"

    def test_columns_that_are_not_the_model_inputs_are_unassessable(self):
        clean = planted.Planted.binary()
        model = linear_model.LogisticRegression().fit(
            clean.reference.to_numpy(), clean.labels
        )
        extra = clean.reference.assign(more=1.0)
        report = attribute.Reconstruction().compute(
            clean.inputs(estimator=model, reference=extra)
        )
        assert report["status"] == "unassessable"
        assert "one numeric column per coefficient" in report["reason"]

    def test_deadline_mid_targets_is_truncated(self, monkeypatch):
        ticks = itertools.count()
        monkeypatch.setattr(
            diagnostics.Input, "clock", staticmethod(lambda: next(ticks))
        )
        inputs = planted.Planted.regression().inputs(deadline=10.0)
        found = attribute.Reconstruction().compute(inputs)
        assert found["status"] == "truncated"
        assert 0 < found["detail"]["done"] < found["detail"]["planned"]

    def test_ridge_penalty_is_read(self):
        value = planted.Planted.regression()
        model = linear_model.Ridge(alpha=50.0).fit(
            value.reference, value.labels
        )
        frame = dataclasses.replace(value, estimator=model)
        report = attribute.Reconstruction().compute(frame.inputs())
        assert report["statistic"] > 0.9
        assert isinstance(value.reference, pandas.DataFrame)
