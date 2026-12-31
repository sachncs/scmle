"""Tests for the H4, H5 and H17 probes (scmle.explainability.faithfulness).

The planted defects: attributions shuffled across features (H4 must find
them no better than random orders), attributions whose ranking is
inverted (H5's removal must find them worse than random removal) and a
model fitted to labels with no signal (A3/H17: no feature beats the
shadow columns). Each probe runs on a small row budget; the deadline runs on a
tick clock.
"""

import dataclasses
import itertools

import numpy
import pandas
from sklearn import compose
from sklearn import linear_model
from sklearn import pipeline

from scmle.evaluation import diagnostics
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict
from scmle.explainability import faithfulness
from scmle.explainability import shapley
from tests import planted


class Shuffled(shapley.Permutation):
    """The permutation explainer with each row's values shuffled."""

    def explain(self, estimator, frame, background, task):
        """Permutes the feature axis of every row independently."""
        found = super().explain(estimator, frame, background, task)
        rng = numpy.random.default_rng(len(frame))
        return dataclasses.replace(found, phi=rng.permuted(found.phi, axis=1))


class Inverted(shapley.Permutation):
    """The permutation explainer with every |phi| replaced by its inverse."""

    def explain(self, estimator, frame, background, task):
        """Ranks the weakest features first."""
        found = super().explain(estimator, frame, background, task)
        return dataclasses.replace(
            found, phi=1.0 / (numpy.abs(found.phi) + 1e-9)
        )


class Deletion(faithfulness.Deletion):
    """H4 on 40 rows."""

    rows = 40


class Removal(faithfulness.Removal):
    """H5 on 40 rows."""

    rows = 40


class Ticks:
    """Replaces the deadline clock with a counter of reads."""

    def install(self, monkeypatch):
        """Makes every clock read return the next integer."""
        counter = itertools.count()
        monkeypatch.setattr(
            diagnostics.Input, "clock", staticmethod(lambda: next(counter))
        )


class Noise:
    """A binary problem whose labels carry no signal."""

    def build(self, seed):
        """Coin-flip labels and a logistic regression on them."""
        draw = planted.Draw(seed, 400)
        labels = pandas.Series(draw.rng.integers(0, 2, 800))
        model = linear_model.LogisticRegression()
        return planted.Planted.split(draw, labels, model, defect="noise")


class TestRegistry:
    def test_every_probe_registers_under_its_id(self):
        for name, kind in (
            ("H4", faithfulness.Deletion),
            ("H5", faithfulness.Removal),
            ("A3", faithfulness.Value),
            ("H17", faithfulness.Value),
        ):
            assert kind in probe.Probe.registry[name]


class TestFiller:
    def test_masked_cells_take_the_mean_and_others_stay(self):
        frame = pandas.DataFrame({"a": [1, 2, 3], "b": ["x", "x", "y"]})
        filler = faithfulness.Filler.fit(frame)
        mask = numpy.array([[True, True], [False, False], [True, False]])
        filled = filler.apply(frame, mask)
        assert filled["a"].tolist() == [2.0, 2.0, 2.0]
        assert filled["b"].tolist() == ["x", "x", "y"]


class TestDeletion:
    def test_shuffled_attributions_are_no_better_than_random(self):
        found = verdict.Verdict.decode(
            Deletion(Shuffled()).compute(planted.Planted.binary().inputs())
        )
        assert found.status is verdict.Status.FAIL
        assert found.statistic > faithfulness.Deletion.faithfulness

    def test_clean_twins_beat_random_orders(self):
        for problem in (
            planted.Planted.binary(seed=1),
            planted.Planted.overfit(seed=1),
            planted.Planted.regression(seed=1),
        ):
            report = Deletion().compute(problem.inputs())
            assert report["status"] == "pass", problem.task
            assert report["detail"]["gain"] > 0
            assert 0.0 <= report["detail"]["offmanifold"] <= 1.0

    def test_single_feature_is_unassessable(self):
        problem = planted.Planted.binary()
        model = linear_model.LogisticRegression().fit(
            problem.reference[["signal"]], problem.labels
        )
        inputs = dataclasses.replace(
            problem,
            estimator=model,
            reference=problem.reference[["signal"]],
            features=problem.features[["signal"]],
        ).inputs()
        report = Deletion().compute(inputs)
        assert report["status"] == "unassessable"
        assert "two features" in report["reason"]

    def test_deadline_mid_scoring_is_truncated(self, monkeypatch):
        Ticks().install(monkeypatch)
        inputs = planted.Planted.binary().inputs(deadline=7.0)
        found = verdict.Verdict.decode(Deletion().compute(inputs))
        assert found.status is verdict.Status.TRUNCATED
        assert 0 < found.detail["done"] < found.detail["planned"] == 40
        assert found.statistic is not None


class TestRemoval:
    def test_inverted_ranking_removes_less_than_random(self):
        for seed in range(3):
            report = Removal(Inverted()).compute(
                planted.Planted.binary(seed).inputs()
            )
            assert report["status"] == "fail", seed
            assert report["detail"]["abc"] < 0

    def test_clean_twins_beat_random_removal(self):
        for seed in range(2):
            report = Removal().compute(planted.Planted.binary(seed).inputs())
            assert report["status"] == "pass", seed
            assert report["detail"]["low"] > 0

    def test_missing_labels_is_unassessable(self):
        inputs = planted.Planted.binary().inputs(labels=None)
        report = Removal().compute(inputs)
        assert report["status"] == "unassessable"
        assert "labels" in report["reason"]

    def test_deadline_mid_refits_is_truncated(self, monkeypatch):
        Ticks().install(monkeypatch)
        inputs = planted.Planted.binary().inputs(deadline=8.0)
        found = verdict.Verdict.decode(Removal().compute(inputs))
        assert found.status is verdict.Status.TRUNCATED
        assert 0 < found.detail["done"] < found.detail["planned"]


class TestValue:
    def test_noise_labels_leave_no_feature_of_value(self):
        for seed in range(3):
            found = verdict.Verdict.decode(
                faithfulness.Value().compute(Noise().build(seed).inputs())
            )
            assert found.status is verdict.Status.FAIL, seed
            assert found.statistic == 0
            assert found.correction is verdict.Correction.HOLM

    def test_clean_twins_find_the_signal(self):
        for problem in (
            planted.Planted.binary(seed=1),
            planted.Planted.multiclass(seed=1),
            planted.Planted.regression(seed=1),
        ):
            report = faithfulness.Value().compute(problem.inputs())
            assert report["status"] == "pass", problem.task
            ranked = {
                item["feature"]: item["valuable"]
                for item in report["detail"]["features"]
            }
            assert ranked["signal"] and not ranked["noise"]

    def test_missing_development_rows_is_unassessable(self):
        inputs = planted.Planted.binary().inputs(reference=None, labels=None)
        report = faithfulness.Value().compute(inputs)
        assert report["status"] == "unassessable"
        assert "development rows" in report["reason"]

    def test_feature_pvalues_are_holm_adjusted_and_named_pvalue(self):
        report = faithfulness.Value().compute(
            planted.Planted.binary(seed=2).inputs()
        )
        assert report["ids"] == ["A3", "H17"]
        for item in report["detail"]["features"]:
            assert 0.0 <= item["pvalue"] <= 1.0
            assert item["valuable"] == (item["pvalue"] <= faithfulness.ALPHA)

    def test_pipeline_dropping_the_shadows_is_unassessable(self):
        problem = planted.Planted.binary(seed=1)
        columns = list(problem.features.columns)
        model = pipeline.make_pipeline(
            compose.make_column_transformer(
                ("passthrough", columns), remainder="drop"
            ),
            linear_model.LogisticRegression(),
        ).fit(problem.reference, problem.labels)
        report = faithfulness.Value().compute(
            dataclasses.replace(problem, estimator=model).inputs()
        )
        assert report["status"] == "unassessable"
        assert "shadow" in report["reason"]

    def test_unclonable_model_is_unassessable(self):
        report = faithfulness.Value().compute(
            planted.Planted.miscalibrated().inputs()
        )
        assert report["status"] == "unassessable"
        assert "cloned" in report["reason"]

    def test_deadline_mid_permutation_is_truncated(self, monkeypatch):
        Ticks().install(monkeypatch)
        inputs = planted.Planted.binary().inputs(deadline=2.0)
        found = verdict.Verdict.decode(faithfulness.Value().compute(inputs))
        assert found.status is verdict.Status.TRUNCATED
        assert found.detail["done"] < found.detail["planned"]
