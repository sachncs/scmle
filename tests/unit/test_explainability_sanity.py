"""Tests for the H0, H1, H7 and H15 probes (scmle.explainability.sanity).

Each probe runs on the planted problems of `tests.planted` with a small
row budget (subclasses that declare no ids, so nothing new registers).
The planted defects here are broken explainers: a stale base value or a
mislabelled link (H1), a model-independent explainer (H7), a reversed
ranking (H15) and an ID-like shortcut the attributions must expose (H0).
The deadline runs on a tick clock (`diagnostics.Input.clock`).
"""

import dataclasses
import itertools

import numpy
import pytest
from sklearn import ensemble
from sklearn import linear_model

from scmle.contracts import tasks
from scmle.evaluation import diagnostics
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict
from scmle.explainability import sanity
from scmle.explainability import shapley
from tests import planted


class Stale(shapley.Tree):
    """TreeSHAP with its base value shifted by 0.05 (a stale baseline)."""

    def explain(self, estimator, frame, background, task):
        """Shifts the base value of TreeSHAP's attribution."""
        found = super().explain(estimator, frame, background, task)
        return dataclasses.replace(found, base=found.base + 0.05)


class Mislinked(shapley.Tree):
    """TreeSHAP whose log-odds values claim the probability link."""

    def explain(self, estimator, frame, background, task):
        """Relabels the link of TreeSHAP's attribution."""
        found = super().explain(estimator, frame, background, task)
        return dataclasses.replace(found, link=shapley.Probability())


class Blind(shapley.Permutation):
    """A model-independent explainer: variance times |x - mean|."""

    def explain(self, estimator, frame, background, task):
        """Attributes by distance from the background mean only."""
        centre = background.mean().to_numpy()
        spread = background.var().to_numpy()
        phi = spread * numpy.abs(frame.to_numpy(dtype=float) - centre)
        return shapley.Attribution(
            phi=phi[:, :, None],
            base=numpy.zeros((len(frame), 1)),
            features=tuple(frame.columns),
            link=shapley.Probability(),
            method="blind",
            mode=self.mode,
        )


class Reversed(shapley.Permutation):
    """The permutation explainer with its features' values reversed."""

    def explain(self, estimator, frame, background, task):
        """Reverses the feature axis of the attribution."""
        found = super().explain(estimator, frame, background, task)
        return dataclasses.replace(found, phi=found.phi[:, ::-1, :])


class Shapley(sanity.Shapley):
    """H0 on 60 rows."""

    rows = 60


class Additivity(sanity.Additivity):
    """H1 on 40 rows."""

    rows = 40


class Randomization(sanity.Randomization):
    """H7 on 40 rows."""

    rows = 40


class Agreement(sanity.Agreement):
    """H15 on 60 rows."""

    rows = 60


class Ticks:
    """Replaces the deadline clock with a counter of reads."""

    def install(self, monkeypatch):
        """Makes every clock read return the next integer."""
        counter = itertools.count()
        monkeypatch.setattr(
            diagnostics.Input, "clock", staticmethod(lambda: next(counter))
        )


class Graded:
    """A binary problem with six features of graded effect."""

    def build(self, seed):
        """Effects 2, 1, 0.5 and 0 on x0..x3, plus signal, noise, group."""
        draw = planted.Draw(seed, 300)
        for index in range(4):
            draw.frame[f"x{index}"] = draw.rng.normal(size=600)
        frame = draw.frame
        shift = 2.0 * frame.x0 + 1.0 * frame.x1 + 0.5 * frame.x2
        model = linear_model.LogisticRegression()
        return planted.Planted.split(draw, draw.label(0.5, shift), model)


class TestRegistry:
    def test_every_probe_registers_under_its_id(self):
        for name, kind in (
            ("H0", sanity.Shapley),
            ("H1", sanity.Additivity),
            ("H7", sanity.Randomization),
            ("H15", sanity.Agreement),
        ):
            assert kind in probe.Probe.registry[name]
        assert Shapley not in probe.Probe.registry["H0"]


class TestShapley:
    def test_shortcut_column_tops_the_ranking(self):
        found = verdict.Verdict.decode(
            Shapley().compute(planted.Planted.shortcut(seed=1).inputs())
        )
        assert found.status is verdict.Status.PASS
        top = found.detail["features"][0]
        assert top["feature"] == "code"
        assert top["low"] <= top["magnitude"] <= top["high"]

    def test_clean_twin_ranks_the_signal_first(self):
        for seed in range(2):
            report = Shapley().compute(planted.Planted.binary(seed).inputs())
            assert report["status"] == "pass", seed
            assert report["detail"]["features"][0]["feature"] == "signal"
            assert report["detail"]["explainer"] == "permutation"

    def test_multiclass_features_share_the_statistics_scale(self):
        problem = planted.Planted.multiclass(seed=1)
        model = ensemble.RandomForestClassifier(
            n_estimators=20, max_depth=4, random_state=0
        ).fit(problem.reference, problem.labels)
        found = verdict.Verdict.decode(
            Shapley().compute(
                dataclasses.replace(problem, estimator=model).inputs()
            )
        )
        assert found.status is verdict.Status.PASS
        features = found.detail["features"]
        assert len(features) == problem.features.shape[1]
        total = sum(item["magnitude"] for item in features)
        assert total == pytest.approx(found.statistic)

    def test_observational_mode_is_refused_off_trees(self):
        chosen = Shapley(mode=shapley.Mode.OBSERVATIONAL)
        report = chosen.compute(planted.Planted.binary().inputs())
        assert report["status"] == "unassessable"
        assert "observational" in report["reason"]
        tree = chosen.compute(planted.Planted.overfit().inputs())
        assert tree["status"] == "pass"
        assert tree["detail"]["mode"] == "observational"

    def test_uncovered_task_is_unassessable(self):
        inputs = planted.Planted.binary().inputs(task=tasks.Task.SURVIVAL)
        report = Shapley().compute(inputs)
        assert report["status"] == "unassessable"
        assert "survival" in report["reason"]

    def test_passed_deadline_is_skipped(self):
        inputs = planted.Planted.binary().inputs(
            deadline=diagnostics.Input.clock() - 1.0
        )
        assert Shapley().compute(inputs)["status"] == "skipped"

    def test_deadline_mid_explanation_is_truncated(self, monkeypatch):
        Ticks().install(monkeypatch)
        inputs = planted.Planted.binary().inputs(deadline=2.0)
        found = verdict.Verdict.decode(Shapley().compute(inputs))
        assert found.status is verdict.Status.TRUNCATED
        assert found.detail["done"] < found.detail["planned"]


class TestAdditivity:
    def test_stale_base_value_flags_every_row(self):
        report = Additivity(Stale()).compute(planted.Planted.overfit().inputs())
        assert report["status"] == "fail"
        assert report["detail"]["flagged"] == report["detail"]["rows"]

    def test_log_odds_claiming_probability_fails(self):
        problem = planted.Planted.binary()
        model = ensemble.GradientBoostingClassifier(
            n_estimators=20, random_state=0
        ).fit(problem.reference, problem.labels)
        inputs = dataclasses.replace(problem, estimator=model).inputs()
        assert Additivity(Mislinked()).compute(inputs)["status"] == "fail"
        clean = Additivity().compute(inputs)
        assert clean["status"] == "pass"
        assert clean["detail"]["link"] == "logit"

    def test_clean_twins_pass(self):
        for problem in (
            planted.Planted.overfit(seed=1),
            planted.Planted.binary(seed=1),
            planted.Planted.multiclass(seed=1),
            planted.Planted.regression(seed=1),
        ):
            report = Additivity().compute(problem.inputs())
            assert report["status"] == "pass", problem.task
            assert report["statistic"] < sanity.Additivity.additivity

    def test_deadline_mid_explanation_is_truncated(self, monkeypatch):
        Ticks().install(monkeypatch)
        inputs = planted.Planted.overfit().inputs(deadline=2.0)
        found = verdict.Verdict.decode(Additivity().compute(inputs))
        assert found.status is verdict.Status.TRUNCATED
        assert found.threshold.name == "additivity"


class TestRandomization:
    def test_model_independent_explainer_fails(self):
        inputs = planted.Planted.binary().inputs()
        found = verdict.Verdict.decode(Randomization(Blind()).compute(inputs))
        assert found.status is verdict.Status.FAIL
        assert found.statistic == 1.0

    def test_clean_twins_pass(self):
        forest = Randomization().compute(planted.Planted.overfit().inputs())
        assert forest["status"] == "pass"
        assert forest["detail"]["scrambler"] == "leaves"
        linear = Randomization().compute(planted.Planted.binary().inputs())
        assert linear["status"] == "pass"
        assert linear["detail"]["scrambler"] == "relabel"

    def test_model_without_a_twin_is_unassessable(self):
        inputs = planted.Planted.miscalibrated().inputs()
        report = Randomization().compute(inputs)
        assert report["status"] == "unassessable"
        assert "Sharpened" in report["reason"]

    def test_leaf_shuffle_leaves_the_original_unchanged(self):
        problem = planted.Planted.overfit()
        before = problem.estimator.predict_proba(problem.features)
        twin = sanity.Leaves().twin(
            problem.estimator, problem.inputs(), numpy.random.default_rng(0)
        )
        after = problem.estimator.predict_proba(problem.features)
        assert numpy.array_equal(before, after)
        assert not numpy.array_equal(
            twin.predict_proba(problem.features), after
        )

    def test_deadline_mid_explanation_is_truncated(self, monkeypatch):
        Ticks().install(monkeypatch)
        inputs = planted.Planted.overfit().inputs(deadline=2.0)
        found = verdict.Verdict.decode(Randomization().compute(inputs))
        assert found.status is verdict.Status.TRUNCATED
        assert found.detail["planned"] == sanity.Randomization.twins + 1


class TestAgreement:
    def test_reversed_ranking_fails(self):
        inputs = Graded().build(seed=0).inputs()
        found = verdict.Verdict.decode(Agreement(Reversed()).compute(inputs))
        assert found.status is verdict.Status.FAIL
        assert found.statistic < sanity.Agreement.agreement

    def test_clean_twins_pass(self):
        for seed in range(2):
            report = Agreement().compute(Graded().build(seed).inputs())
            assert report["status"] == "pass", seed
            assert report["detail"]["shap"][0] == "x0"

    def test_too_few_features_is_unassessable(self):
        problem = planted.Planted.binary()
        narrow = ["signal", "noise"]
        model = linear_model.LogisticRegression().fit(
            problem.reference[narrow], problem.labels
        )
        inputs = dataclasses.replace(
            problem,
            estimator=model,
            reference=problem.reference[narrow],
            features=problem.features[narrow],
        ).inputs()
        report = Agreement().compute(inputs)
        assert report["status"] == "unassessable"
        assert "fewer than 3" in report["reason"]

    def test_deadline_mid_explanation_is_truncated(self, monkeypatch):
        Ticks().install(monkeypatch)
        inputs = Graded().build(seed=0).inputs(deadline=2.0)
        found = verdict.Verdict.decode(Agreement().compute(inputs))
        assert found.status is verdict.Status.TRUNCATED
