"""Tests for the pre- and post-processing mitigations (CM1, CM2, CM10-CM12).

Each mitigation is held to its clean twin (the mitigated model passes its
target gap), to a planted defect it cannot remove or a setting that keeps
the gap (it must fail), to inputs it cannot run on (unassessable with a
named reason) and to the deadline (truncated after the fit or during the
bootstrap).
"""

import importlib.util
import itertools

import numpy
import pandas
import pytest
from sklearn import linear_model

from scmle.contracts import errors
from scmle.contracts import tasks
from scmle.evaluation import diagnostics
from scmle.evaluation.fairness import audit
from scmle.evaluation.fairness import mitigation
from scmle.evaluation.fairness import scores
from scmle.evaluation.holistic import verdict
from tests import planted

# Rows per half that power the C19 rule on a selection rate (about 390
# rows per group), and that keep the interval of the larger of two rates
# among positives and negatives under the bar after the randomized
# equalized-odds post-processors.
POWERED = 1000
POSITIVES = 2500
RUNNABLE = (
    mitigation.Reweighing,
    mitigation.Equalized,
    mitigation.Calibrated,
    mitigation.Rejection,
)


class Hard:
    """A classifier with labels only, no probabilities.

    Attributes:
        base: The fitted classifier.
        classes_: Its classes.
    """

    def __init__(self, base):
        self.base = base
        self.classes_ = base.classes_

    def predict(self, features):
        return self.base.predict(features)


class Parity(mitigation.Equalized):
    """Equalized odds post-processing held to parity, which it does not aim at."""

    target = audit.Parity


class Generalized(mitigation.Calibrated):
    """Calibrated odds held to both generalized rates, which it cannot equalize."""

    target = scores.Generalized


class Loose(mitigation.Rejection):
    """A reject option whose parity band is too wide to move any label."""

    band = 1.0


class Kept(mitigation.Remover):
    """A remover at repair level 0: it repairs nothing."""

    repair = 0.0


class Proxy:
    """A binary problem whose gap flows through a feature, not the label rule.

    Attributes:
        problem: `signal` shifted by the group; the label depends on
            `signal` only, so reweighing labels cannot move the gap.
    """

    def __init__(self, seed, rows):
        draw = planted.Draw(seed, rows)
        draw.frame["signal"] = draw.frame.signal + 1.5 * (
            draw.frame.group - 0.5
        )
        target = draw.label(0.5)
        self.problem = planted.Planted.split(
            draw, target, linear_model.LogisticRegression(), defect="proxy"
        )


class TestMitigation:
    def verdict(self, kind, problem, **changes):
        return verdict.Verdict.decode(kind().compute(problem.inputs(**changes)))

    @pytest.mark.parametrize(
        ("kind", "rows"),
        [
            (mitigation.Reweighing, POWERED),
            (mitigation.Equalized, POSITIVES),
            (mitigation.Calibrated, POSITIVES),
            (mitigation.Rejection, POWERED),
        ],
    )
    def test_clean_twin_passes(self, kind, rows):
        statuses = []
        for seed in range(3):
            found = self.verdict(kind, planted.Planted.binary(seed, rows))
            assert found.status is not verdict.Status.FAIL, (seed, found)
            statuses.append(found.status)
        assert statuses.count(verdict.Status.PASS) >= 2, statuses

    @pytest.mark.parametrize(
        "kind", [mitigation.Reweighing, Parity, Generalized, Loose]
    )
    def test_gap_the_mitigation_keeps_fails(self, kind):
        for seed in range(2):
            found = self.verdict(kind, planted.Planted.biased(seed, POWERED))
            assert found.status is verdict.Status.FAIL, (seed, found)
            assert found.detail["before"] > found.threshold.value

    def test_reweighing_balances_the_development_labels(self):
        found = self.verdict(
            mitigation.Reweighing, planted.Planted.biased(0, POWERED)
        )
        assert abs(found.detail["weighted"]) < 1e-9

    def test_reweighing_cannot_remove_a_proxy_gap(self):
        found = self.verdict(mitigation.Reweighing, Proxy(0, POWERED).problem)
        assert found.status is verdict.Status.FAIL

    def test_rejection_closes_a_planted_parity_gap(self):
        found = self.verdict(
            mitigation.Rejection, planted.Planted.biased(0, POWERED)
        )
        assert found.status is verdict.Status.PASS, found
        assert found.detail["before"] > 0.3

    def test_equalized_odds_closes_a_planted_odds_gap(self):
        found = self.verdict(
            mitigation.Equalized, planted.Planted.biased(0, POSITIVES)
        )
        assert found.detail["before"] > found.threshold.value
        assert found.status is not verdict.Status.FAIL, found
        assert found.statistic < found.detail["before"]

    @pytest.mark.parametrize("kind", RUNNABLE)
    def test_missing_development_rows_are_unassessable(self, kind):
        found = self.verdict(kind, planted.Planted.binary(), labels=None)
        assert found.status is verdict.Status.UNASSESSABLE
        assert "development rows" in found.reason

    @pytest.mark.parametrize("kind", RUNNABLE)
    def test_regression_is_unassessable(self, kind):
        found = self.verdict(kind, planted.Planted.regression())
        assert found.status is verdict.Status.UNASSESSABLE

    @pytest.mark.parametrize("kind", RUNNABLE)
    def test_undeclared_sensitive_is_unassessable(self, kind):
        found = self.verdict(kind, planted.Planted.binary(), sensitive=())
        assert found.status is verdict.Status.UNASSESSABLE
        assert "not declared" in found.reason

    @pytest.mark.parametrize(
        "kind", [mitigation.Calibrated, mitigation.Rejection]
    )
    def test_model_without_scores_is_unassessable(self, kind):
        problem = planted.Planted.binary()
        found = self.verdict(kind, problem, estimator=Hard(problem.estimator))
        assert found.status is verdict.Status.UNASSESSABLE
        assert "predict_proba" in found.reason

    def test_reweighing_refuses_a_candidate_it_cannot_refit(self):
        problem = planted.Planted.binary()
        found = self.verdict(
            mitigation.Reweighing, problem, estimator=Hard(problem.estimator)
        )
        assert found.status is verdict.Status.UNASSESSABLE
        assert "cloned" in found.reason

    def test_small_groups_never_pass(self):
        for seed in range(2):
            found = self.verdict(
                mitigation.Reweighing, planted.Planted.binary(seed, 150)
            )
            assert found.status is not verdict.Status.PASS

    @pytest.mark.parametrize("kind", RUNNABLE)
    def test_deadline_after_the_fit_is_truncated(self, kind, monkeypatch):
        ticks = itertools.count(1)
        monkeypatch.setattr(
            diagnostics.Input, "clock", staticmethod(lambda: next(ticks))
        )
        found = kind().assess(planted.Planted.biased().inputs(deadline=0.5))
        assert found.status is verdict.Status.TRUNCATED
        assert found.detail["done"] == 1

    @pytest.mark.parametrize("kind", RUNNABLE)
    def test_deadline_mid_bootstrap_is_truncated(self, kind, monkeypatch):
        ticks = itertools.count()
        monkeypatch.setattr(
            diagnostics.Input, "clock", staticmethod(lambda: next(ticks))
        )
        found = self.verdict(kind, planted.Planted.biased(), deadline=100.0)
        assert found.status is verdict.Status.TRUNCATED
        assert 0 < found.detail["done"] < found.detail["planned"]

    def test_passed_deadline_is_skipped(self):
        found = self.verdict(
            mitigation.Reweighing,
            planted.Planted.biased(),
            deadline=diagnostics.Input.clock() - 1.0,
        )
        assert found.status is verdict.Status.SKIPPED

    def test_registered_under_catalogue_ids(self):
        for name in ("CM1", "CM2", "CM10", "CM11", "CM12"):
            assert name in mitigation.Mitigation.registry


class TestSplit:
    def test_halves_share_one_coding(self):
        problem = planted.Planted.binary()
        inputs = problem.inputs(
            reference=problem.reference.assign(
                group=problem.reference.group + 5
            ),
            features=problem.features.assign(group=problem.features.group + 5),
        )
        split = mitigation.Split.read(inputs)
        assert split.train.attributes == split.test.attributes
        assert len(split.train.frame) == len(problem.reference)
        assert set(numpy.unique(split.test.frame["group"])) <= {0.0, 1.0}

    def test_non_numeric_features_are_refused_for_the_matrix(self):
        problem = planted.Planted.binary()
        words = pandas.Series(["a", "b"] * (len(problem.features) // 2))
        inputs = problem.inputs(
            reference=problem.reference.assign(word=words),
            features=problem.features.assign(word=words),
        )
        split = mitigation.Split.read(problem.inputs())
        with pytest.raises(errors.InputError, match="not numeric"):
            split.tables(inputs)


class TestRemover:
    def test_missing_dependency_is_named(self, monkeypatch):
        real = importlib.util.find_spec
        monkeypatch.setattr(
            importlib.util,
            "find_spec",
            lambda name: None if name == "BlackBoxAuditing" else real(name),
        )
        found = verdict.Verdict.decode(
            mitigation.Remover().compute(planted.Planted.biased().inputs())
        )
        assert found.status is verdict.Status.UNASSESSABLE
        assert "BlackBoxAuditing" in found.reason

    def test_full_repair_closes_a_proxy_gap(self):
        pytest.importorskip("BlackBoxAuditing")
        found = mitigation.Remover().assess(Proxy(0, POWERED).problem.inputs())
        assert found.status is verdict.Status.PASS, found

    def test_no_repair_keeps_a_proxy_gap(self):
        pytest.importorskip("BlackBoxAuditing")
        found = Kept().assess(Proxy(0, POWERED).problem.inputs())
        assert found.status is verdict.Status.FAIL, found


class TestNames:
    def test_names_are_the_aif360_classes_that_run_here(self):
        names = mitigation.Mitigation.names()
        assert names == tuple(sorted(names))
        assert {
            "Reweighing",
            "DisparateImpactRemover",
            "EqOddsPostprocessing",
            "CalibratedEqOddsPostprocessing",
            "RejectOptionClassification",
            "ExponentiatedGradientReduction",
            "GridSearchReduction",
            "GerryFairClassifier",
        } <= set(names)
        assert not {"LFR", "PrejudiceRemover", "OptimPreproc"} & set(names)

    def test_an_unknown_name_lists_the_valid_ones(self):
        with pytest.raises(errors.InputError, match=r"valid: .*Reweighing"):
            mitigation.Mitigation.lookup("Thresholds", tasks.Task.BINARY)

    @pytest.mark.parametrize(
        ("name", "words"),
        [("LFR", "SciPy"), ("PrejudiceRemover", "bare python")],
    )
    def test_a_refused_algorithm_names_its_reason(self, name, words):
        with pytest.raises(errors.InputError, match=words):
            mitigation.Mitigation.lookup(name, tasks.Task.BINARY)

    def test_a_name_resolves_by_task(self):
        binary = mitigation.Mitigation.lookup(
            "GridSearchReduction", tasks.Task.BINARY
        )
        regression = mitigation.Mitigation.lookup(
            "GridSearchReduction", tasks.Task.REGRESSION
        )
        assert binary.name == "mitigation_grid"
        assert regression.name == "mitigation_bounded"

    def test_a_post_processor_has_no_regression_method(self):
        with pytest.raises(errors.InputError, match="regression task"):
            mitigation.Mitigation.lookup(
                "RejectOptionClassification", tasks.Task.REGRESSION
            )

    def test_reweighing_covers_every_task_it_can_weigh(self):
        for task in (
            tasks.Task.BINARY,
            tasks.Task.MULTICLASS,
            tasks.Task.REGRESSION,
        ):
            assert mitigation.Mitigation.lookup("Reweighing", task) is (
                mitigation.Reweighing
            )
