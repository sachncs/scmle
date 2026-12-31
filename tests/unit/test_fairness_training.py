"""Tests for the in-processing mitigations and the refused ones (CM3-CM9).

GerryFair runs in every environment; the reductions need fairlearn and
are skipped where it is absent, beside a test that the absence is named.
MetaFair, adversarial debiasing, LFR, PrejudiceRemover and OptimPreproc
must each be unassessable with their named reason, never pass.
"""

import importlib.util
import itertools

import pytest
import sklearn
from sklearn import compose
from sklearn import dummy
from sklearn import linear_model
from sklearn import neighbors
from sklearn import pipeline

from scmle.evaluation import diagnostics
from scmle.evaluation.fairness import audit
from scmle.evaluation.fairness import training
from scmle.evaluation.holistic import verdict
from tests import planted
from tests import planted_regression

# Rows per half that keep the interval of the larger of two rates among
# positives and negatives under the bar on the clean twin.
POSITIVES = 2500
POWERED = 1000


class Free(training.Gerry):
    """GerryFair with no fairness constraint: gamma 1 tolerates any gap."""

    gamma = 1.0


class Reduced(training.Exponentiated):
    """Equalized-odds reduction held to parity, which it does not aim at."""

    target = audit.Parity


class Searched(training.Grid):
    """Grid search under equalized odds held to parity."""

    target = audit.Parity
    constraint = "EqualizedOdds"


class Absent:
    """Hides chosen modules from `importlib.util.find_spec`.

    Attributes:
        names: The hidden module names.
        real: The real lookup.
    """

    def __init__(self, *names):
        self.names = names
        self.real = importlib.util.find_spec

    def __call__(self, name):
        return None if name in self.names else self.real(name)


class TestGerry:
    def verdict(self, kind, problem, **changes):
        return verdict.Verdict.decode(kind().compute(problem.inputs(**changes)))

    def test_clean_twin_passes(self):
        for seed in range(2):
            found = self.verdict(
                training.Gerry, planted.Planted.binary(seed, POSITIVES)
            )
            assert found.status is verdict.Status.PASS, (seed, found)

    def test_unconstrained_play_keeps_the_gap(self):
        for seed in range(2):
            found = self.verdict(Free, planted.Planted.biased(seed, POSITIVES))
            assert found.status is verdict.Status.FAIL, (seed, found)

    def test_missing_development_rows_are_unassessable(self):
        found = self.verdict(
            training.Gerry, planted.Planted.binary(), labels=None
        )
        assert found.status is verdict.Status.UNASSESSABLE

    def test_deadline_after_the_fit_is_truncated(self, monkeypatch):
        ticks = itertools.count(1)
        monkeypatch.setattr(
            diagnostics.Input, "clock", staticmethod(lambda: next(ticks))
        )
        found = training.Gerry().assess(
            planted.Planted.biased().inputs(deadline=0.5)
        )
        assert found.status is verdict.Status.TRUNCATED

    def test_deadline_mid_bootstrap_is_truncated(self, monkeypatch):
        ticks = itertools.count()
        monkeypatch.setattr(
            diagnostics.Input, "clock", staticmethod(lambda: next(ticks))
        )
        found = self.verdict(
            training.Gerry, planted.Planted.biased(), deadline=100.0
        )
        assert found.status is verdict.Status.TRUNCATED
        assert 0 < found.detail["done"] < found.detail["planned"]


class TestReductions:
    def verdict(self, kind, problem, **changes):
        return verdict.Verdict.decode(kind().compute(problem.inputs(**changes)))

    @pytest.mark.parametrize(
        ("kind", "problem"),
        [
            (training.Exponentiated, planted.Planted.binary),
            (training.Grid, planted.Planted.binary),
            (training.Bounded, planted.Planted.regression),
        ],
    )
    def test_missing_fairlearn_is_named(self, kind, problem, monkeypatch):
        monkeypatch.setattr(importlib.util, "find_spec", Absent("fairlearn"))
        found = self.verdict(kind, problem())
        assert found.status is verdict.Status.UNASSESSABLE
        assert "fairlearn" in found.reason

    @pytest.mark.parametrize(
        ("kind", "problem", "rows"),
        [
            (training.Exponentiated, planted.Planted.binary, POSITIVES),
            (training.Grid, planted.Planted.binary, POWERED),
            (training.Bounded, planted.Planted.regression, POWERED),
        ],
    )
    def test_clean_twin_passes(self, kind, problem, rows):
        pytest.importorskip("fairlearn")
        for seed in range(2):
            found = self.verdict(kind, problem(seed, rows))
            assert found.status is verdict.Status.PASS, (seed, found)

    @pytest.mark.parametrize("kind", [Reduced, Searched])
    def test_constraint_that_leaves_parity_fails_it(self, kind):
        pytest.importorskip("fairlearn")
        for seed in range(2):
            found = self.verdict(kind, planted.Planted.biased(seed, POWERED))
            assert found.status is verdict.Status.FAIL, (seed, found)

    def test_regression_reduction_refuses_without_development_rows(self):
        pytest.importorskip("fairlearn")
        found = self.verdict(
            training.Bounded, planted.Planted.regression(), labels=None
        )
        assert found.status is verdict.Status.UNASSESSABLE

    def test_regression_deadline_after_the_fit_is_truncated(self, monkeypatch):
        pytest.importorskip("fairlearn")
        ticks = itertools.count(1)
        monkeypatch.setattr(
            diagnostics.Input, "clock", staticmethod(lambda: next(ticks))
        )
        found = training.Bounded().assess(
            planted.Planted.regression().inputs(deadline=0.5)
        )
        assert found.status is verdict.Status.TRUNCATED


class TestBounded:
    def verdict(self, problem):
        return verdict.Verdict.decode(
            training.Bounded().compute(problem.inputs())
        )

    def test_regressor_blind_to_the_group_keeps_the_planted_gap(self):
        pytest.importorskip("fairlearn")
        blind = dummy.DummyRegressor()
        for seed in range(3):
            problem = planted_regression.Regression.biased(seed, model=blind)
            found = self.verdict(problem)
            assert found.status is verdict.Status.FAIL, seed
            assert found.low > found.threshold.value

    def test_regressor_that_reads_the_group_closes_the_shift(self):
        pytest.importorskip("fairlearn")
        for seed in range(3):
            found = self.verdict(planted_regression.Regression.biased(seed))
            assert found.status is verdict.Status.PASS, seed

    @pytest.mark.parametrize(
        ("kind", "problem"),
        [
            (training.Exponentiated, planted.Planted.binary),
            (training.Grid, planted.Planted.binary),
            (training.Bounded, planted.Planted.regression),
        ],
    )
    def test_pipeline_candidate_runs_through_metadata_routing(
        self, kind, problem
    ):
        pytest.importorskip("fairlearn")
        clean = problem()
        keep = compose.ColumnTransformer(
            [("signal", "passthrough", ["signal"])]
        )
        last = (
            linear_model.LinearRegression()
            if kind is training.Bounded
            else linear_model.LogisticRegression()
        )
        model = pipeline.make_pipeline(keep, last)
        fitted = model.fit(clean.reference, clean.labels)
        report = kind().compute(clean.inputs(estimator=fitted))
        # The reduction fitted the pipeline: only the power rule may hold
        # the verdict back on this small problem.
        reason = report.get("reason", "")
        assert report["status"] != "unassessable" or reason.startswith(
            "under-powered"
        ), reason
        assert sklearn.get_config()["enable_metadata_routing"] is False

    def test_pipeline_whose_final_step_takes_no_weights_is_refused(self):
        pytest.importorskip("fairlearn")
        clean = planted.Planted.binary()
        model = pipeline.make_pipeline(
            compose.ColumnTransformer([("signal", "passthrough", ["signal"])]),
            neighbors.KNeighborsClassifier(),
        )
        fitted = model.fit(clean.reference, clean.labels)
        report = training.Exponentiated().compute(
            clean.inputs(estimator=fitted)
        )
        assert report["status"] == "unassessable"
        assert "sample_weight" in report["reason"]


class TestRefused:
    def verdict(self, kind, problem):
        return verdict.Verdict.decode(kind().compute(problem.inputs()))

    @pytest.mark.parametrize(
        ("kind", "words"),
        [
            (training.Fair, "SciPy"),
            (training.Prejudice, "bare python"),
            (training.Meta, "upstream"),
        ],
    )
    def test_broken_upstream_is_named(self, kind, words):
        found = self.verdict(kind, planted.Planted.biased())
        assert found.status is verdict.Status.UNASSESSABLE
        assert words in found.reason

    def test_adversarial_without_tensorflow_is_named(self, monkeypatch):
        monkeypatch.setattr(importlib.util, "find_spec", Absent("tensorflow"))
        found = self.verdict(training.Adversarial, planted.Planted.biased())
        assert found.status is verdict.Status.UNASSESSABLE
        assert "tensorflow" in found.reason

    def test_optimized_without_cvxpy_is_named(self, monkeypatch):
        monkeypatch.setattr(importlib.util, "find_spec", Absent("cvxpy"))
        found = self.verdict(training.Optimized, planted.Planted.biased())
        assert "cvxpy" in found.reason

    def test_optimized_with_cvxpy_still_needs_a_distortion(self, monkeypatch):
        monkeypatch.setattr(training.Optimized, "needs", ())
        found = self.verdict(training.Optimized, planted.Planted.biased())
        assert found.status is verdict.Status.UNASSESSABLE
        assert "distortion" in found.reason

    def test_registered_under_catalogue_ids(self):
        for name in ("CM3", "CM4", "CM5", "CM6", "CM7", "CM8", "CM9"):
            assert name in training.Gerry.registry


class TestBoundedDeclared:
    def test_residual_audit_reads_the_configured_fairness_variables(self):
        pytest.importorskip("fairlearn")
        problem = planted_regression.Regression.biased(0)
        default = training.Bounded().compute(problem.inputs())
        assert verdict.Verdict.decode(default).status is verdict.Status.PASS
        demanding = training.Bounded.configure({"fairness": {"power": 0.9999}})
        found = verdict.Verdict.decode(demanding.compute(problem.inputs()))
        assert found.status is verdict.Status.UNASSESSABLE
        assert "0.9999" in found.reason
