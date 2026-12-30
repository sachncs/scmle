"""Tests for the drift probes (I1 per-feature and multivariate, I11).

Shifted evaluation rows fail and the shifted columns are named; the
clean twin passes; missing development rows or a missing serving log are
unassessable; a deadline cut between columns or folds is truncated; a
serving log computed with a different scale fails on replay.
"""

import itertools

import numpy
import pandas
import pytest

from scmle.contracts import data
from scmle.evaluation import diagnostics
from scmle.evaluation.stress import drift
from tests import planted


class Ticking:
    """Replaces the deadline clock with a counter."""

    @pytest.fixture
    def ticking(self, monkeypatch):
        """Makes every clock read one tick later than the last."""
        ticks = itertools.count()
        monkeypatch.setattr(
            diagnostics.Input, "clock", staticmethod(lambda: next(ticks))
        )


class TestFamily:
    def test_holm_matches_the_step_down(self):
        adjusted = drift.Family(pvalues=[0.01, 0.04, 0.03]).holm()
        assert adjusted.tolist() == pytest.approx([0.03, 0.06, 0.06])

    def test_bh_is_never_above_holm(self):
        family = drift.Family(pvalues=[0.001, 0.02, 0.04, 0.3])
        assert (family.bh() <= family.holm() + 1e-12).all()

    def test_empty_family_adjusts_to_empty(self):
        assert drift.Family(pvalues=[]).holm().size == 0
        assert drift.Family(pvalues=[]).bh().size == 0


class TestFeatures(Ticking):
    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_shifted_columns_fail_and_are_named(self, seed):
        found = drift.Features().compute(planted.Planted.shifted(seed).inputs())
        assert found["status"] == "fail"
        assert set(found["detail"]["drifted"]) == {"signal", "noise"}

    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_clean_twin_passes(self, seed):
        found = drift.Features().compute(planted.Planted.binary(seed).inputs())
        assert found["status"] == "pass"
        assert found["detail"]["drifted"] == []

    def test_categorical_level_drift_is_detected(self):
        problem = planted.Planted.binary()
        reference = problem.reference.assign(colour="red")
        features = problem.features.assign(colour="blue")
        features.loc[:50, "colour"] = "red"
        plan = data.Blueprint(
            numeric=("signal", "noise", "group"), categorical=("colour",)
        )
        inputs = problem.inputs(
            reference=reference, features=features, plan=plan
        )
        found = drift.Features().compute(inputs)
        assert found["detail"]["drifted"] == ["colour"]

    def test_no_development_rows_is_unassessable(self):
        found = drift.Features().compute(
            planted.Planted.binary().inputs(reference=None)
        )
        assert found["status"] == "unassessable"

    def test_deadline_between_columns_truncates(self, ticking):
        found = drift.Features().compute(
            planted.Planted.shifted().inputs(deadline=2)
        )
        assert found["status"] == "truncated"
        assert found["detail"]["done"] < found["detail"]["planned"]


class TestDomain(Ticking):
    @pytest.mark.parametrize("seed", [0, 1])
    def test_shifted_rows_fail(self, seed):
        found = drift.Domain().compute(
            planted.Planted.shifted(seed, 150).inputs()
        )
        assert found["status"] == "fail"
        assert found["detail"]["auc"] > 0.75

    @pytest.mark.parametrize("seed", [0, 1])
    def test_clean_twin_passes(self, seed):
        found = drift.Domain().compute(
            planted.Planted.binary(seed, 150).inputs()
        )
        assert found["status"] == "pass"

    def test_no_development_rows_is_unassessable(self):
        found = drift.Domain().compute(
            planted.Planted.binary(0, 150).inputs(reference=None)
        )
        assert found["status"] == "unassessable"

    def test_deadline_between_folds_truncates(self, ticking):
        found = drift.Domain().compute(
            planted.Planted.binary(0, 150).inputs(deadline=2)
        )
        assert found["status"] == "truncated"


class TestServing:
    @staticmethod
    def log(problem, scale=1.0):
        """A serving log of the evaluation rows with served predictions.

        Args:
            problem: The planted problem.
            scale: Factor the serving path applied to `signal` before
                predicting (1 is the training path).

        Returns:
            The logged requests (as the training path would see them)
            and the served predictions.
        """
        served = problem.features.assign(signal=problem.features.signal * scale)
        return problem.features.assign(
            prediction=problem.estimator.predict(served)
        )

    def test_clean_log_passes(self):
        problem = planted.Planted.binary()
        found = drift.Serving(self.log(problem)).compute(problem.inputs())
        assert found["status"] == "pass"
        assert found["detail"]["mismatched"] == 0

    def test_skewed_serving_path_fails_on_replay(self):
        problem = planted.Planted.binary()
        found = drift.Serving(self.log(problem, 1000.0)).compute(
            problem.inputs()
        )
        assert found["status"] == "fail"
        assert found["threshold"]["name"] == "skew"
        assert found["detail"]["mismatched"] > 0

    def test_replay_runs_without_development_rows(self):
        problem = planted.Planted.binary()
        found = drift.Serving(self.log(problem, 1000.0)).compute(
            problem.inputs(reference=None)
        )
        assert found["status"] == "fail"
        assert found["threshold"]["name"] == "skew"

    def test_clean_replay_without_development_rows_is_unassessable(self):
        problem = planted.Planted.binary()
        found = drift.Serving(self.log(problem)).compute(
            problem.inputs(reference=None)
        )
        assert found["status"] == "unassessable"
        assert found["detail"]["mismatched"] == 0

    def test_drifted_log_fails_without_predictions(self):
        problem = planted.Planted.binary()
        log = problem.features.assign(noise=problem.features.noise + 2.0)
        found = drift.Serving(log).compute(problem.inputs())
        assert found["status"] == "fail"
        assert found["detail"]["drifted"] == ["noise"]

    def test_numeric_predictions_compare_within_tolerance(self):
        serving = drift.Serving()
        flags = serving.mismatched(
            numpy.array([1.0, 2.0]), numpy.array([1.0 + 1e-12, 2.1])
        )
        assert flags.tolist() == [False, True]

    def test_no_log_is_unassessable(self):
        found = drift.Serving().compute(planted.Planted.binary().inputs())
        assert found["status"] == "unassessable"

    def test_log_missing_columns_is_unassessable(self):
        problem = planted.Planted.binary()
        log = pandas.DataFrame({"signal": problem.features.signal})
        found = drift.Serving(log).compute(problem.inputs())
        assert found["status"] == "unassessable"
        assert found["detail"]["absent"] == ["noise", "group"]
