"""Tests for the individual fairness audits (C9, C21, C24)."""

import itertools

import pandas
import pytest

from scmle.contracts import errors
from scmle.evaluation import diagnostics
from scmle.evaluation.fairness import individual
from scmle.evaluation.holistic import verdict
from tests import planted


class TestSpace:
    def test_codes_imputes_and_scales(self):
        features = pandas.DataFrame(
            {
                "group": [0, 1, 0],
                "size": [1.0, None, 3.0],
                "kind": ["a", "b", None],
            }
        )
        space = individual.Space.read(features, ("group",))
        assert space.columns == ("size", "kind")
        assert space.matrix.shape == (3, 2)
        assert abs(space.matrix.mean(axis=0)).max() < 1e-9

    def test_no_feature_beside_the_sensitive_columns_is_refused(self):
        features = pandas.DataFrame({"group": [0, 1]})
        with pytest.raises(errors.InputError, match="no feature"):
            individual.Space.read(features, ("group",))


class TestConsistency:
    def test_decisions_driven_by_the_group_fail(self):
        report = individual.Consistency().compute(
            planted.Planted.biased(seed=0).inputs()
        )
        assert report["status"] == "fail"

    def test_clean_twin_passes(self):
        for seed in range(3):
            report = individual.Consistency().compute(
                planted.Planted.binary(seed=seed).inputs()
            )
            assert report["status"] == "pass", (seed, report["reason"])

    def test_no_other_feature_is_unassessable(self):
        inputs = planted.Planted.binary().inputs(
            sensitive=("signal", "noise", "group")
        )
        report = individual.Consistency().compute(inputs)
        assert report["status"] == "unassessable"

    def test_deadline_mid_bootstrap_is_truncated(self, monkeypatch):
        ticks = itertools.count()
        monkeypatch.setattr(
            diagnostics.Input, "clock", staticmethod(lambda: next(ticks))
        )
        inputs = planted.Planted.biased().inputs(deadline=100.0)
        report = individual.Consistency().compute(inputs)
        assert report["status"] == "truncated"


class TestCounterfactual:
    def test_model_using_the_group_fails(self):
        found = verdict.Verdict.decode(
            individual.Counterfactual().compute(
                planted.Planted.biased(seed=0).inputs()
            )
        )
        assert found.status is verdict.Status.FAIL
        assert found.low > individual.Counterfactual.flips

    def test_clean_twin_never_fails(self):
        statuses = []
        for seed in range(3):
            report = individual.Counterfactual().compute(
                planted.Planted.binary(seed=seed, rows=1000).inputs()
            )
            assert report["status"] != "fail", seed
            statuses.append(report["status"])
        assert statuses.count("pass") >= 2, statuses

    def test_undeclared_sensitive_is_unassessable(self):
        report = individual.Counterfactual().compute(
            planted.Planted.binary().inputs(sensitive=())
        )
        assert report["status"] == "unassessable"

    def test_deadline_between_settings_is_truncated(self, monkeypatch):
        ticks = itertools.count()
        monkeypatch.setattr(
            diagnostics.Input, "clock", staticmethod(lambda: next(ticks))
        )
        inputs = planted.Planted.biased().inputs(deadline=1.5)
        found = verdict.Verdict.decode(
            individual.Counterfactual().compute(inputs)
        )
        assert found.status is verdict.Status.TRUNCATED
        assert found.detail["done"] < found.detail["planned"]


class TestSituation:
    @pytest.fixture(autouse=True)
    def quick(self, monkeypatch):
        monkeypatch.setattr(individual.Situation, "sample", 100)
        monkeypatch.setattr(individual.Situation, "permutations", 100)

    def test_matched_people_decided_by_group_fail(self):
        found = verdict.Verdict.decode(
            individual.Situation().compute(
                planted.Planted.biased(seed=0).inputs()
            )
        )
        assert found.status is verdict.Status.FAIL
        assert found.detail["pairs"] == 100

    def test_clean_twin_never_fails(self):
        statuses = []
        for seed in range(3):
            report = individual.Situation().compute(
                planted.Planted.binary(seed=seed).inputs()
            )
            assert report["status"] != "fail", seed
            statuses.append(report["status"])
        assert statuses.count("pass") >= 2, statuses

    def test_few_pairs_never_pass(self, monkeypatch):
        monkeypatch.setattr(individual.Situation, "sample", 15)
        for seed in range(3):
            report = individual.Situation().compute(
                planted.Planted.binary(seed=seed).inputs()
            )
            assert report["status"] != "pass", seed

    def test_several_columns_share_alpha(self):
        inputs = planted.Planted.binary(seed=0).inputs(
            sensitive=("group", "noise")
        )
        found = verdict.Verdict.decode(individual.Situation().compute(inputs))
        assert found.threshold.value == pytest.approx(
            individual.Situation.alpha / 2
        )

    def test_undeclared_sensitive_is_unassessable(self):
        report = individual.Situation().compute(
            planted.Planted.binary().inputs(sensitive=())
        )
        assert report["status"] == "unassessable"

    def test_deadline_between_permutations_is_truncated(self, monkeypatch):
        ticks = itertools.count()
        monkeypatch.setattr(
            diagnostics.Input, "clock", staticmethod(lambda: next(ticks))
        )
        inputs = planted.Planted.biased().inputs(deadline=20.0)
        found = verdict.Verdict.decode(individual.Situation().compute(inputs))
        assert found.status is verdict.Status.TRUNCATED
        assert 0 < found.detail["done"] < found.detail["planned"]
