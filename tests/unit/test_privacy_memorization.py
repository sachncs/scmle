"""Tests for the refitting privacy attacks: the reference pool (G2, G4,
G5, G15), canaries (G8) and the label-only attack (G7).

The planted overfit forest must fail each, the clean logistic twin must
pass, a model that cannot be refitted is refused, and a deadline that
stops the refits or queries is reported as truncated.
"""

import itertools

import pytest

from scmle.evaluation import diagnostics
from scmle.evaluation.holistic import verdict
from scmle.evaluation.privacy import memorization
from tests import planted

POOLED = (
    memorization.Calibrated,
    memorization.Likelihood,
    memorization.Relative,
    memorization.Memorization,
)
EVERY = (*POOLED, memorization.Canary, memorization.Boundary)


class TestPlanted:
    @pytest.mark.parametrize("attack", EVERY)
    def test_planted_overfit_fails(self, attack):
        found = verdict.Verdict.decode(
            attack().compute(planted.Planted.overfit(seed=1).inputs())
        )
        assert found.status is verdict.Status.FAIL, found.reason
        assert found.low > found.threshold.value

    @pytest.mark.parametrize("attack", EVERY)
    def test_clean_twin_passes(self, attack):
        for seed in range(2):
            report = attack().compute(
                planted.Planted.binary(seed=seed).inputs()
            )
            assert report["status"] == "pass", (attack.name, seed)

    @pytest.mark.parametrize("attack", EVERY)
    def test_without_development_rows_is_unassessable(self, attack):
        inputs = planted.Planted.overfit().inputs(reference=None, labels=None)
        assert attack().compute(inputs)["status"] == "unassessable"


class TestRefusals:
    @pytest.mark.parametrize("attack", [*POOLED, memorization.Canary])
    def test_model_that_cannot_be_refitted_is_refused(self, attack):
        sharp = planted.Planted.miscalibrated()
        report = attack().compute(sharp.inputs())
        assert report["status"] == "unassessable"
        assert "refitted" in report["reason"]

    def test_memorization_refuses_regression(self):
        report = memorization.Memorization().compute(
            planted.Planted.regression().inputs()
        )
        assert report["status"] == "unassessable"

    def test_reference_attacks_cover_regression(self):
        report = memorization.Likelihood().compute(
            planted.Planted.regression().inputs()
        )
        assert report["status"] == "pass"

    def test_canary_needs_enough_evaluation_rows(self):
        small = planted.Planted.overfit(rows=60)
        report = memorization.Canary().compute(small.inputs())
        assert report["status"] == "unassessable"


class TestPool:
    def test_pool_is_shared_by_the_attacks_of_one_model(self):
        problem = planted.Planted.overfit(seed=2)
        inputs = problem.inputs()
        first = memorization.Pool.build(
            inputs, problem.reference, problem.labels, 4
        )
        again = memorization.Pool.build(
            problem.inputs(), problem.reference, problem.labels, 4
        )
        assert first is again
        assert first.refs == 4 and first.members == len(problem.reference)

    def test_every_row_is_inside_and_outside_some_reference(self):
        problem = planted.Planted.binary()
        pool = memorization.Pool.build(
            problem.inputs(), problem.reference, problem.labels, 16
        )
        assert pool.inside.any(axis=0).mean() > 0.99
        assert (~pool.inside).any(axis=0).mean() > 0.99


class TestDeadline:
    def clock(self, monkeypatch):
        ticks = itertools.count()
        monkeypatch.setattr(
            diagnostics.Input, "clock", staticmethod(lambda: next(ticks))
        )

    @pytest.mark.parametrize("attack", POOLED)
    def test_deadline_mid_pool_is_truncated(self, attack, monkeypatch):
        self.clock(monkeypatch)
        inputs = planted.Planted.overfit(seed=3).inputs(deadline=5.0)
        report = attack().compute(inputs)
        assert report["status"] == "truncated"
        assert 0 < report["detail"]["done"] < report["detail"]["planned"]

    def test_deadline_mid_queries_is_truncated(self, monkeypatch):
        self.clock(monkeypatch)
        inputs = planted.Planted.overfit().inputs(deadline=5.0)
        report = memorization.Boundary().compute(inputs)
        assert report["status"] == "truncated"
        assert report["statistic"] is not None

    def test_passed_deadline_is_skipped(self):
        inputs = planted.Planted.overfit().inputs(
            deadline=diagnostics.Input.clock() - 1.0
        )
        assert memorization.Canary().compute(inputs)["status"] == "skipped"
