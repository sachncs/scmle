"""Tests for the default membership attacks (G1, G3, G6) and their gate.

Each attack must fail on the planted overfit forest, pass on the clean
logistic twin, refuse what it cannot decide and report a deadline cut as
truncated.
"""

import dataclasses
import itertools

import numpy
import pandas
import pytest

from scmle.contracts import tasks
from scmle.evaluation import diagnostics
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict
from scmle.evaluation.privacy import membership
from scmle.evaluation.privacy import quantile
from scmle.evaluation.privacy import separation
from tests import planted

ATTACKS = (membership.Loss, membership.Shadow, quantile.Quantile)
# G6 scores half the non-members, and resolving a 1% FPR needs 300 of them.
ROWS = {quantile.Quantile: 800}


class TestAttacks:
    @pytest.mark.parametrize("attack", ATTACKS)
    def test_planted_overfit_fails(self, attack):
        found = verdict.Verdict.decode(
            attack().compute(
                planted.Planted.overfit(
                    seed=0, rows=ROWS.get(attack, planted.ROWS)
                ).inputs()
            )
        )
        assert found.status is verdict.Status.FAIL
        assert found.low > found.threshold.value
        assert found.axis is verdict.Axis.PRIVACY
        assert found.family == "membership"

    @pytest.mark.parametrize("attack", ATTACKS)
    def test_clean_twin_passes(self, attack):
        for seed in range(3):
            report = attack().compute(
                planted.Planted.binary(
                    seed=seed, rows=ROWS.get(attack, planted.ROWS)
                ).inputs()
            )
            assert report["status"] == "pass", (attack.name, seed)

    @pytest.mark.parametrize("attack", ATTACKS)
    def test_without_development_rows_is_unassessable(self, attack):
        inputs = planted.Planted.overfit().inputs(reference=None, labels=None)
        report = attack().compute(inputs)
        assert report["status"] == "unassessable"
        assert "development rows" in report["reason"]

    @pytest.mark.parametrize("attack", ATTACKS)
    def test_deadline_mid_work_is_truncated(self, attack, monkeypatch):
        ticks = itertools.count()
        monkeypatch.setattr(
            diagnostics.Input, "clock", staticmethod(lambda: next(ticks))
        )
        # The clean twin: its TPR shows no leak, so the cut AUC decides.
        # (A TPR past its bar fails despite the cut; see TestRate.)
        problem = planted.Planted.binary(rows=ROWS.get(attack, planted.ROWS))
        inputs = problem.inputs(deadline=60.0)
        report = attack().compute(inputs)
        assert report["status"] == "truncated"
        assert report["detail"]["done"] < report["detail"]["planned"]

    def test_deadline_cut_does_not_hide_a_tpr_leak(self, monkeypatch):
        ticks = itertools.count()
        monkeypatch.setattr(
            diagnostics.Input, "clock", staticmethod(lambda: next(ticks))
        )
        inputs = planted.Planted.overfit().inputs(deadline=60.0)
        found = verdict.Verdict.decode(membership.Loss().compute(inputs))
        assert found.status is verdict.Status.FAIL
        assert found.threshold.name == "tpr"
        assert found.detail["reading"] == "truncated"

    def test_passed_deadline_is_skipped(self):
        inputs = planted.Planted.overfit().inputs(
            deadline=diagnostics.Input.clock() - 1.0
        )
        assert membership.Loss().compute(inputs)["status"] == "skipped"

    def test_loss_covers_regression_by_residual(self):
        report = membership.Loss().compute(
            planted.Planted.regression().inputs()
        )
        assert report["status"] == "pass"

    def test_shadow_refuses_regression(self):
        report = membership.Shadow().compute(
            planted.Planted.regression().inputs()
        )
        assert report["status"] == "unassessable"

    def test_quantile_without_numeric_columns_is_unassessable(self):
        clean = planted.Planted.binary()
        plan = dataclasses.replace(clean.inputs().plan, numeric=())
        report = quantile.Quantile().compute(clean.inputs(plan=plan))
        assert report["status"] == "unassessable"

    def test_quantile_states_the_tpr_at_one_percent_fpr(self):
        found = verdict.Verdict.decode(
            quantile.Quantile().compute(
                planted.Planted.overfit(seed=0, rows=800).inputs()
            )
        )
        assert found.threshold.name == "tpr"
        assert found.statistic == found.detail["tpr"]["estimate"]
        assert found.detail["tpr"]["fpr"] == membership.Attack.fpr
        assert "auc" in found.detail

    def test_quantile_with_too_few_nonmembers_is_unassessable(self):
        small = planted.Planted.overfit(rows=200)
        report = quantile.Quantile().compute(small.inputs())
        assert report["status"] == "unassessable"
        assert "non-members" in report["reason"]

    def test_registered_under_their_ids(self):
        for attack in ATTACKS:
            for name in attack.ids:
                assert attack in probe.Probe.registry[name]


class TestRate:
    def test_too_few_nonmembers_leave_the_rate_unassessable(self):
        small = planted.Planted.overfit(rows=200)
        report = membership.Loss().compute(small.inputs())
        assert report["detail"]["tpr"].startswith("unassessable")

    def test_ties_at_the_threshold_raise_the_achieved_rate(self):
        found = separation.Membership.of(
            numpy.ones(10), numpy.r_[numpy.ones(10), numpy.zeros(90)]
        )
        flagged, trials, achieved = found.rate(0.01)
        assert (flagged, trials) == (10, 10)
        assert achieved == pytest.approx(0.10)

    def test_achieved_rate_never_falls_below_the_nominal_rate(self):
        for count in (300, 350, 999):
            found = separation.Membership.of(
                numpy.ones(5), numpy.linspace(0.0, 1.0, count)
            )
            assert found.rate(0.01)[2] >= 0.01, count

    def test_rate_alone_can_fail_the_gate(self, monkeypatch):
        monkeypatch.setattr(membership.Attack, "leak", 0.99)
        found = verdict.Verdict.decode(
            membership.Loss().compute(planted.Planted.overfit().inputs())
        )
        assert found.status is verdict.Status.FAIL
        assert found.threshold.name == "tpr"

    @pytest.mark.parametrize(
        "interval",
        [
            # The deadline cut the AUC bootstrap after ten resamples.
            probe.Interval(estimate=0.55, planned=400, attempted=10, kept=10),
            # Every resample was drawn, too few were scorable.
            probe.Interval(estimate=0.55, planned=400, attempted=400, kept=5),
        ],
    )
    def test_rate_fails_when_the_auc_cannot_be_decided(self, interval):
        rate = probe.Interval.exact(40, 100)
        assert rate.low > 0.1
        found = membership.Loss().conclude(interval, rate, 0.1, {})
        assert found.status is verdict.Status.FAIL
        assert found.threshold.name == "tpr"
        assert found.threshold.breached(found.low, found.high)

    def test_area_matches_ranks(self):
        labels = numpy.array([1, 1, 0, 0])
        scores = numpy.array([0.9, 0.4, 0.5, 0.1])
        assert separation.Membership.area(labels, scores) == 0.75
        assert separation.Membership.area(numpy.ones(3), scores[:3]) is None


class TestSignal:
    def test_unknown_class_gets_the_clipped_floor(self):
        clean = planted.Planted.binary()
        signal = membership.Signal.pick(tasks.Task.BINARY, clean.estimator)
        scores = signal.score(clean.features.head(2), pandas.Series([7, 7]))
        assert numpy.allclose(scores, numpy.log(1e-6 / (1 - 1e-6)))

    def test_classifier_without_probabilities_is_refused(self):
        signal = membership.Signal.pick(tasks.Task.BINARY, object())
        assert signal.lack()

    def test_task_without_signal_is_refused(self):
        with pytest.raises(Exception, match="survival"):
            membership.Signal.pick(tasks.Task.SURVIVAL, object())

    def test_mislabel_moves_every_target(self):
        clean = planted.Planted.multiclass()
        signal = membership.Signal.pick(tasks.Task.MULTICLASS, clean.estimator)
        wrong = signal.mislabel(clean.target, clean.labels, 4.0)
        assert (wrong != clean.target).all()
        value = planted.Planted.regression()
        signal = membership.Signal.pick(tasks.Task.REGRESSION, value.estimator)
        moved = signal.mislabel(value.target, value.labels, 4.0)
        assert (moved - value.target).min() > 3 * value.labels.std()
