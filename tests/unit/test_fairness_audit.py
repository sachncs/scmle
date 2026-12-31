"""Tests for the group-gap audits (C1-C4, C6, C27) and their decision rule.

Every gap is held to a planted bias (it must fail), to its clean twin on
several seeds (it must pass), to an input it cannot judge (unassessable)
and to the deadline (skipped before it starts, truncated mid-bootstrap).
"""

import itertools

import numpy
import pytest

from scmle.evaluation import diagnostics
from scmle.evaluation.fairness import admission
from scmle.evaluation.fairness import audit
from scmle.evaluation.fairness import calibration
from scmle.evaluation.fairness import compatibility
from scmle.evaluation.fairness import dataset
from scmle.evaluation.fairness import family
from scmle.evaluation.fairness import harm
from scmle.evaluation.fairness import individual
from scmle.evaluation.fairness import intersection
from scmle.evaluation.fairness import mitigation
from scmle.evaluation.fairness import regression
from scmle.evaluation.fairness import reranking
from scmle.evaluation.fairness import scan
from scmle.evaluation.fairness import scores
from scmle.evaluation.fairness import survival
from scmle.evaluation.fairness import training
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict
from tests import planted

GAPS = (
    audit.Parity,
    audit.Impact,
    audit.Opportunity,
    audit.Odds,
    scores.Generalized,
)
# Rows per half that power every clean comparison of the planted twin.
POWERED = 1500


class Lifted:
    """A binary model whose scores are raised for group 0 only.

    Attributes:
        base: The fitted classifier.
        shift: Added to the log-odds of group 0 rows.
        classes_: The base model's classes.
    """

    def __init__(self, base, shift):
        self.base = base
        self.shift = shift
        self.classes_ = base.classes_

    def predict_proba(self, features):
        positive = numpy.clip(
            self.base.predict_proba(features)[:, 1], 1e-9, 1 - 1e-9
        )
        odds = numpy.log(positive / (1 - positive))
        odds = odds + self.shift * (features["group"].to_numpy() == 0)
        lifted = 1 / (1 + numpy.exp(-odds))
        return numpy.column_stack([1 - lifted, lifted])

    def predict(self, features):
        return self.base.predict(features)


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


class TestGaps:
    def verdict(self, kind, problem, **changes):
        return verdict.Verdict.decode(kind().compute(problem.inputs(**changes)))

    @pytest.mark.parametrize("kind", GAPS)
    def test_planted_bias_fails(self, kind):
        found = self.verdict(kind, planted.Planted.biased(seed=0, rows=1000))
        assert found.status is verdict.Status.FAIL, found.reason
        assert found.axis is verdict.Axis.FAIRNESS
        assert found.correction is verdict.Correction.HOLM
        assert found.detail["kept"] == probe.RESAMPLES
        assert 0.0 < found.detail["pvalue"] <= 1.0

    @pytest.mark.parametrize("kind", GAPS)
    def test_clean_twin_passes(self, kind):
        # The seed-2 twin's model picks up a group coefficient of about 0.3
        # from fitting noise (gaps 0.06 to 0.09), so its interval crosses
        # the bar: unassessable is the honest reading there, never fail.
        statuses = []
        for seed in range(6):
            problem = planted.Planted.binary(seed=seed, rows=POWERED)
            found = self.verdict(kind, problem)
            assert found.status is not verdict.Status.FAIL, seed
            assert found.detail["powered"], seed
            statuses.append(found.status)
        assert statuses.count(verdict.Status.PASS) >= 5, statuses

    @pytest.mark.parametrize("kind", GAPS)
    def test_small_groups_never_pass(self, kind):
        for seed in range(3):
            problem = planted.Planted.binary(seed=seed, rows=150)
            found = self.verdict(kind, problem)
            assert found.status is not verdict.Status.PASS, seed

    @pytest.mark.parametrize("kind", GAPS)
    def test_undeclared_sensitive_is_unassessable(self, kind):
        found = self.verdict(kind, planted.Planted.binary(), sensitive=())
        assert found.status is verdict.Status.UNASSESSABLE
        assert "not declared" in found.reason

    @pytest.mark.parametrize("kind", GAPS)
    def test_regression_is_unassessable(self, kind):
        found = self.verdict(kind, planted.Planted.regression())
        assert found.status is verdict.Status.UNASSESSABLE

    @pytest.mark.parametrize("kind", GAPS)
    def test_passed_deadline_is_skipped(self, kind):
        found = self.verdict(
            kind,
            planted.Planted.biased(),
            deadline=diagnostics.Input.clock() - 1.0,
        )
        assert found.status is verdict.Status.SKIPPED

    @pytest.mark.parametrize("kind", GAPS)
    def test_deadline_mid_bootstrap_is_truncated(self, kind, monkeypatch):
        ticks = itertools.count()
        monkeypatch.setattr(
            diagnostics.Input, "clock", staticmethod(lambda: next(ticks))
        )
        found = self.verdict(kind, planted.Planted.biased(), deadline=100.0)
        assert found.status is verdict.Status.TRUNCATED
        assert 0 < found.detail["done"] < found.detail["planned"]

    def test_multiclass_bias_is_read_one_versus_rest(self):
        found = self.verdict(audit.Parity, planted.Planted.multiclass())
        assert found.detail["comparisons"] == 3

    def test_impact_is_symmetric_in_the_groups(self):
        problem = planted.Planted.biased(seed=0, rows=1000)
        inputs = problem.inputs()
        panel = dataset.Panel.build(inputs)
        bridge, item = panel.pairs()[0]
        flipped = dataset.Attribute(
            name=item.name,
            privileged=1.0 - item.privileged,
            codes=item.codes,
            rule="declared",
        )
        gap = audit.Impact()
        assert gap.measure(bridge, item) == pytest.approx(
            gap.measure(bridge, flipped)
        )

    def test_generalized_refuses_a_model_without_scores(self):
        problem = planted.Planted.biased()
        found = self.verdict(
            scores.Generalized, problem, estimator=Hard(problem.estimator)
        )
        assert found.status is verdict.Status.UNASSESSABLE
        assert "predict_proba" in found.reason

    def test_odds_reports_the_signed_average_without_gating(self):
        found = self.verdict(audit.Odds, planted.Planted.biased(rows=1000))
        assert {"average", "absolute"} <= set(found.detail)


class TestCalibration:
    def test_scores_lifted_for_one_group_fail(self):
        problem = planted.Planted.binary(seed=0, rows=1000)
        lifted = Lifted(problem.estimator, 0.8)
        found = verdict.Verdict.decode(
            calibration.Calibration().compute(problem.inputs(estimator=lifted))
        )
        assert found.status is verdict.Status.FAIL, found.reason

    def test_clean_twin_passes(self):
        for seed in range(3):
            problem = planted.Planted.binary(seed=seed, rows=1000)
            report = calibration.Calibration().compute(problem.inputs())
            assert report["status"] == "pass", (seed, report["reason"])

    def test_model_without_scores_is_unassessable(self):
        problem = planted.Planted.binary()
        report = calibration.Calibration().compute(
            problem.inputs(estimator=Hard(problem.estimator))
        )
        assert report["status"] == "unassessable"

    def test_deadline_mid_bootstrap_is_truncated(self, monkeypatch):
        ticks = itertools.count()
        monkeypatch.setattr(
            diagnostics.Input, "clock", staticmethod(lambda: next(ticks))
        )
        problem = planted.Planted.binary()
        report = calibration.Calibration().compute(
            problem.inputs(deadline=60.0)
        )
        assert report["status"] == "truncated"


class TestRule:
    def test_interval_crossing_the_bar_is_unassessable(self):
        sizes = dataset.Sizes(
            powered=True, smallest=2.0, rows=900, required=400, comparisons=1
        )
        found = audit.Parity().settle(
            probe.Interval(estimate=0.05, low=0.01, high=0.15),
            verdict.Ceiling(name="parity", value=0.10),
            sizes,
        )
        assert found.status is verdict.Status.UNASSESSABLE
        assert "crosses" in found.reason and found.statistic == 0.05

    def test_under_powered_gap_cannot_pass_but_can_fail(self):
        sizes = dataset.Sizes(
            powered=False, smallest=0.1, rows=40, required=400, comparisons=1
        )
        bar = verdict.Ceiling(name="parity", value=0.10)
        low = audit.Parity().settle(
            probe.Interval(estimate=0.02, low=0.0, high=0.05), bar, sizes
        )
        high = audit.Parity().settle(
            probe.Interval(estimate=0.4, low=0.2, high=0.6), bar, sizes
        )
        assert low.status is verdict.Status.UNASSESSABLE
        assert "under-powered" in low.reason
        assert high.status is verdict.Status.FAIL

    def test_bar_at_zero_passes_without_the_strict_rule(self):
        found = audit.Audit.settle(
            type("Loose", (audit.Parity,), {"strict": False})(),
            probe.Interval(estimate=0.0, low=-0.1, high=0.1),
            verdict.Ceiling(name="amplification", value=0.0),
            None,
        )
        assert found.status is verdict.Status.PASS


class TestRecorder:
    def test_keeps_the_estimate_and_the_draws(self):
        recorder = audit.Recorder(
            lambda positions: numpy.array([positions.mean()]), numpy.max
        )
        assert recorder(numpy.array([1.0, 3.0])) == 2.0
        recorder(numpy.array([0.0, 0.0]))
        assert recorder.first.tolist() == [2.0] and len(recorder.draws) == 1

    def test_undefined_vectors_are_not_scored(self):
        recorder = audit.Recorder(
            lambda positions: numpy.array([numpy.nan]), numpy.max
        )
        assert recorder(numpy.arange(3)) is None
        assert (
            recorder.first is None
            and recorder.pvalue(verdict.Ceiling(name="parity", value=0.1))
            is None
        )

    def test_pvalue_counts_draws_on_the_passing_side(self):
        recorder = audit.Recorder(lambda positions: positions, numpy.max)
        recorder(numpy.array([0.5]))
        for value in (0.05, 0.2, 0.3):
            recorder(numpy.array([value]))
        bar = verdict.Ceiling(name="parity", value=0.1)
        assert recorder.pvalue(bar) == pytest.approx((1 + 1) / (1 + 3))


class TestPlacement:
    def test_only_the_default_fairness_tests_are_cheap(self):
        # Decision L6: section 3.1's default fairness tests are cheap (the
        # coverage matrix requires them); section 3.3's advanced tests and
        # the CI-only C0 are opt-in; C28 is the survival task's default.
        loaded = (admission, compatibility, family, individual)
        loaded += (intersection, regression, scan, survival)
        loaded += (harm, mitigation, reranking, training)
        assert all(loaded)
        cheap = {
            code
            for code, members in probe.Probe.registry.items()
            for member in members
            if member.__module__.startswith("scmle.evaluation.fairness")
            and member.cost is verdict.Cost.CHEAP
        }
        default = {"C1", "C2", "C3", "C4", "C5", "C10", "C14", "C15"}
        default |= {"C18", "C19", "C27", "C28", "C30"}
        assert cheap == default
