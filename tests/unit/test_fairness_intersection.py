"""Tests for the intersectional audits (C7, C8, C10, C11, C18, C19)."""

import itertools

import numpy
import pytest
from sklearn import linear_model

from scmle.evaluation import diagnostics
from scmle.evaluation.fairness import audit
from scmle.evaluation.fairness import intersection
from scmle.evaluation.holistic import verdict
from tests import planted

CROSSED = ("group", "band")


class Muted:
    """A binary model that drops positive decisions for part of group 0.

    Rows of group 0 whose `noise` is above 0.52 (about 30%) lose a
    positive decision: errors that depend on the group.

    Attributes:
        base: The fitted classifier.
        classes_: Its classes.
    """

    def __init__(self, base):
        self.base = base
        self.classes_ = base.classes_

    def predict(self, features):
        decided = numpy.asarray(self.base.predict(features)).copy()
        muted = (features["group"].to_numpy() == 0) & (
            features["noise"].to_numpy() > 0.52
        )
        decided[muted] = 0
        return decided


class Rated:
    """A binary model selecting a fixed share of each `group` level.

    Attributes:
        rates: The selection rate of each level, in level order.
        classes_: The classes.
    """

    def __init__(self, rates):
        self.rates = rates
        self.classes_ = numpy.array([0, 1])

    def predict(self, features):
        levels = features["group"].to_numpy()
        decided = numpy.zeros(len(levels), dtype=int)
        for level, rate in zip(numpy.unique(levels), self.rates, strict=True):
            members = numpy.flatnonzero(levels == level)
            decided[members[: round(rate * len(members))]] = 1
        return decided


class Crossed:
    """Planted problems whose gap lives in the cells of two columns."""

    def build(self, seed, rows, strength):
        """Favours the cells where `group` equals `band`.

        Each column alone has no gap (the favoured cells split evenly
        across its levels), so only the crossed cells show it.

        Args:
            seed: The seed.
            rows: Development rows.
            strength: Log-odds shift of the favoured cells (0 is clean).

        Returns:
            The planted problem; pass `sensitive=CROSSED` to its inputs.
        """
        draw = planted.Draw(seed, rows)
        draw.frame["band"] = draw.rng.integers(0, 2, len(draw.frame))
        # The product lets a linear model learn the crossed cells.
        draw.frame["cross"] = draw.frame["group"] * draw.frame["band"]
        same = (draw.frame["group"] == draw.frame["band"]).astype(float)
        target = draw.label(0.5, strength * (same - 0.5))
        model = linear_model.LogisticRegression()
        return planted.Planted.split(
            draw, target, model, defect="crossed", columns=CROSSED
        )


class TestCrossed:
    def report(self, kind, strength, seed=0):
        problem = Crossed().build(seed, 1000, strength)
        return kind().compute(problem.inputs(sensitive=CROSSED))

    @pytest.mark.parametrize(
        "kind", [intersection.Differential, intersection.Simultaneous]
    )
    def test_crossed_gap_fails_where_the_marginals_do_not(self, kind):
        assert self.report(audit.Parity, 3.0)["status"] != "fail"
        report = self.report(kind, 3.0)
        assert report["status"] == "fail", report["reason"]

    @pytest.mark.parametrize(
        "kind", [intersection.Differential, intersection.Simultaneous]
    )
    def test_clean_crossed_twin_never_fails(self, kind):
        for seed in range(3):
            report = self.report(kind, 0.0, seed)
            assert report["status"] != "fail", seed

    def test_clean_binary_twin_passes(self):
        for seed in range(3):
            problem = planted.Planted.binary(seed=seed, rows=1000)
            for kind in (intersection.Differential, intersection.Simultaneous):
                report = kind().compute(problem.inputs())
                assert report["status"] == "pass", (kind, seed)


class TestDifferential:
    def test_high_rates_fail_on_the_rejection_part_and_report_it(self):
        problem = planted.Planted.binary(seed=0, rows=4000)
        model = Rated((0.90, 0.85))
        report = intersection.Differential().compute(
            problem.inputs(estimator=model)
        )
        bar = report["threshold"]["value"]
        assert bar == pytest.approx(numpy.log(1 / 0.80))
        assert report["status"] == "fail", report["reason"]
        assert (
            report["detail"]["selection"] < bar < report["detail"]["rejection"]
        )
        assert report["statistic"] == pytest.approx(
            report["detail"]["rejection"]
        )


class TestEntropy:
    def test_group_dependent_errors_fail(self):
        problem = planted.Planted.binary(seed=0, rows=2000)
        muted = Muted(problem.estimator)
        report = intersection.Entropy().compute(problem.inputs(estimator=muted))
        assert report["status"] == "fail", report["reason"]
        assert report["detail"]["total"] >= report["statistic"]

    def test_clean_twin_passes(self):
        for seed in range(3):
            problem = planted.Planted.binary(seed=seed, rows=1000)
            report = intersection.Entropy().compute(problem.inputs())
            assert report["status"] == "pass", seed

    def test_bias_shared_by_labels_and_model_is_not_an_error_gap(self):
        problem = planted.Planted.biased(seed=0, rows=1000)
        report = intersection.Entropy().compute(problem.inputs())
        assert report["status"] != "fail"

    def test_bar_follows_the_configured_parity(self):
        configured = intersection.Entropy.configure(
            {"fairness": {"parity": 0.05}}
        )
        problem = planted.Planted.binary(seed=0, rows=400)
        report = configured.compute(problem.inputs())
        assert report["threshold"]["value"] == pytest.approx(0.05**2 / 8)


class TestAmplification:
    def test_model_widening_the_label_gap_fails(self):
        problem = planted.Planted.biased(seed=1, rows=1000)
        report = intersection.Amplification().compute(problem.inputs())
        assert report["status"] == "fail", report["reason"]

    def test_clean_twin_passes(self):
        for seed in range(3):
            problem = planted.Planted.binary(seed=seed, rows=1000)
            report = intersection.Amplification().compute(problem.inputs())
            assert report["status"] == "pass", seed


class TestAdequacy:
    def test_large_groups_pass(self):
        report = intersection.Adequacy().compute(
            planted.Planted.binary(rows=1500).inputs()
        )
        assert report["status"] == "pass" and report["statistic"] >= 1.0

    def test_small_groups_are_unassessable_never_failed(self):
        for rows in (40, 150, 400):
            report = intersection.Adequacy().compute(
                planted.Planted.binary(rows=rows).inputs()
            )
            assert report["status"] == "unassessable", rows
            assert "under-powered" in report["reason"]

    def test_crossed_cells_need_more_rows_than_one_column(self):
        problem = Crossed().build(0, 1000, 0.0)
        single = intersection.Adequacy().compute(problem.inputs())
        crossed = intersection.Adequacy().compute(
            problem.inputs(sensitive=CROSSED)
        )
        assert crossed["statistic"] < single["statistic"]

    def test_undeclared_sensitive_is_unassessable(self):
        report = intersection.Adequacy().compute(
            planted.Planted.binary().inputs(sensitive=())
        )
        assert report["status"] == "unassessable"

    def test_passed_deadline_is_skipped(self):
        inputs = planted.Planted.binary().inputs(
            deadline=diagnostics.Input.clock() - 1.0
        )
        assert intersection.Adequacy().compute(inputs)["status"] == "skipped"


class TestBudget:
    KINDS = (
        intersection.Differential,
        intersection.Amplification,
        intersection.Entropy,
        intersection.Simultaneous,
    )

    @pytest.mark.parametrize("kind", KINDS)
    def test_passed_deadline_is_skipped(self, kind):
        inputs = planted.Planted.biased().inputs(
            deadline=diagnostics.Input.clock() - 1.0
        )
        assert kind().compute(inputs)["status"] == "skipped"

    @pytest.mark.parametrize("kind", KINDS)
    def test_deadline_mid_bootstrap_is_truncated(self, kind, monkeypatch):
        ticks = itertools.count()
        monkeypatch.setattr(
            diagnostics.Input, "clock", staticmethod(lambda: next(ticks))
        )
        inputs = planted.Planted.biased().inputs(deadline=100.0)
        found = verdict.Verdict.decode(kind().compute(inputs))
        assert found.status is verdict.Status.TRUNCATED
        assert 0 < found.detail["done"] < found.detail["planned"]

    @pytest.mark.parametrize("kind", KINDS)
    def test_regression_is_unassessable(self, kind):
        report = kind().compute(planted.Planted.regression().inputs())
        assert report["status"] == "unassessable"
