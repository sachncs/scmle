"""Falsification battery: Holm control, false alarms and replication."""

import math

import numpy
import pytest
from scipy import stats

from scmle.causal.identification import battery


class TestIdentificationBattery:
    """The identification battery tests."""

    def test_wald_tests_and_holm_rejections(self):
        tests = [
            battery.Test.wald("a", "negative_outcome", 0.1, 1.0),
            battery.Test.wald("b", "negative_exposure", 5.0, 1.0),
        ]
        report = battery.Battery.correct(tests, 0.05)
        assert report.rejected == ("b",) and not report.passed and report.ran
        clean = battery.Battery.correct(tests[:1], 0.05)
        assert clean.passed and clean.encode()["rejected"] == []

    def test_a_wald_test_with_degrees_of_freedom_uses_the_t_reference(self):
        normal = battery.Test.wald("a", "placebo", 2.5, 1.0)
        student = battery.Test.wald("a", "placebo", 2.5, 1.0, 20.0)
        assert normal.p_value == pytest.approx(2 * stats.norm.sf(2.5))
        assert student.p_value == pytest.approx(2 * stats.t.sf(2.5, 20.0))
        assert student.p_value > normal.p_value
        assert battery.Test.wald("a", "placebo", 2.5, 1.0, math.inf) == normal

    def test_an_empty_battery_is_not_a_pass(self):
        report = battery.Battery.correct([], 0.05)
        assert not report.ran and not report.passed

    def test_the_false_alarm_rate_is_at_most_alpha(self):
        alpha, runs, flagged = 0.05, 4000, 0
        for seed in range(runs):
            draws = numpy.random.default_rng(seed).standard_normal(3)
            tests = [
                battery.Test.wald(f"t{i}", "placebo", float(d), 1.0)
                for i, d in enumerate(draws)
            ]
            flagged += not battery.Battery.correct(tests, alpha).passed
        assert flagged / runs <= alpha + 3 * numpy.sqrt(
            alpha * (1 - alpha) / runs
        )

    def test_replication_needs_agreement_in_sign_and_homogeneity(self):
        ok = battery.Replication.replicate(
            {"a": (1.0, 0.2), "b": (1.2, 0.2)}, 1.1
        )
        assert ok.passed and ok.agreeing
        flipped = battery.Replication.replicate(
            {"a": (1.0, 0.2), "b": (-0.5, 0.2)}, 0.3
        )
        assert not flipped.agreeing and not flipped.passed
        spread = battery.Replication.replicate(
            {"a": (1.0, 0.05), "b": (2.0, 0.05)}, 1.5
        )
        assert spread.agreeing and spread.heterogeneity < 0.001
        assert not spread.passed
        assert spread.encode()["strata"]["a"] == [1.0, 0.05]

    def test_bad_inputs_are_refused(self):
        with pytest.raises(ValueError, match="at least 2"):
            battery.Replication.replicate({"a": (1.0, 0.1)}, 1.0)
        with pytest.raises(ValueError, match="positive"):
            battery.Replication.replicate(
                {"a": (1.0, 0.0), "b": (1.0, 0.1)}, 1.0
            )
        with pytest.raises(ValueError, match="positive standard error"):
            battery.Test.wald("x", "placebo", 1.0, 0.0)
        with pytest.raises(ValueError, match="alpha"):
            battery.Battery.correct([], 1.5)
