"""Thresholding with a calibration gate, and net benefit with a band."""

import numpy
import pytest

from scmle.assurance.framing import costs
from scmle.decision import netbenefit
from scmle.decision import threshold

pytestmark = pytest.mark.usefixtures("certified")


class TestDecisionThresholdNetbenefit:
    """The decision threshold netbenefit tests."""

    @staticmethod
    def model(fp=5.0, fn=100.0, lo=0.02, hi=0.15):
        return costs.Tariff(
            c_00=0.0,
            c_01=fn,
            c_10=fp,
            c_11=0.0,
            low=lo,
            high=hi,
            sources=(costs.Basis.HUMAN,) * 4,
            basis=costs.Basis.HUMAN,
        )

    @staticmethod
    def world(n, seed, skew=1.0):
        rng = numpy.random.default_rng(seed)
        p = rng.beta(1, 6, n)
        y = (rng.random(n) < p).astype(float)
        return numpy.clip(p**skew, 0, 1), y

    def test_the_bayes_threshold_is_the_closed_form(self):
        assert threshold.Threshold.breakeven(5, 100) == pytest.approx(5 / 105)
        with pytest.raises(ValueError):
            threshold.Threshold.breakeven(0, 1)

    def test_the_net_benefit_identity_holds_on_random_tables(self):
        rng = numpy.random.default_rng(0)
        for ignored in range(20):
            y = (rng.random(300) < rng.uniform(0.1, 0.6)).astype(float)
            a = (rng.random(300) < 0.4).astype(float)
            fp, fn = rng.uniform(1, 9), rng.uniform(1, 90)
            m = costs.Tariff(
                c_00=0,
                c_01=fn,
                c_10=fp,
                c_11=0,
                low=0.001,
                high=0.999,
                sources=(costs.Basis.HUMAN,) * 4,
                basis=costs.Basis.HUMAN,
            )
            t = fp / (fp + fn)
            none = fn * y.mean()
            lhs = costs.Outcomes(y).benefit(a, t)
            rhs = (none - costs.Outcomes(y).price(a, m)) / fn
            assert lhs == pytest.approx(rhs, abs=1e-12)

    def test_a_calibrated_score_passes_and_takes_the_bayes_path(self):
        p, y = self.world(6000, 1)
        decision = threshold.Thresholding.operate(p, y, self.model(), seed=1)
        assert decision.rule.path == "bayes"
        assert decision.rule.threshold == pytest.approx(5 / 105)
        assert decision.tier == "attested"
        low, high = decision.interval
        assert low <= decision.cost <= high
        assert decision.encode()["rule_hash"] == decision.rule.digest

    def test_a_miscalibrated_score_is_recalibrated_or_falls_back(self):
        p, y = self.world(6000, 2, skew=0.5)
        decision = threshold.Thresholding.operate(p, y, self.model(), seed=2)
        assert decision.check.calibrated is False
        assert decision.rule.path in ("recalibrated", "grid")
        if decision.rule.path == "recalibrated":
            assert decision.recheck is not None and decision.recheck.calibrated
            assert decision.rule.recalibrator is not None
        else:
            assert decision.tier == "unverified"

    def test_a_cost_that_is_not_human_lowers_the_tier(self):
        # Enforces docs/ARTIFACTS.md:50.
        # Enforces website/src/pages/docs/artifacts.astro:33.
        p, y = self.world(4000, 3)
        weak = costs.Tariff(
            c_00=0,
            c_01=100.0,
            c_10=5.0,
            c_11=0,
            low=0.02,
            high=0.15,
            sources=(costs.Basis.TEMPLATE,) * 4,
            basis=costs.Basis.HUMAN,
        )
        assert threshold.Thresholding.operate(p, y, weak).tier == "unverified"

    def test_platt_scaling_recovers_a_planted_map(self):
        rng = numpy.random.default_rng(4)
        raw = rng.uniform(0.02, 0.98, 20000)
        truth = 1 / (1 + numpy.exp(-(0.4 + 1.5 * numpy.log(raw / (1 - raw)))))
        y = (rng.random(raw.size) < truth).astype(float)
        fitted = threshold.Recalibrator.fit(raw, y)
        assert fitted.intercept == pytest.approx(0.4, abs=0.08)
        assert fitted.slope == pytest.approx(1.5, abs=0.08)

    def test_the_calibration_check_refuses_small_or_bad_inputs(self):
        with pytest.raises(ValueError):
            threshold.Calibration.hosmer([0.5] * 10, [1.0, 0.0] * 5)
        with pytest.raises(ValueError):
            threshold.Calibration.hosmer([2.0] * 100, [1.0, 0.0] * 50)
        with pytest.raises(ValueError):
            threshold.Calibration.hosmer(
                [0.5] * 100, [1.0, 0.0] * 50, level=1.0
            )
        with pytest.raises(ValueError, match="same length"):
            threshold.Sample.pair([0.5] * 99, [1.0, 0.0] * 50)

    def test_cluster_intervals_are_wider_than_independent_ones(self):
        rng = numpy.random.default_rng(5)
        clusters = numpy.repeat(numpy.arange(100), 20)
        effect = numpy.repeat(rng.normal(0, 0.15, 100), 20)
        p = numpy.clip(0.2 + effect, 0.01, 0.99)
        y = (rng.random(2000) < p).astype(float)
        acts = (p > 0.2).astype(float)
        m = self.model()
        flat = threshold.Thresholding.bound(y, acts, m, None, 400, 0)
        grouped = threshold.Thresholding.bound(y, acts, m, clusters, 400, 0)
        assert grouped[1] - grouped[0] > flat[1] - flat[0]

    def test_a_useful_rule_is_called_useful_and_a_random_one_is_not(self):
        rng = numpy.random.default_rng(6)
        n = 6000
        y = (rng.random(n) < 0.2).astype(float)
        good = numpy.where(
            y == 1, rng.random(n) < 0.9, rng.random(n) < 0.1
        ).astype(float)
        rule = netbenefit.Benefit.lowerband(y, good, (0.1, 0.4), seed=1)
        assert rule.claim == "useful" and rule.useful == (0.1, 0.4)
        assert rule.incumbent is None and rule.baselines == (
            "treat_none",
            "treat_all",
        )
        noise = (rng.random(n) < 0.5).astype(float)
        assert netbenefit.Benefit.lowerband(
            y, noise, (0.1, 0.4), seed=1
        ).claim == ("not_useful_in_range")

    def test_the_band_matches_point_net_benefit_and_includes_the_incumbent(
        self,
    ):
        rng = numpy.random.default_rng(7)
        y = (rng.random(2000) < 0.3).astype(float)
        a = (rng.random(2000) < 0.4).astype(float)
        b = (rng.random(2000) < 0.5).astype(float)
        report = netbenefit.Benefit.lowerband(
            y, a, (0.1, 0.3), incumbent=b, seed=2
        )
        assert report.baselines[-1] == "incumbent"
        t = report.thresholds[3]
        assert report.rule[3] == pytest.approx(costs.Outcomes(y).benefit(a, t))
        assert report.everyone[3] == pytest.approx(
            costs.Outcomes(y).everyone(t)
        )
        assert report.difference[2][3] == pytest.approx(
            costs.Outcomes(y).benefit(a, t) - costs.Outcomes(y).benefit(b, t)
        )
        assert all(
            lo <= d
            for lo, d in zip(report.lower[0], report.difference[0], strict=True)
        )
        assert report.critical >= 0

    def test_clusters_widen_the_band(self):
        rng = numpy.random.default_rng(8)
        clusters = numpy.repeat(numpy.arange(100), 20)
        base = numpy.repeat(rng.uniform(0.05, 0.6, 100), 20)
        y = (rng.random(2000) < base).astype(float)
        a = (rng.random(2000) < 0.3 + 0.4 * base).astype(float)
        flat = netbenefit.Benefit.lowerband(y, a, (0.1, 0.3), seed=3)
        grouped = netbenefit.Benefit.lowerband(
            y, a, (0.1, 0.3), clusters=clusters, seed=3
        )
        assert grouped.critical > 0 and flat.clusters == 2000
        assert grouped.clusters == 100
        assert (
            grouped.difference[0][0] - grouped.lower[0][0]
            > flat.difference[0][0] - flat.lower[0][0]
        )

    def test_the_final_table_is_evaluated_once_for_the_registered_rule(self):
        y = numpy.array([1.0, 0.0] * 100)
        a = y.copy()
        guard = netbenefit.Examiner("abc")
        with pytest.raises(netbenefit.RepeatError, match="differs"):
            guard.evaluate("other", y, a, (0.1, 0.3))
        first = guard.evaluate("abc", y, a, (0.1, 0.3), replicates=50)
        assert first.claim == "useful"
        with pytest.raises(netbenefit.RepeatError, match="already"):
            guard.evaluate("abc", y, a, (0.1, 0.3))
        with pytest.raises(ValueError):
            netbenefit.Examiner(" ")

    @pytest.mark.parametrize(
        "args",
        [
            {"span": (0.0, 0.3)},
            {"span": (0.4, 0.3)},
            {"span": (0.1, 0.3), "alpha": 1.0},
            {"span": (0.1, 0.3), "replicates": 5},
        ],
    )
    def test_bad_band_inputs_are_refused(self, args):
        y = numpy.array([1.0, 0.0] * 20)
        with pytest.raises(ValueError):
            netbenefit.Benefit.lowerband(y, y, **args)
