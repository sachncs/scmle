"""Closed-form checks that pin the feasibility arithmetic and its messages."""

import math

import pytest
from scipy import stats

from scmle.assurance.charter import feasibility
from scmle.assurance.detectors import intervals


class TestCharterFeasibilityMutants:
    """The charter feasibility mutants tests."""

    @staticmethod
    def message(call):
        with pytest.raises(ValueError) as caught:
            call()
        return str(caught.value)

    def test_open_unit_bounds_and_types(self):
        assert feasibility.Number(name="x").confine(0.5) == 0.5
        assert self.message(
            lambda: feasibility.Number(name="x").confine(0.0)
        ) == ("x must be strictly between 0.0 and 1")
        assert self.message(
            lambda: feasibility.Number(name="x").confine(1.0)
        ) == ("x must be strictly between 0.0 and 1")
        assert feasibility.Number(name="x").confine(0.0, low=-1.0) == 0.0
        assert self.message(
            lambda: feasibility.Number(name="x").confine(-1.0, low=-1.0)
        ) == ("x must be strictly between -1.0 and 1")
        for bad in (True, "0.5", None, float("nan")):
            assert self.message(
                lambda bad=bad: feasibility.Number(name="x").confine(bad)
            ) == ("x must be strictly between 0.0 and 1")

    def test_positive_delta_bounds_and_types(self):
        assert feasibility.Number(name="d").require(2) == 2.0
        for bad in (0, -1, True, "1", float("inf"), float("nan")):
            assert self.message(
                lambda bad=bad: feasibility.Number(name="d").require(bad)
            ) == ("d must be a finite number greater than 0")

    def test_k_must_be_an_integer_of_at_least_one(self):
        assert feasibility.Number(name="k_max").countable(1) == 1
        for bad in (0, True, 1.5, "2"):
            assert self.message(
                lambda bad=bad: feasibility.Number(name="k_max").countable(bad)
            ) == ("k_max must be an integer of at least 1")

    def test_z_sum_is_the_sum_of_two_normal_quantiles(self):
        expected = stats.norm.ppf(1 - 0.05 / 6) + stats.norm.ppf(0.8)
        assert feasibility.Design(
            alpha=0.05, quota=3, power=0.8
        ).combine() == pytest.approx(expected, rel=1e-12)
        assert self.message(
            lambda: feasibility.Design(alpha=1.0, quota=3, power=0.8).combine()
        ) == ("alpha must be strictly between 0.0 and 1")
        assert self.message(
            lambda: feasibility.Design(alpha=0.05, quota=3, power=1.0).combine()
        ) == ("power must be strictly between 0.0 and 1")

    def test_mean_formulas_agree_with_each_other_and_their_boundaries(self):
        z = feasibility.Design(alpha=0.05, quota=2, power=0.8).combine()
        assert feasibility.Design(alpha=0.05, quota=2, power=0.8).means(
            0.3
        ) == math.ceil((z / 0.3) ** 2)
        assert feasibility.Design(alpha=0.05, quota=2, power=0.8).detect(
            100
        ) == pytest.approx(z / 10)
        assert feasibility.Design(alpha=0.05, quota=2, power=0.8).detect(
            1
        ) == pytest.approx(z)
        assert math.isnan(
            feasibility.Design(alpha=0.05, quota=2, power=0.8).detect(0)
        )
        assert self.message(
            lambda: feasibility.Design(alpha=0.05, quota=2, power=0.8).means(0)
        ) == ("delta must be a finite number greater than 0")
        critical = stats.norm.ppf(1 - 0.05 / 4)
        assert feasibility.Design(alpha=0.05, quota=2).detectability(
            0.3, 100
        ) == pytest.approx(stats.norm.cdf(3.0 - critical), rel=1e-12)
        assert feasibility.Design(alpha=0.05, quota=2).detectability(
            0.3, 0
        ) == pytest.approx(stats.norm.cdf(-critical), rel=1e-12)
        assert self.message(
            lambda: feasibility.Design(alpha=0.05, quota=2).detectability(0, 5)
        ) == ("delta must be a finite number greater than 0")
        assert self.message(
            lambda: feasibility.Design(alpha=2, quota=2).detectability(0.3, 5)
        ) == ("alpha must be strictly between 0.0 and 1")

    def test_correlation_formulas_follow_fisher_z(self):
        z = feasibility.Design(alpha=0.05, quota=1, power=0.8).combine()
        assert feasibility.Design(alpha=0.05, quota=1, power=0.8).correlations(
            0.3
        ) == math.ceil((z / math.atanh(0.3)) ** 2 + 3)
        assert feasibility.Design(alpha=0.05, quota=1, power=0.8).resolution(
            103
        ) == (pytest.approx(math.tanh(z / 10)))
        assert feasibility.Design(alpha=0.05, quota=1, power=0.8).resolution(
            4
        ) == (pytest.approx(math.tanh(z)))
        assert math.isnan(
            feasibility.Design(alpha=0.05, quota=1, power=0.8).resolution(3)
        )
        assert self.message(
            lambda: feasibility.Design(
                alpha=0.05, quota=1, power=0.8
            ).correlations(1.0)
        ) == ("r must be strictly between 0.0 and 1")

    def test_two_proportions_matches_the_pooled_variance_formula(self):
        p1, p2, alpha, k, power = 0.3, 0.5, 0.05, 2, 0.8
        a = stats.norm.ppf(1 - alpha / (2 * k))
        b = stats.norm.ppf(power)
        pooled = (p1 + p2) / 2
        root = a * math.sqrt(2 * pooled * (1 - pooled)) + b * math.sqrt(
            p1 * (1 - p1) + p2 * (1 - p2)
        )
        expected = math.ceil(root**2 / (p1 - p2) ** 2)
        assert (
            feasibility.Design(alpha=alpha, quota=k, power=power).proportions(
                p1, p2
            )
            == expected
        )
        for name, args in (
            ("p1", (1.0, 0.5)),
            ("p2", (0.3, 0.0)),
        ):
            assert self.message(
                lambda args=args: feasibility.Design(
                    alpha=0.05, quota=2, power=0.8
                ).proportions(*args)
            ) == (f"{name} must be strictly between 0.0 and 1")
        assert self.message(
            lambda: feasibility.Design(
                alpha=0.05, quota=2, power=0.8
            ).proportions(0.3, 0.3)
        ) == ("p1 and p2 must differ")
        assert self.message(
            lambda: feasibility.Design(
                alpha=1.5, quota=2, power=0.8
            ).proportions(0.3, 0.5)
        ) == ("alpha must be strictly between 0.0 and 1")
        assert self.message(
            lambda: feasibility.Design(
                alpha=0.05, quota=2, power=1.5
            ).proportions(0.3, 0.5)
        ) == ("power must be strictly between 0.0 and 1")

    @pytest.mark.parametrize("n", [2, 10, 250])
    @pytest.mark.parametrize("confidence", [0.9, 0.95, 0.99])
    def test_wilson_half_width_equals_half_the_wilson_interval(
        self, n, confidence
    ):
        low, high = intervals.Proportion(successes=n // 2, trials=n).wilson(
            confidence
        )
        assert feasibility.Feasibility.halfwidth(
            0.5, n, confidence
        ) == pytest.approx((high - low) / 2, rel=1e-12)

    def test_wilson_half_width_at_the_edges(self):
        assert math.isinf(feasibility.Feasibility.halfwidth(0.5, 0))
        low, high = intervals.Proportion(successes=0, trials=1).wilson(0.95)
        assert feasibility.Feasibility.halfwidth(0.0, 1) == pytest.approx(
            (high - low) / 2
        )
        z = stats.norm.ppf(0.975)
        expected = z * math.sqrt(0.25 / 4 + z * z / 64) / (1 + z * z / 4)
        assert feasibility.Feasibility.halfwidth(0.5, 4) == pytest.approx(
            expected, rel=1e-12
        )

    def test_assess_boundaries_and_record(self):
        below = feasibility.Feasibility.assess(
            n_confirmation=feasibility.MIN_CONFIRMATION_ROWS - 1,
            min_effect=0.3,
            alpha=0.05,
            k_max=3,
            power=0.8,
        )
        at = feasibility.Feasibility.assess(
            n_confirmation=feasibility.MIN_CONFIRMATION_ROWS,
            min_effect=0.3,
            alpha=0.05,
            k_max=3,
            power=0.8,
        )
        assert below.verdict is feasibility.Verdict.INFEASIBLE
        assert at.verdict is not feasibility.Verdict.INFEASIBLE
        assert at.confirmation == feasibility.MIN_CONFIRMATION_ROWS
        assert at.power == pytest.approx(
            feasibility.Design(alpha=0.05, quota=3).detectability(
                0.3, feasibility.MIN_CONFIRMATION_ROWS
            )
        )
        assert at.required == feasibility.Design(
            alpha=0.05, quota=3, power=0.8
        ).means(0.3)

    def test_a_wide_minority_interval_downgrades_only_at_a_strict_inequality(
        self,
    ):
        plenty = {
            "n_confirmation": 5000,
            "min_effect": 0.3,
            "alpha": 0.05,
            "k_max": 3,
            "power": 0.8,
        }
        width = feasibility.Feasibility.halfwidth(0.5, 40)
        exact = feasibility.Feasibility.assess(
            **plenty, n_minority=40, max_half_width=width
        )
        tighter = feasibility.Feasibility.assess(
            **plenty, n_minority=40, max_half_width=width / 2
        )
        assert exact.verdict is feasibility.Verdict.FEASIBLE
        assert tighter.verdict is feasibility.Verdict.DOWNGRADE
        assert (
            feasibility.Feasibility.assess(**plenty, n_minority=40).verdict
            is feasibility.Verdict.FEASIBLE
        )
        assert (
            feasibility.Feasibility.assess(
                **plenty, max_half_width=0.001
            ).verdict
            is feasibility.Verdict.FEASIBLE
        )

    def test_the_record_of_a_verdict_names_its_verdict_and_nulls_non_finite(
        self,
    ):
        report = feasibility.Feasibility.assess(
            n_confirmation=5, min_effect=0.3, alpha=0.05, k_max=3, power=0.8
        )
        record = report.encode()
        assert type(record["verdict"]) is str
        assert record["verdict"] == "infeasible"
        assert "VERDICT" not in record
        assert record["confirmation"] == 5
        assert record["mde"] is None or math.isfinite(record["mde"])
        nan = feasibility.Feasibility(
            verdict=feasibility.Verdict.FEASIBLE,
            scope="s",
            confirmation=1,
            required=1,
            mde=math.nan,
            power=math.inf,
            reason="r",
        ).encode()
        assert nan["mde"] is None and nan["power"] is None
