"""Feasibility: closed-form power, minimum detectable effect and verdicts."""

import math

import pytest
from scipy import stats

import scmle.assurance.charter.feasibility


class TestCharterFeasibility:
    """The charter feasibility tests."""

    @staticmethod
    def two_sided_z(alpha, k):
        return stats.norm.ppf(1 - alpha / (2 * k))

    def test_mean_effect_sample_size_matches_the_closed_form(self):
        expected = math.ceil(
            ((stats.norm.ppf(0.975) + stats.norm.ppf(0.8)) / 0.5) ** 2
        )
        assert (
            scmle.assurance.charter.feasibility.Design(
                alpha=0.05, quota=1, power=0.8
            ).means(0.5)
            == expected
        )
        assert expected == 32

    def test_correlation_sample_size_matches_cohens_table_value(self):
        assert (
            scmle.assurance.charter.feasibility.Design(
                alpha=0.05, quota=1, power=0.8
            ).correlations(0.3)
            == 85
        )

    @pytest.mark.parametrize("k_max", [1, 3, 10, 50])
    @pytest.mark.parametrize("delta", [0.1, 0.3, 0.8])
    def test_mde_inverts_the_mean_sample_size_to_1e_9(self, k_max, delta):
        n = scmle.assurance.charter.feasibility.Design(
            alpha=0.05, quota=k_max, power=0.8
        ).means(delta)
        zsum = self.two_sided_z(0.05, k_max) + stats.norm.ppf(0.8)
        assert scmle.assurance.charter.feasibility.Design(
            alpha=0.05, quota=k_max, power=0.8
        ).detect(n) == pytest.approx(zsum / math.sqrt(n), abs=1e-12)
        # One more row never raises the MDE; the required n is the smallest n
        # whose MDE is at most delta.
        assert (
            scmle.assurance.charter.feasibility.Design(
                alpha=0.05, quota=k_max, power=0.8
            ).detect(n)
            <= delta + 1e-12
        )
        assert (
            scmle.assurance.charter.feasibility.Design(
                alpha=0.05, quota=k_max, power=0.8
            ).detect(n - 1)
            > delta
        )

    @pytest.mark.parametrize("r", [0.1, 0.3, 0.5])
    def test_mde_correlation_is_the_inverse_of_the_sample_size(self, r):
        n = scmle.assurance.charter.feasibility.Design(
            alpha=0.05, quota=5, power=0.8
        ).correlations(r)
        assert (
            scmle.assurance.charter.feasibility.Design(
                alpha=0.05, quota=5, power=0.8
            ).resolution(n)
            <= r + 1e-12
        )
        assert (
            scmle.assurance.charter.feasibility.Design(
                alpha=0.05, quota=5, power=0.8
            ).resolution(n - 1)
            > r
        )

    def test_two_proportion_sample_size_matches_the_textbook_formula(self):
        p1, p2, alpha, power = 0.5, 0.6, 0.05, 0.8
        pbar = (p1 + p2) / 2
        numerator = (
            stats.norm.ppf(1 - alpha / 2) * math.sqrt(2 * pbar * (1 - pbar))
            + stats.norm.ppf(power) * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))
        ) ** 2
        expected = math.ceil(numerator / (p1 - p2) ** 2)
        assert (
            scmle.assurance.charter.feasibility.Design(
                alpha=alpha, quota=1, power=power
            ).proportions(p1, p2)
            == expected
        )
        assert expected == 388

    def test_power_at_the_required_size_meets_the_target(self):
        n = scmle.assurance.charter.feasibility.Design(
            alpha=0.05, quota=4, power=0.8
        ).means(0.4)
        achieved = scmle.assurance.charter.feasibility.Design(
            alpha=0.05, quota=4
        ).detectability(0.4, n)
        assert achieved >= 0.8
        assert (
            scmle.assurance.charter.feasibility.Design(
                alpha=0.05, quota=4
            ).detectability(0.4, n - 1)
            < 0.8 + 1e-3
        )

    def test_bonferroni_at_k_max_is_more_demanding_than_a_single_test(self):
        single = scmle.assurance.charter.feasibility.Design(
            alpha=0.05, quota=1, power=0.8
        ).means(0.3)
        many = scmle.assurance.charter.feasibility.Design(
            alpha=0.05, quota=20, power=0.8
        ).means(0.3)
        assert many > single

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"delta": 0.0}, "delta"),
            ({"alpha": 1.0}, "alpha"),
            ({"k_max": 0}, "k_max"),
            ({"power": 1.0}, "power"),
        ],
    )
    def test_invalid_arguments_are_rejected(self, kwargs, match):
        base = {"delta": 0.3, "alpha": 0.05, "k_max": 3, "power": 0.8}
        base.update(kwargs)
        with pytest.raises(ValueError, match=match):
            scmle.assurance.charter.feasibility.Design(
                alpha=base["alpha"], quota=base["k_max"], power=base["power"]
            ).means(base["delta"])

    def test_wilson_half_width_shrinks_with_the_minority_count(self):
        small = scmle.assurance.charter.feasibility.Feasibility.halfwidth(
            0.5, 20
        )
        large = scmle.assurance.charter.feasibility.Feasibility.halfwidth(
            0.5, 2000
        )
        assert 0 < large < small < 0.5

    @staticmethod
    def feasibility(n_confirmation, **overrides):
        values = {
            "n_confirmation": n_confirmation,
            "min_effect": 0.3,
            "alpha": 0.05,
            "k_max": 5,
            "power": 0.8,
        }
        values.update(overrides)
        return scmle.assurance.charter.feasibility.Feasibility.assess(**values)

    def test_verdict_is_feasible_when_the_set_is_large_enough(self):
        required = scmle.assurance.charter.feasibility.Design(
            alpha=0.05, quota=5, power=0.8
        ).means(0.3)
        report = self.feasibility(required)
        assert (
            report.verdict
            is scmle.assurance.charter.feasibility.Verdict.FEASIBLE
        )
        assert report.scope == "confirmatory"
        assert report.mde <= 0.3 + 1e-12

    def test_verdict_downgrades_when_underpowered_but_testable(self):
        required = scmle.assurance.charter.feasibility.Design(
            alpha=0.05, quota=5, power=0.8
        ).means(0.3)
        report = self.feasibility(required - 1)
        assert (
            report.verdict
            is scmle.assurance.charter.feasibility.Verdict.DOWNGRADE
        )
        assert report.scope == "exploratory_unconfirmed"
        assert report.mde > 0.3

    def test_verdict_is_infeasible_without_a_testable_confirmation_set(self):
        report = self.feasibility(
            scmle.assurance.charter.feasibility.MIN_CONFIRMATION_ROWS - 1
        )
        assert (
            report.verdict
            is scmle.assurance.charter.feasibility.Verdict.INFEASIBLE
        )
        assert report.scope == "exploratory_unconfirmed"
        assert math.isnan(report.mde) or report.mde > 0.3

    def test_minority_count_can_make_a_large_set_underpowered(self):
        required = scmle.assurance.charter.feasibility.Design(
            alpha=0.05, quota=5, power=0.8
        ).means(0.3)
        report = self.feasibility(
            required * 10,
            n_minority=scmle.assurance.charter.feasibility.MIN_CONFIRMATION_ROWS,
            max_half_width=0.05,
        )
        assert (
            report.verdict
            is scmle.assurance.charter.feasibility.Verdict.DOWNGRADE
        )
        assert "minority" in report.reason

    def test_report_is_json_serialisable(self):
        import json

        payload = self.feasibility(500).encode()
        assert json.loads(json.dumps(payload))["verdict"] in {
            "feasible",
            "downgrade",
            "infeasible",
        }
