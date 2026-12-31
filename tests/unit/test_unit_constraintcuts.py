"""Group thresholds that meet a fairness constraint on development data."""

import numpy
import pytest

from scmle.assurance.charter import decision
from scmle.assurance.framing import costs
from scmle.contracts import errors
from scmle.decision.constraints import cuts
from scmle.decision.constraints import rates


class TestUnitConstraintcuts:
    """The unit constraintcuts tests."""

    @staticmethod
    def constraint(criterion="demographic_parity", gap=0.1):
        return decision.Constraint(
            attribute="g",
            criterion=criterion,
            gap=gap,
            mechanism="group_thresholds",
            attestation="counsel",
        )

    @staticmethod
    def shifted(n=2000, seed=0, shift=0.3):
        rng = numpy.random.default_rng(seed)
        groups = numpy.repeat(["a", "b"], n // 2)
        y = (rng.random(n) < 0.4).astype(float)
        score = numpy.clip(
            0.3 + 0.3 * y + rng.normal(0, 0.15, n) - shift * (groups == "b"),
            0,
            1,
        )
        return score, y, groups

    def test_the_grid_has_ninety_nine_points(self):
        assert cuts.GRID == 99

    def test_thresholds_act_on_each_groups_cut(self):
        found = cuts.Thresholds(
            cuts={"a": 0.5, "1": 0.2},
            target=None,
            benefit=0.0,
            gap=0.0,
            constrained=False,
        )
        acts = found.act([0.5, 0.49, 0.2, 0.19], ["a", "a", 1, 1])
        assert list(acts) == [1.0, 0.0, 1.0, 0.0]
        assert acts.dtype == float

    def test_a_development_gap_is_the_largest_rate_difference(self):
        y = numpy.array([1, 1, 0, 0, 1, 1, 0, 0], dtype=float)
        a = numpy.array([1, 1, 1, 0, 1, 0, 0, 0], dtype=float)
        g = numpy.array(list("aaaabbbb"))
        assert (
            rates.Cohort(outcomes=y, actions=a, groups=g).contrast(
                "demographic_parity"
            )
            == 0.5
        )
        assert (
            rates.Cohort(outcomes=y, actions=a, groups=g).contrast(
                "equal_opportunity"
            )
            == 0.5
        )
        assert (
            rates.Cohort(outcomes=y, actions=a, groups=g).contrast(
                "equalized_odds"
            )
            == 0.5
        )

    def test_an_empty_denominator_counts_as_rate_zero(self):
        y = numpy.array([1, 1, 0, 0], dtype=float)
        a = numpy.array([1, 1, 0, 0], dtype=float)
        g = numpy.array(["a", "a", "b", "b"])
        assert (
            rates.Cohort(outcomes=y, actions=a, groups=g).contrast(
                "equal_opportunity"
            )
            == 1.0
        )

    def test_an_alignment_cuts_each_group_at_its_quantile(self):
        s = numpy.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
        y = numpy.array([0, 1, 0, 1, 0, 1, 0, 1], dtype=float)
        g = numpy.array(list("aaaabbbb"))
        found = rates.Demographic().align(s, y, g, ["a", "b"], 0.25)
        assert found == {
            "a": pytest.approx(numpy.quantile([0.1, 0.2, 0.3, 0.4], 0.75)),
            "b": pytest.approx(numpy.quantile([0.5, 0.6, 0.7, 0.8], 0.75)),
        }
        positives = rates.Opportunity().align(s, y, g, ["a", "b"], 0.5)
        assert positives == {"a": pytest.approx(0.3), "b": pytest.approx(0.7)}

    def test_an_alignment_with_an_empty_group_is_none(self):
        s = numpy.array([0.1, 0.2])
        y = numpy.array([0.0, 0.0])
        g = numpy.array(["a", "b"])
        assert rates.Opportunity().align(s, y, g, ["a", "b"], 0.5) is None
        assert rates.Demographic().align(s, y, g, ["a", "c"], 0.5) is None

    def test_an_equalization_keeps_the_common_cut_when_it_already_meets_the_bound(
        self,
    ):
        s, y, g = self.shifted(shift=0.0)
        found = cuts.Thresholds.equalize(s, y, g, self.constraint(gap=0.2), 0.5)
        common = (s >= 0.5).astype(float)
        assert found.cuts == {"a": 0.5, "b": 0.5}
        assert found.target is None
        assert found.constrained is False
        assert found.benefit == costs.Outcomes(y).benefit(common, 0.5)
        assert found.gap == rates.Cohort(
            outcomes=y, actions=common, groups=g
        ).contrast("demographic_parity")

    def test_an_equalization_sweeps_when_the_common_cut_is_unfair(self):
        s, y, g = self.shifted()
        found = cuts.Thresholds.equalize(
            s, y, g, self.constraint(gap=0.05), 0.4
        )
        assert found.constrained is True
        assert found.gap <= 0.025
        assert found.cuts["b"] < found.cuts["a"]
        acts = found.act(s, g)
        assert found.benefit == pytest.approx(
            costs.Outcomes(y).benefit(acts, 0.4)
        )
        assert 0.01 <= found.target <= 0.99
        best = cuts.Thresholds.sweep(
            (s, y, g), ["a", "b"], "demographic_parity", 0.4, 0.025
        )
        assert best == found

    def test_the_margin_scales_the_bound(self):
        s, y, g = self.shifted()
        loose = cuts.Thresholds.equalize(
            s, y, g, self.constraint(gap=0.05), 0.4, margin=1.0
        )
        assert loose.gap <= 0.05
        assert (
            loose.benefit
            >= cuts.Thresholds.equalize(
                s, y, g, self.constraint(gap=0.05), 0.4
            ).benefit
        )

    def test_an_equalization_refuses_predictive_parity(self):
        s, y, g = self.shifted()
        with pytest.raises(
            errors.InputError, match="cannot target predictive parity"
        ):
            cuts.Thresholds.equalize(
                s, y, g, self.constraint("predictive_parity"), 0.4
            )

    def test_an_unreachable_bound_is_infeasible(self):
        s = numpy.array([0.1, 0.9, 0.2, 0.8])
        y = numpy.array([0.0, 1.0, 0.0, 1.0])
        g = numpy.array(["a", "a", "b", "c"])
        with pytest.raises(rates.InfeasibleError) as caught:
            cuts.Thresholds.equalize(
                s, y, g, self.constraint("equal_opportunity", 0.01), 0.5
            )
        assert str(caught.value) == (
            "no group thresholds meet the development bound 0.0050 for "
            "equal_opportunity"
        )

    def test_a_frontier_reports_each_bound_in_order(self):
        s, y, g = self.shifted()
        rows = cuts.Thresholds.frontier(
            s, y, g, self.constraint(), 0.4, [0.5, 0.05]
        )
        assert [r["max_gap"] for r in rows] == [0.5, 0.05]
        assert all(r["feasible"] for r in rows)
        fitted = cuts.Thresholds.equalize(
            s, y, g, self.constraint(gap=0.05), 0.4
        )
        assert rows[1] == {
            "max_gap": 0.05,
            "feasible": True,
            "net_benefit": fitted.benefit,
            "development_gap": fitted.gap,
        }

    def test_a_frontier_records_infeasible_bounds(self):
        s = numpy.array([0.1, 0.9, 0.2, 0.8])
        y = numpy.array([0.0, 1.0, 0.0, 1.0])
        g = numpy.array(["a", "a", "b", "c"])
        rows = cuts.Thresholds.frontier(
            s, y, g, self.constraint("equal_opportunity"), 0.5, [0.01]
        )
        assert rows == [{"max_gap": 0.01, "feasible": False}]

    def test_a_toll_prices_the_constraint_in_net_benefit(self):
        y = numpy.array([1, 0, 1, 0, 1, 0] * 20, dtype=float)
        free = numpy.array([1, 0, 1, 1, 1, 0] * 20, dtype=float)
        bound = numpy.array([1, 0, 0, 0, 1, 0] * 20, dtype=float)
        out = cuts.Toll(threshold=0.5).measure(
            y, free, bound, replicates=200, seed=1
        )
        expected = costs.Outcomes(y).benefit(free, 0.5) - costs.Outcomes(
            y
        ).benefit(bound, 0.5)
        assert out["price"] == pytest.approx(expected)
        assert out["lower"] <= out["price"] <= out["upper"]
        assert set(out) == {"price", "lower", "upper"}
        again = cuts.Toll(threshold=0.5).measure(
            y, free, bound, replicates=200, seed=1
        )
        assert again == out

    def test_a_toll_of_identical_rules_is_zero(self):
        y = numpy.array([1, 0] * 30, dtype=float)
        acts = numpy.array([1, 1, 0] * 20, dtype=float)
        out = cuts.Toll(threshold=0.3).measure(
            y, acts, acts, clusters=numpy.arange(60) // 3, replicates=50
        )
        assert out == {"price": 0.0, "lower": 0.0, "upper": 0.0}
