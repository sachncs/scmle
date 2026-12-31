"""Fairness constraints: satisfaction, group thresholds, feasibility."""

import numpy
import pytest

from scmle.assurance.charter import decision
from scmle.decision.constraints import cuts
from scmle.decision.constraints import rates
from scmle.decision.constraints import satisfaction


class TestDecisionConstraints:
    """The decision constraints tests."""

    @staticmethod
    def constraint(criterion="equal_opportunity", gap=0.05, **kwargs):
        return decision.Constraint(
            attribute="sex",
            criterion=criterion,
            gap=gap,
            mechanism="group_thresholds",
            attestation="counsel",
            **kwargs,
        )

    @staticmethod
    def binormal(n, seed, shift=0.6, rates=(0.3, 0.3)):
        rng = numpy.random.default_rng(seed)
        groups = rng.integers(0, 2, n)
        prevalence = numpy.where(groups == 0, rates[0], rates[1])
        y = (rng.random(n) < prevalence).astype(float)
        centre = y * 1.5 - groups * shift * y
        score = 1 / (1 + numpy.exp(-(rng.normal(centre - 0.75, 1.0))))
        return score, y, groups

    def test_newcombe_matches_a_hand_computed_interval(self):
        lo, hi = rates.Proportion(count=40, total=100).newcombe(
            rates.Proportion(count=20, total=100), 0.95
        )
        # Wilson limits (40/100: .3094,.4973; 20/100: .1334,.2889), then
        # d -/+ sqrt of the summed squared distances (Newcombe 1998, method 10)
        assert lo == pytest.approx(0.07312, abs=1e-4)
        assert hi == pytest.approx(0.31851, abs=1e-4)

    def test_equal_rates_are_satisfied_and_unequal_rates_are_not(self):
        rng = numpy.random.default_rng(0)
        groups = rng.integers(0, 2, 20000)
        y = (rng.random(20000) < 0.4).astype(float)
        fair = (rng.random(20000) < 0.2 + 0.5 * y).astype(float)
        ok = satisfaction.Satisfaction.satisfy(
            y, fair, groups, self.constraint(gap=0.08)
        )
        assert ok.status == satisfaction.SATISFIED and ok.upper <= 0.08
        unfair = (rng.random(20000) < 0.2 + 0.5 * y - 0.15 * groups * y).astype(
            float
        )
        bad = satisfaction.Satisfaction.satisfy(
            y, unfair, groups, self.constraint(gap=0.08)
        )
        assert bad.status == satisfaction.NOT_SATISFIED
        assert bad.estimate == pytest.approx(0.15 / 0.7 * 0.7, abs=0.05)

    def test_a_point_estimate_below_the_bound_is_not_satisfaction(self):
        rng = numpy.random.default_rng(1)
        groups = rng.integers(0, 2, 400)
        y = (rng.random(400) < 0.5).astype(float)
        acts = (rng.random(400) < 0.3 + 0.4 * y).astype(float)
        result = satisfaction.Satisfaction.satisfy(
            y, acts, groups, self.constraint(gap=0.1)
        )
        assert result.estimate < 0.1 < result.upper
        assert result.status == satisfaction.NOT_SATISFIED

    def test_small_groups_are_not_assessable_never_passing(self):
        # Enforces website/src/pages/docs/causal-decision.astro:24.
        groups = numpy.array([0] * 300 + [1] * 10)
        y = numpy.tile([1.0, 0.0], 155)
        acts = y.copy()
        result = satisfaction.Satisfaction.satisfy(
            y, acts, groups, self.constraint(minimum=30)
        )
        assert result.status == satisfaction.NOT_ASSESSABLE
        assert result.small == ("1",)
        assert result.estimate is None

    def test_each_criterion_reads_its_own_rate(self):
        y = numpy.array([1.0, 1.0, 0.0, 0.0] * 50)
        groups = numpy.array([0, 1] * 100)
        acts = numpy.array([1.0, 0.0, 1.0, 0.0] * 50)
        assert (
            rates.Cohort(outcomes=y, actions=acts, groups=groups).contrast(
                "demographic_parity"
            )
            == 1.0
        )
        assert (
            rates.Cohort(outcomes=y, actions=acts, groups=groups).contrast(
                "equal_opportunity"
            )
            == 1.0
        )
        assert (
            rates.Cohort(outcomes=y, actions=acts, groups=groups).contrast(
                "equalized_odds"
            )
            == 1.0
        )
        # group 1 selects nobody, so its precision is read as zero; group 0 has 0.5
        assert (
            rates.Cohort(outcomes=y, actions=acts, groups=groups).contrast(
                "predictive_parity"
            )
            == 0.5
        )

    def test_group_thresholds_close_a_gap_and_the_price_is_reported(self):
        # Enforces website/src/pages/docs/causal-decision.astro:24.
        score, y, groups = self.binormal(30000, 2)
        t = 0.3
        free = (score >= t).astype(float)
        assert (
            rates.Cohort(outcomes=y, actions=free, groups=groups).contrast(
                "equal_opportunity"
            )
            > 0.1
        )
        fitted = cuts.Thresholds.equalize(
            score, y, groups, self.constraint(gap=0.06), t
        )
        assert fitted.constrained and fitted.gap <= 0.03
        acts = fitted.act(score, groups)
        result = satisfaction.Satisfaction.satisfy(
            y, acts, groups, self.constraint(gap=0.06)
        )
        assert result.status == satisfaction.SATISFIED
        price = cuts.Toll(threshold=t).measure(y, free, acts, replicates=200)
        assert price["lower"] <= price["price"] <= price["upper"]
        assert numpy.isfinite(price["price"])

    def test_an_already_fair_rule_keeps_the_common_threshold(self):
        score, y, groups = self.binormal(20000, 3, shift=0.0)
        fitted = cuts.Thresholds.equalize(
            score, y, groups, self.constraint(gap=0.2), 0.3
        )
        assert not fitted.constrained and fitted.cuts == {"0": 0.3, "1": 0.3}

    def test_frontier_marks_unreachable_points(self):
        score, y, groups = self.binormal(10000, 4)
        rows = cuts.Thresholds.frontier(
            score, y, groups, self.constraint(), 0.3, [0.001, 0.05, 0.3]
        )
        assert [r["max_gap"] for r in rows] == [0.001, 0.05, 0.3]
        assert rows[-1]["feasible"]
        assert all("net_benefit" in r for r in rows if r["feasible"])

    def test_predictive_parity_cannot_be_reached_by_group_thresholds(self):
        score, y, groups = self.binormal(5000, 5)
        with pytest.raises(ValueError, match="predictive parity"):
            cuts.Thresholds.equalize(
                score, y, groups, self.constraint("predictive_parity"), 0.3
            )

    def test_incompatible_criteria_are_refused_only_when_base_rates_differ(
        self,
    ):
        # Enforces website/src/pages/docs/causal-decision.astro:24.
        pair = (
            self.constraint("demographic_parity"),
            self.constraint("equalized_odds"),
        )
        ignored, y, groups = self.binormal(20000, 6, rates=(0.2, 0.5))
        with pytest.raises(rates.InfeasibleError, match="cannot both hold"):
            rates.Prevalence.measure(y, groups).check(pair)
        ignored, y_equal, groups_equal = self.binormal(
            20000, 7, rates=(0.3, 0.3)
        )
        report = rates.Prevalence.measure(y_equal, groups_equal).check(pair)
        assert report["differ"] is False and report["conflicts"]
        single = rates.Prevalence.measure(y, groups).check(pair[:1])
        assert single["conflicts"] == []

    def test_inputs_are_validated(self):
        with pytest.raises(ValueError):
            satisfaction.Satisfaction.satisfy(
                [1.0, 0.0], [1.0, 0.0], [0], self.constraint()
            )
        with pytest.raises(ValueError):
            satisfaction.Satisfaction.satisfy(
                [1.0, 0.0], [1.0, 0.0], [0, 1], self.constraint(), alpha=1.0
            )

    @staticmethod
    def clustered_world(seed, gap=0.06, clusters=30, size=100, spread=0.2):
        """Selection varies by cluster; each cluster belongs to one group."""
        rng = numpy.random.default_rng(seed)
        group_of = numpy.repeat([0, 1], clusters)
        mean = numpy.where(group_of == 0, 0.30, 0.30 + gap)
        prob = numpy.clip(
            mean + spread * rng.standard_normal(2 * clusters), 0.0, 1.0
        )
        cluster = numpy.repeat(numpy.arange(2 * clusters), size)
        groups = numpy.repeat(group_of, size)
        acts = (rng.random(len(cluster)) < prob[cluster]).astype(float)
        outcomes = (rng.random(len(cluster)) < 0.4).astype(float)
        return outcomes, acts, groups, cluster

    def test_clustered_rows_are_not_declared_satisfied_more_often_than_alpha(
        self,
    ):
        # Pre-registered before the first run: the true gap is 0.06 against a
        # bound of 0.05, so every "satisfied" is a false claim; the cluster-aware
        # test may make it in at most 7 percent of 400 worlds, and the row-wise
        # test, which treats the rows as independent, makes it at least 3 points
        # more often.
        # Enforces website/src/pages/docs/causal-decision.astro:24.
        rule = self.constraint("demographic_parity", gap=0.05, minimum=30)
        worlds = 400
        rows = cluster_aware = 0
        for seed in range(worlds):
            y, acts, groups, cluster = self.clustered_world(seed)
            rows += satisfaction.Satisfaction.satisfy(
                y, acts, groups, rule
            ).status == (satisfaction.SATISFIED)
            cluster_aware += satisfaction.Satisfaction.resample(
                y, acts, groups, cluster, rule, draws=400, seed=seed
            ).status == (satisfaction.SATISFIED)
        assert cluster_aware / worlds <= 0.07
        assert rows / worlds >= cluster_aware / worlds + 0.03

    def test_a_clearly_fair_clustered_rule_is_satisfied(self):
        y, acts, groups, cluster = self.clustered_world(1, gap=0.0, spread=0.02)
        result = satisfaction.Satisfaction.resample(
            y,
            acts,
            groups,
            cluster,
            self.constraint("demographic_parity", gap=0.2),
        )
        assert result.status == satisfaction.SATISFIED
        assert result.estimate is not None and result.upper is not None
        assert result.upper >= result.estimate

    def test_cluster_aware_small_groups_and_bad_inputs(self):
        y, acts, groups, cluster = self.clustered_world(2)
        small = satisfaction.Satisfaction.resample(
            y,
            acts,
            groups,
            cluster,
            self.constraint("demographic_parity", minimum=5000),
        )
        assert small.status == satisfaction.NOT_ASSESSABLE
        with pytest.raises(ValueError):
            satisfaction.Satisfaction.resample(
                y,
                acts,
                groups,
                cluster[:-1],
                self.constraint("demographic_parity"),
            )
        with pytest.raises(ValueError):
            satisfaction.Satisfaction.resample(
                y,
                acts,
                groups,
                cluster,
                self.constraint("demographic_parity"),
                alpha=2,
            )
        with pytest.raises(ValueError):
            satisfaction.Satisfaction.resample(
                y,
                acts,
                groups,
                cluster,
                self.constraint("demographic_parity"),
                draws=0,
            )

    def test_the_cluster_test_is_reproducible_and_reads_every_criterion(self):
        y, acts, groups, cluster = self.clustered_world(3)
        for criterion in (
            "demographic_parity",
            "equal_opportunity",
            "equalized_odds",
            "predictive_parity",
        ):
            rule = self.constraint(criterion, gap=0.5, minimum=30)
            first = satisfaction.Satisfaction.resample(
                y, acts, groups, cluster, rule, draws=200, seed=4
            )
            again = satisfaction.Satisfaction.resample(
                y, acts, groups, cluster, rule, draws=200, seed=4
            )
            assert first == again
            assert first.criterion == criterion

    def test_base_rates_refuse_groups_and_outcomes_of_different_length(self):
        with pytest.raises(ValueError, match="same length"):
            rates.Prevalence.measure(
                numpy.array([1, 0, 1]), numpy.array(["a", "b"])
            ).count()
